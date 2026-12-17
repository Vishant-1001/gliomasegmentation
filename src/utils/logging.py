"""Structured logging, GPU hardware inspection, and 9-hour T4 GPU-budget ledger."""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch


def setup_logger(name: str = "glioma_seg", log_file: Optional[Union[str, Path]] = None, level: int = logging.INFO) -> logging.Logger:
    """Configure a clean console + optional file logger without duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def detect_gpu_environment() -> Dict[str, Any]:
    """Inspect runtime CUDA/GPU availability, device names, VRAM, and multi-GPU allocation."""
    cuda_available = torch.cuda.is_available()
    device_count = torch.cuda.device_count() if cuda_available else 0
    devices: List[Dict[str, Any]] = []
    for idx in range(device_count):
        props = torch.cuda.get_device_properties(idx)
        devices.append(
            {
                "index": idx,
                "name": props.name,
                "total_memory_gb": round(props.total_memory / (1024**3), 2),
                "major": props.major,
                "minor": props.minor,
                "multi_processor_count": props.multi_processor_count,
                "is_t4": "T4" in props.name.upper(),
            }
        )
    return {
        "cuda_available": cuda_available,
        "device_count": device_count,
        "devices": devices,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


class GPUBudgetTracker:
    """Tracks cumulative GPU-hours across sessions via an append-only JSONL ledger.

    Important competition safeguard:
    If Kaggle allocates 2x T4 GPUs (e.g. ``Accelerator: GPU T4 x2``), ``count_all_allocated_gpus=True``
    multiplies wall-clock duration by ``max(1, device_count)`` so dual-GPU allocation cannot
    silently burn 2 T4 GPU-hours per wall-clock hour unnoticed.
    """

    def __init__(
        self,
        ledger_path: Union[str, Path] = "outputs/logs/experiment_ledger.jsonl",
        max_gpu_hours: float = 9.0,
        soft_warning_hours: float = 7.5,
        auto_stop_hours: float = 8.5,
        count_all_allocated_gpus: bool = True,
    ) -> None:
        self.ledger_path = Path(ledger_path)
        self.max_gpu_hours = float(max_gpu_hours)
        self.soft_warning_hours = float(soft_warning_hours)
        self.auto_stop_hours = float(auto_stop_hours)
        self.count_all_allocated_gpus = bool(count_all_allocated_gpus)

        env = detect_gpu_environment()
        self.cuda_available = env["cuda_available"]
        self.device_count = env["device_count"]
        self.gpu_multiplier = (
            max(1, self.device_count) if (self.cuda_available and self.count_all_allocated_gpus) else (1 if self.cuda_available else 0)
        )

        self._prior_gpu_hours = self._read_prior_gpu_hours()
        self._session_start: Optional[float] = None
        self._session_accumulated_wall_sec: float = 0.0

    def _read_prior_gpu_hours(self) -> float:
        if not self.ledger_path.exists():
            return 0.0
        total = 0.0
        with self.ledger_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("event") == "session_end":
                    total += float(record.get("session_gpu_hours", 0.0))
        return total

    def start_session(self, phase: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self._session_start = time.perf_counter()
        self._append_record(
            {
                "event": "session_start",
                "phase": phase,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "prior_gpu_hours": round(self._prior_gpu_hours, 5),
                "gpu_multiplier": self.gpu_multiplier,
                "metadata": metadata or {},
            }
        )

    def current_session_wall_hours(self) -> float:
        active = (time.perf_counter() - self._session_start) if self._session_start is not None else 0.0
        return (self._session_accumulated_wall_sec + active) / 3600.0

    def current_session_gpu_hours(self) -> float:
        return self.current_session_wall_hours() * self.gpu_multiplier

    def total_gpu_hours(self) -> float:
        return self._prior_gpu_hours + self.current_session_gpu_hours()

    def remaining_gpu_hours(self) -> float:
        return max(0.0, self.max_gpu_hours - self.total_gpu_hours())

    def check_status(self) -> Dict[str, Any]:
        total = self.total_gpu_hours()
        return {
            "total_gpu_hours": round(total, 4),
            "session_gpu_hours": round(self.current_session_gpu_hours(), 4),
            "remaining_gpu_hours": round(self.remaining_gpu_hours(), 4),
            "gpu_multiplier": self.gpu_multiplier,
            "soft_warning_triggered": total >= self.soft_warning_hours,
            "should_auto_stop": total >= self.auto_stop_hours,
            "hard_budget_exceeded": total >= self.max_gpu_hours,
        }

    def end_session(self, phase: str, summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self._session_start is not None:
            self._session_accumulated_wall_sec += time.perf_counter() - self._session_start
            self._session_start = None
        session_gpu_h = (self._session_accumulated_wall_sec / 3600.0) * self.gpu_multiplier
        self._prior_gpu_hours += session_gpu_h
        self._session_accumulated_wall_sec = 0.0

        record = {
            "event": "session_end",
            "phase": phase,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "session_gpu_hours": round(session_gpu_h, 5),
            "cumulative_gpu_hours": round(self._prior_gpu_hours, 5),
            "remaining_gpu_hours": round(max(0.0, self.max_gpu_hours - self._prior_gpu_hours), 5),
            "summary": summary or {},
        }
        self._append_record(record)
        return record

    def _append_record(self, payload: Dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")
