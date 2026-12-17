"""Dynamic Kaggle dataset discovery, integrity audit, and memory-efficient PyTorch Dataset."""

from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.augmentation import MultimodalAugmentor3D
from src.data.geometry import (
    VolumeGeometry,
    inspect_nifti_geometry,
    resample_volume_reversible,
    verify_case_alignment,
    xyz_to_dhw,
)
from src.data.preprocessing import preprocess_multimodal_volume
from src.data.sampling import compute_mask_stratification_features, sample_3d_patch


@dataclass(frozen=True)
class CaseRecord:
    """Resolved file paths for a single training or test patient."""

    case_id: str
    split: str  # "train" | "test"
    case_dir: str
    modality_paths: Dict[str, str]
    mask_path: Optional[str] = None


def get_available_ram_gb() -> Optional[float]:
    """Query actual free/available host RAM in GB without external dependencies."""
    try:
        import ctypes

        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullAvailPhys / (1024**3), 2)
        elif Path("/proc/meminfo").exists():
            text = Path("/proc/meminfo").read_text(encoding="utf-8")
            for line in text.splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 2)
    except Exception:
        return None
    return None


def discover_dataset_root(
    explicit_root: Optional[Union[str, Path]] = None,
    search_roots: Sequence[Union[str, Path]] = ("/kaggle/input", "./competition_dataset"),
    train_dir_name: str = "train",
    test_dir_name: str = "test_inputs",
) -> Path:
    """Dynamically locate the mounted competition dataset directory without hardcoding its Kaggle slug.

    Searches ``explicit_root`` first (if provided), ``GLIOMA_DATASET_ROOT`` environment variable second,
    and recursively up to depth 3 inside ``/kaggle/input`` for a directory containing both
    ``train/`` and ``test_inputs/`` (or ``train_manifest.csv`` / ``test_case_ids.csv``).
    """
    candidates: List[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root))
    env_root = os.environ.get("GLIOMA_DATASET_ROOT")
    if env_root:
        candidates.append(Path(env_root))
    for sr in search_roots:
        candidates.append(Path(sr))

    def _looks_like_dataset_root(p: Path) -> bool:
        if not p.is_dir():
            return False
        has_dirs = (p / train_dir_name).is_dir() and (p / test_dir_name).is_dir()
        has_csvs = (p / "train_manifest.csv").is_file() or (p / "test_case_ids.csv").is_file()
        return has_dirs or (has_csvs and (p / train_dir_name).is_dir())

    for cand in candidates:
        if not cand.exists():
            continue
        if _looks_like_dataset_root(cand):
            return cand.resolve()
        # Depth-limited scan inside /kaggle/input/<competition-slug>[/<nested>]
        for depth1 in sorted(cand.iterdir()) if cand.is_dir() else []:
            if _looks_like_dataset_root(depth1):
                return depth1.resolve()
            if depth1.is_dir():
                for depth2 in sorted(depth1.iterdir()):
                    if _looks_like_dataset_root(depth2):
                        return depth2.resolve()

    raise FileNotFoundError(
        "Could not discover competition dataset root containing "
        f"'{train_dir_name}/' and '{test_dir_name}/'. Attach the official Kaggle dataset or pass --dataset-root."
    )


def _strip_nifti_ext(filename: str) -> str:
    if filename.lower().endswith(".nii.gz"):
        return filename[:-7]
    if filename.lower().endswith(".nii"):
        return filename[:-4]
    return Path(filename).stem


def _match_token_file(
    files: Sequence[Path],
    aliases: Sequence[str],
    exclude_files: Sequence[Path] = (),
) -> List[Path]:
    """Match NIfTI files in a patient folder against configured modality/mask token aliases."""
    excluded = {p.resolve() for p in exclude_files}
    matches: List[Path] = []
    alias_lower = [a.lower() for a in aliases]

    for fpath in files:
        if fpath.resolve() in excluded:
            continue
        stem = _strip_nifti_ext(fpath.name).lower()
        # Tokenize by common separators (_, -, .) so "t1" does NOT accidentally match "t1ce"
        tokens = [t for t in re.split(r"[_\-\.\s]+", stem) if t]
        # Exact stem match (e.g. "t1.nii.gz" -> stem == "t1") or terminal/distinct token match
        if stem in alias_lower:
            matches.append(fpath)
            continue
        # Handle multi-token aliases like "t2_flair" or "t2-flair"
        matched_alias = False
        for al in alias_lower:
            al_tokens = [t for t in re.split(r"[_\-\.\s]+", al) if t]
            if len(al_tokens) == 1 and al_tokens[0] in tokens:
                # Guard: token "t1" only matches token "t1", never "t1ce" or "t1c"
                matched_alias = True
                break
            elif len(al_tokens) > 1 and len(tokens) >= len(al_tokens):
                for idx in range(len(tokens) - len(al_tokens) + 1):
                    if tokens[idx : idx + len(al_tokens)] == al_tokens:
                        matched_alias = True
                        break
                if matched_alias:
                    break
        if matched_alias:
            matches.append(fpath)

    return matches


def resolve_case_files(
    case_dir: Path,
    case_id: str,
    split: str,
    modalities: Sequence[str],
    modality_aliases: Dict[str, Sequence[str]],
    mask_aliases: Sequence[str],
    require_mask: bool = True,
) -> Tuple[Optional[CaseRecord], List[str]]:
    """Resolve all 4 MRI modality paths (and mask path for train) inside ``case_dir``."""
    errors: List[str] = []
    if not case_dir.exists() or not case_dir.is_dir():
        return None, [f"[{split}:{case_id}] Case directory missing: {case_dir}"]

    nifti_files = sorted(
        p for p in case_dir.iterdir() if p.is_file() and (p.name.lower().endswith(".nii.gz") or p.name.lower().endswith(".nii"))
    )
    if not nifti_files:
        return None, [f"[{split}:{case_id}] No .nii or .nii.gz files found in {case_dir}"]

    mask_path: Optional[Path] = None
    used_files: List[Path] = []

    if require_mask:
        mask_matches = _match_token_file(nifti_files, mask_aliases)
        if len(mask_matches) == 0:
            errors.append(f"[{split}:{case_id}] Missing segmentation mask (files={[f.name for f in nifti_files]})")
        elif len(mask_matches) > 1:
            errors.append(f"[{split}:{case_id}] Ambiguous multiple mask files: {[m.name for m in mask_matches]}")
        else:
            mask_path = mask_matches[0]
            used_files.append(mask_path)
    else:
        # Ensure test cases do not contain leaked or unexpected mask files
        leaked_masks = _match_token_file(nifti_files, mask_aliases)
        if leaked_masks:
            errors.append(f"[{split}:{case_id}] Unexpected mask-like file in test directory: {[m.name for m in leaked_masks]}")

    resolved_mods: Dict[str, str] = {}
    # Resolve longer/more specific modality names (like t1ce) before shorter ones (t1) as an extra safeguard
    ordered_for_matching = sorted(modalities, key=lambda m: -len(m))
    temp_mod_paths: Dict[str, Path] = {}

    for mod in ordered_for_matching:
        aliases = modality_aliases.get(mod, [mod])
        matches = _match_token_file(nifti_files, aliases, exclude_files=used_files)
        if len(matches) == 0:
            errors.append(f"[{split}:{case_id}] Missing modality '{mod}' (checked aliases={list(aliases)})")
        elif len(matches) > 1:
            errors.append(f"[{split}:{case_id}] Ambiguous files for modality '{mod}': {[m.name for m in matches]}")
        else:
            temp_mod_paths[mod] = matches[0]
            used_files.append(matches[0])

    # Preserve exact configured modality channel order!
    for mod in modalities:
        if mod in temp_mod_paths:
            resolved_mods[mod] = str(temp_mod_paths[mod].resolve())

    if errors:
        return None, errors

    return (
        CaseRecord(
            case_id=case_id,
            split=split,
            case_dir=str(case_dir.resolve()),
            modality_paths=resolved_mods,
            mask_path=str(mask_path.resolve()) if mask_path is not None else None,
        ),
        [],
    )


def _extract_ids_from_csv(csv_path: Path) -> Tuple[List[str], List[str]]:
    """Read patient IDs from ``train_manifest.csv`` or ``test_case_ids.csv`` and detect duplicates."""
    errors: List[str] = []
    df = pd.read_csv(csv_path)
    if df.empty and len(df.columns) == 0:
        return [], [f"CSV file {csv_path.name} is completely empty."]

    id_col = None
    preferred_cols = ["case_id", "patient_id", "subject_id", "id", "brats_id", "case"]
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in preferred_cols:
        if cand in lower_map:
            id_col = lower_map[cand]
            break
    if id_col is None:
        id_col = df.columns[0]

    raw_ids = [str(v).strip() for v in df[id_col].dropna().tolist() if str(v).strip()]
    seen = set()
    dups = set()
    unique_ordered: List[str] = []
    for cid in raw_ids:
        if cid in seen:
            dups.add(cid)
        else:
            seen.add(cid)
            unique_ordered.append(cid)

    if dups:
        errors.append(f"Duplicate case IDs in {csv_path.name}: {sorted(dups)}")

    return unique_ordered, errors


def discover_cases(
    dataset_root: Union[str, Path],
    data_cfg: Dict[str, Any],
    split: str = "train",
) -> Tuple[List[CaseRecord], List[str]]:
    """Discover and validate case directories & file paths for ``train`` or ``test``."""
    root = Path(dataset_root)
    is_train = split == "train"
    subdir_name = data_cfg.get("train_dir_name", "train") if is_train else data_cfg.get("test_dir_name", "test_inputs")
    csv_name = data_cfg.get("train_manifest_name", "train_manifest.csv") if is_train else data_cfg.get("test_ids_name", "test_case_ids.csv")

    split_dir = root / subdir_name
    csv_path = root / csv_name
    errors: List[str] = []

    if not split_dir.is_dir():
        return [], [f"Split directory missing: {split_dir}"]

    folder_ids = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
    if csv_path.is_file():
        csv_ids, csv_errs = _extract_ids_from_csv(csv_path)
        errors.extend(csv_errs)
        missing_folders = sorted(set(csv_ids) - set(folder_ids))
        extra_folders = sorted(set(folder_ids) - set(csv_ids))
        if missing_folders:
            errors.append(f"[{split}] IDs listed in {csv_name} but missing folders in {subdir_name}/: {missing_folders[:10]}")
        if extra_folders:
            errors.append(f"[{split}] Extra folders in {subdir_name}/ not listed in {csv_name}: {extra_folders[:10]}")
        target_ids = csv_ids
    else:
        errors.append(f"[{split}] Manifest/ID CSV missing at {csv_path}; falling back to directory listing.")
        target_ids = folder_ids

    modalities = data_cfg.get("modalities", ["t1", "t1ce", "t2", "flair"])
    mod_aliases = data_cfg.get("modality_aliases", {m: [m] for m in modalities})
    mask_aliases = data_cfg.get("mask_aliases", ["seg", "mask"])

    records: List[CaseRecord] = []
    for cid in target_ids:
        rec, rec_errs = resolve_case_files(
            case_dir=split_dir / cid,
            case_id=cid,
            split=split,
            modalities=modalities,
            modality_aliases=mod_aliases,
            mask_aliases=mask_aliases,
            require_mask=is_train,
        )
        errors.extend(rec_errs)
        if rec is not None:
            records.append(rec)

    return records, errors


def run_dataset_integrity_audit(
    dataset_root: Union[str, Path],
    data_cfg: Dict[str, Any],
    output_dir: Union[str, Path] = "outputs/audit",
    expected_train_count: Optional[int] = None,
    expected_test_count: Optional[int] = None,
    inspect_voxels: bool = True,
) -> Dict[str, Any]:
    """Execute the full competition dataset integrity audit and write all 4 required audit artifacts:
    - ``dataset_audit.json``
    - ``dataset_integrity_report.md``
    - ``patient_statistics.csv``
    - ``class_distribution.csv``

    Never silently skips invalid cases; records every exception explicitly.
    """
    root = Path(dataset_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_train = expected_train_count if expected_train_count is not None else int(data_cfg.get("expected_train_cases", 457))
    exp_test = expected_test_count if expected_test_count is not None else int(data_cfg.get("expected_test_cases", 115))
    expected_shape = tuple(int(x) for x in data_cfg.get("expected_shape", [240, 240, 155]))
    expected_labels = set(int(x) for x in data_cfg.get("expected_labels", [0, 1, 2, 3]))
    raw_label_map = {int(k): int(v) for k, v in data_cfg.get("raw_label_map", {0: 0, 1: 1, 2: 2, 3: 3}).items()}

    readme_path = root / data_cfg.get("readme_name", "README.md")
    readme_excerpt = readme_path.read_text(encoding="utf-8", errors="replace")[:4000] if readme_path.is_file() else None

    train_records, train_disc_errors = discover_cases(root, data_cfg, split="train")
    test_records, test_disc_errors = discover_cases(root, data_cfg, split="test")

    exceptions: List[str] = list(train_disc_errors) + list(test_disc_errors)

    if len(train_records) != exp_train:
        exceptions.append(f"Expected {exp_train} valid training cases, discovered {len(train_records)}.")
    if len(test_records) != exp_test:
        exceptions.append(f"Expected {exp_test} valid test cases, discovered {len(test_records)}.")

    overlap_ids = sorted({r.case_id for r in train_records} & {r.case_id for r in test_records})
    if overlap_ids:
        exceptions.append(f"Train/test case ID collision detected ({len(overlap_ids)} IDs): {overlap_ids[:10]}")

    patient_rows: List[Dict[str, Any]] = []
    global_class_voxels = {0: 0, 1: 0, 2: 0, 3: 0}
    global_case_presence = {0: 0, 1: 0, 2: 0, 3: 0}
    unexpected_labels_seen: set[int] = set()
    observed_shapes: set[Tuple[int, int, int]] = set()
    observed_spacings: set[Tuple[float, float, float]] = set()
    observed_orientations: set[Tuple[str, str, str]] = set()

    for rec in train_records + test_records:
        mod_geoms: Dict[str, VolumeGeometry] = {}
        case_ok = True
        for mod_name, mpath in rec.modality_paths.items():
            try:
                geom = inspect_nifti_geometry(mpath)
                mod_geoms[mod_name] = geom
                observed_shapes.add(geom.shape_xyz)
                observed_spacings.add(tuple(round(s, 4) for s in geom.spacing_xyz))
                observed_orientations.add(geom.orientation)
            except Exception as exc:
                exceptions.append(f"[{rec.split}:{rec.case_id}] Corrupted modality '{mod_name}' ({mpath}): {exc}")
                case_ok = False

        mask_geom: Optional[VolumeGeometry] = None
        if rec.mask_path is not None:
            try:
                mask_geom = inspect_nifti_geometry(rec.mask_path)
            except Exception as exc:
                exceptions.append(f"[{rec.split}:{rec.case_id}] Corrupted mask ({rec.mask_path}): {exc}")
                case_ok = False

        if not case_ok or not mod_geoms:
            continue

        align_issues = verify_case_alignment(
            mod_geoms,
            mask_geometry=mask_geom,
            expected_shape_xyz=expected_shape,
        )
        for issue in align_issues:
            exceptions.append(f"[{rec.split}:{rec.case_id}] {issue}")

        ref_geom = next(iter(mod_geoms.values()))
        row: Dict[str, Any] = {
            "case_id": rec.case_id,
            "split": rec.split,
            "shape_x": ref_geom.shape_xyz[0],
            "shape_y": ref_geom.shape_xyz[1],
            "shape_z": ref_geom.shape_xyz[2],
            "spacing_x": round(ref_geom.spacing_xyz[0], 5),
            "spacing_y": round(ref_geom.spacing_xyz[1], 5),
            "spacing_z": round(ref_geom.spacing_xyz[2], 5),
            "orientation": "".join(ref_geom.orientation),
            "qform_code": ref_geom.qform_code,
            "sform_code": ref_geom.sform_code,
            "alignment_ok": len(align_issues) == 0,
        }

        if inspect_voxels and rec.split == "train" and rec.mask_path is not None:
            try:
                mask_img = nib.load(rec.mask_path)
                raw_mask = np.asarray(mask_img.dataobj)
                if not np.all(np.isfinite(raw_mask)):
                    exceptions.append(f"[train:{rec.case_id}] Mask contains non-finite values.")
                raw_rounded = np.rint(raw_mask).astype(np.int32)
                if not np.allclose(raw_mask, raw_rounded, atol=1e-4):
                    exceptions.append(f"[train:{rec.case_id}] Mask contains non-integer float values.")

                uniq_raw = set(np.unique(raw_rounded).tolist())
                unmapped = uniq_raw - set(raw_label_map.keys())
                if unmapped:
                    unexpected_labels_seen.update(unmapped)
                    exceptions.append(
                        f"[train:{rec.case_id}] Unexpected raw mask labels {sorted(unmapped)}; "
                        f"configured raw_label_map keys={sorted(raw_label_map.keys())}"
                    )

                mapped_mask = np.zeros_like(raw_rounded, dtype=np.uint8)
                for src_lbl, dst_lbl in raw_label_map.items():
                    mapped_mask[raw_rounded == src_lbl] = dst_lbl

                uniq_mapped = set(np.unique(mapped_mask).tolist())
                if not uniq_mapped.issubset(expected_labels):
                    exceptions.append(f"[train:{rec.case_id}] Mapped labels {sorted(uniq_mapped)} violate {sorted(expected_labels)}")

                stats = compute_mask_stratification_features(mapped_mask, voxel_vol_mm3=ref_geom.voxel_volume_mm3)
                row.update(stats)

                for cls_id, col_key in [(0, "bg_voxels"), (1, "ncr_voxels"), (2, "ed_voxels"), (3, "et_voxels")]:
                    cnt = int(stats[col_key])
                    global_class_voxels[cls_id] += cnt
                    if cnt > 0:
                        global_case_presence[cls_id] += 1
            except Exception as exc:
                exceptions.append(f"[train:{rec.case_id}] Failed reading mask voxel array: {exc}")

        patient_rows.append(row)

    patient_df = pd.DataFrame(patient_rows)
    patient_csv_path = out_dir / "patient_statistics.csv"
    patient_df.to_csv(patient_csv_path, index=False)

    total_train_voxels = sum(global_class_voxels.values())
    n_train_valid = max(1, sum(1 for r in patient_rows if r.get("split") == "train" and "wt_voxels" in r))
    class_names = {
        0: "Background",
        1: "Necrotic / Non-Enhancing Core (NCR/NET)",
        2: "Peritumoural Edema (ED)",
        3: "Enhancing Tumour (ET)",
    }
    class_rows = []
    for cls_id in [0, 1, 2, 3]:
        vox = global_class_voxels[cls_id]
        class_rows.append(
            {
                "label": cls_id,
                "name": class_names[cls_id],
                "total_voxels": vox,
                "voxel_fraction": round(vox / total_train_voxels, 8) if total_train_voxels > 0 else 0.0,
                "cases_present": global_case_presence[cls_id],
                "case_presence_rate": round(global_case_presence[cls_id] / n_train_valid, 4) if total_train_voxels > 0 else 0.0,
            }
        )
    class_df = pd.DataFrame(class_rows)
    class_csv_path = out_dir / "class_distribution.csv"
    class_df.to_csv(class_csv_path, index=False)

    sample_train_files = (
        {k: Path(v).name for k, v in train_records[0].modality_paths.items()} | ({"mask": Path(train_records[0].mask_path).name} if train_records[0].mask_path else {})
        if train_records
        else {}
    )

    audit_summary: Dict[str, Any] = {
        "dataset_root": str(root.resolve()),
        "readme_found": readme_path.is_file(),
        "readme_excerpt": readme_excerpt,
        "expected_train_cases": exp_train,
        "discovered_train_cases": len(train_records),
        "expected_test_cases": exp_test,
        "discovered_test_cases": len(test_records),
        "sample_resolved_filenames": sample_train_files,
        "observed_shapes_xyz": [list(s) for s in sorted(observed_shapes)],
        "observed_spacings_xyz": [list(s) for s in sorted(observed_spacings)],
        "observed_orientations": ["".join(o) for o in sorted(observed_orientations)],
        "unexpected_raw_labels_seen": sorted(unexpected_labels_seen),
        "available_host_ram_gb": get_available_ram_gb(),
        "audit_passed": len(exceptions) == 0,
        "exception_count": len(exceptions),
        "exceptions": exceptions,
        "artifacts": {
            "audit_json": str((out_dir / "dataset_audit.json").resolve()),
            "integrity_report_md": str((out_dir / "dataset_integrity_report.md").resolve()),
            "patient_statistics_csv": str(patient_csv_path.resolve()),
            "class_distribution_csv": str(class_csv_path.resolve()),
        },
    }

    audit_json_path = out_dir / "dataset_audit.json"
    with audit_json_path.open("w", encoding="utf-8") as handle:
        json.dump(audit_summary, handle, indent=2)

    report_lines = [
        "# Dataset Integrity & Spatial Geometry Report",
        "",
        f"- **Dataset Root**: `{audit_summary['dataset_root']}`",
        f"- **Audit Status**: **{'PASS' if audit_summary['audit_passed'] else 'FAIL'}** ({len(exceptions)} exceptions)",
        f"- **Training Cases**: {len(train_records)} / {exp_train} expected",
        f"- **Test Cases**: {len(test_records)} / {exp_test} expected",
        f"- **Observed Shapes (X, Y, Z)**: `{audit_summary['observed_shapes_xyz']}`",
        f"- **Observed Spacings (mm)**: `{audit_summary['observed_spacings_xyz']}`",
        f"- **Observed Orientations**: `{audit_summary['observed_orientations']}`",
        f"- **Sample Resolved Filenames**: `{sample_train_files}`",
        "",
        "## Class Distribution (Training Masks)",
        "",
        "| Label | Subregion | Total Voxels | Voxel Fraction | Cases Present | Presence Rate |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for crow in class_rows:
        report_lines.append(
            f"| {crow['label']} | {crow['name']} | {crow['total_voxels']} | "
            f"{crow['voxel_fraction']:.6f} | {crow['cases_present']} | {crow['case_presence_rate']:.4f} |"
        )

    if readme_excerpt:
        report_lines.extend(["", "## Official Dataset README Excerpt", "", "```text", readme_excerpt.strip(), "```"])

    report_lines.extend(["", "## Audit Exceptions"])
    if exceptions:
        for item in exceptions[:100]:
            report_lines.append(f"- {item}")
        if len(exceptions) > 100:
            report_lines.append(f"- ... and {len(exceptions) - 100} additional exceptions (see `dataset_audit.json`).")
    else:
        report_lines.append("None. All volume counts, modalities, affines, dimensions, and label encodings passed verification.")

    (out_dir / "dataset_integrity_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return audit_summary


class GliomaVolumeDataset(Dataset):
    """Memory-efficient on-demand 3D multimodal MRI dataset with bounded LRU cache & patch sampling.

    - In ``mode='train_patch'``, extracts ``patches_per_volume`` 3D patches ``(4, pD, pH, pW)`` per case
      with tumour-aware and ET-focused center sampling + 3D spatial/intensity augmentation.
    - In ``mode='full_volume'`` (used for validation and test inference), returns the full preprocessed
      ``(4, D, H, W)`` volume, ground-truth mask (if available), physical spacing, and reference path
      for sliding-window reconstruction and NIfTI export.
    """

    def __init__(
        self,
        records: Sequence[CaseRecord],
        data_cfg: Dict[str, Any],
        mode: str = "train_patch",
        seed: int = 42,
    ) -> None:
        if mode not in ("train_patch", "full_volume"):
            raise ValueError(f"Unsupported dataset mode='{mode}'")
        if not records:
            raise ValueError("GliomaVolumeDataset initialized with 0 records.")

        self.records = list(records)
        self.data_cfg = data_cfg
        self.mode = mode
        self.seed = int(seed)

        self.modalities: List[str] = list(data_cfg.get("modalities", ["t1", "t1ce", "t2", "flair"]))
        self.expected_shape_xyz = tuple(int(x) for x in data_cfg.get("expected_shape", [240, 240, 155]))
        self.allow_resampling = bool(data_cfg.get("allow_resampling", False))
        self.raw_label_map = {int(k): int(v) for k, v in data_cfg.get("raw_label_map", {0: 0, 1: 1, 2: 2, 3: 3}).items()}
        self.expected_labels = set(int(x) for x in data_cfg.get("expected_labels", [0, 1, 2, 3]))

        self.preproc_cfg = data_cfg.get("preprocessing", {})
        self.patch_size = tuple(int(x) for x in data_cfg.get("patch_size", [128, 128, 128]))
        self.patches_per_volume = int(data_cfg.get("patches_per_volume", 2)) if mode == "train_patch" else 1
        self.foreground_prob = float(data_cfg.get("foreground_prob", 0.67))
        self.et_focus_prob = float(data_cfg.get("et_focus_prob", 0.35))

        aug_cfg = data_cfg.get("augmentation", {})
        self.augmentor = MultimodalAugmentor3D(aug_cfg) if mode == "train_patch" else MultimodalAugmentor3D({"enabled": False})

        # RAM-guarded LRU cache (defaults to 0 = pure on-demand streaming)
        requested_cache = int(data_cfg.get("dataloader", {}).get("max_cached_volumes", 0))
        self.max_cached_volumes = self._calibrate_cache_limit(requested_cache)
        self._cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._epoch = 0

    @staticmethod
    def _calibrate_cache_limit(requested: int) -> int:
        """Gate caching against actual measured free RAM (~150 MB per float32 4x155x240x240 volume)."""
        if requested <= 0:
            return 0
        avail_gb = get_available_ram_gb()
        if avail_gb is None:
            return min(requested, 4)
        # Never allow cache to consume more than 35% of currently available RAM
        safe_budget_gb = max(0.0, avail_gb * 0.35)
        per_vol_gb = 0.16
        max_safe = int(safe_budget_gb // per_vol_gb)
        return max(0, min(requested, max_safe))

    def set_epoch(self, epoch: int) -> None:
        """Advance deterministic per-epoch patch-sampling RNG offset."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records) * self.patches_per_volume

    def _load_and_preprocess_case(self, rec: CaseRecord) -> Dict[str, Any]:
        if self.max_cached_volumes > 0 and rec.case_id in self._cache:
            self._cache.move_to_end(rec.case_id)
            return self._cache[rec.case_id]

        # Optional on-disk preprocessed cache (GLIOMA_CACHE_DIR). Written once by the full pipeline below,
        # then memory-mapped so a training patch reads only its own region. Needed on low-CPU hosts.
        cache_root = os.environ.get("GLIOMA_CACHE_DIR")
        if cache_root:
            cdir = Path(cache_root) / rec.case_id
            if (cdir / "meta.json").is_file():
                meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
                mmap = "r" if self.mode == "train_patch" else None
                img = np.load(cdir / "image.npy", mmap_mode=mmap)
                payload = {
                    "case_id": rec.case_id,
                    "image_cdhw": img if mmap else img.astype(np.float32),
                    "brain_mask_dhw": np.load(cdir / "brain.npy", mmap_mode=mmap),
                    "mask_dhw": np.load(cdir / "mask.npy") if (cdir / "mask.npy").is_file() else None,
                    "spacing_dhw": np.array(meta["spacing_dhw"], dtype=np.float32),
                    "reference_nifti_path": rec.modality_paths[self.modalities[0]],
                    "resample_meta": {"resampled": bool(meta["resampled"]),
                                      "original_shape": tuple(meta["original_shape"]),
                                      "target_shape": tuple(meta["target_shape"])},
                }
                return payload

        mod_arrays_dhw: List[np.ndarray] = []
        mod_geoms: Dict[str, VolumeGeometry] = {}

        for mod in self.modalities:
            mpath = rec.modality_paths[mod]
            geom = inspect_nifti_geometry(mpath)
            mod_geoms[mod] = geom
            img = nib.load(mpath)
            # float32 cast directly from NIfTI dataobj proxy avoids float64 intermediate doubling
            arr_xyz = np.asarray(img.dataobj, dtype=np.float32)
            mod_arrays_dhw.append(xyz_to_dhw(arr_xyz))

        mask_geom: Optional[VolumeGeometry] = None
        mask_dhw: Optional[np.ndarray] = None
        if rec.mask_path is not None:
            mask_geom = inspect_nifti_geometry(rec.mask_path)
            raw_xyz = np.rint(np.asarray(nib.load(rec.mask_path).dataobj)).astype(np.int32)
            uniq_raw = set(np.unique(raw_xyz).tolist())
            unmapped = uniq_raw - set(self.raw_label_map.keys())
            if unmapped:
                raise ValueError(
                    f"Case {rec.case_id} mask contains unexpected raw labels {sorted(unmapped)}. "
                    f"Inspect README.md and update data.raw_label_map if needed."
                )
            mapped_xyz = np.zeros_like(raw_xyz, dtype=np.uint8)
            for src_l, dst_l in self.raw_label_map.items():
                mapped_xyz[raw_xyz == src_l] = dst_l
            mask_dhw = xyz_to_dhw(mapped_xyz)

        expected_check = None if self.allow_resampling else self.expected_shape_xyz
        issues = verify_case_alignment(mod_geoms, mask_geometry=mask_geom, expected_shape_xyz=expected_check)
        if issues:
            raise ValueError(f"Geometry alignment check failed for case '{rec.case_id}': {'; '.join(issues)}")

        stack_cdhw = np.stack(mod_arrays_dhw, axis=0)
        ref_mod = self.modalities[0]
        ref_geom = mod_geoms[ref_mod]
        target_dhw = (self.expected_shape_xyz[2], self.expected_shape_xyz[0], self.expected_shape_xyz[1])

        resample_meta: Dict[str, Any] = {"resampled": False, "original_shape": stack_cdhw.shape[1:], "target_shape": stack_cdhw.shape[1:]}
        if stack_cdhw.shape[1:] != target_dhw:
            if not self.allow_resampling:
                raise ValueError(
                    f"Case {rec.case_id} DHW shape {stack_cdhw.shape[1:]} != expected {target_dhw} and allow_resampling=False."
                )
            stack_cdhw, resample_meta = resample_volume_reversible(stack_cdhw, target_shape=target_dhw, is_mask=False)
            if mask_dhw is not None:
                mask_dhw, _ = resample_volume_reversible(mask_dhw, target_shape=target_dhw, is_mask=True)

        norm_cdhw, brain_mask = preprocess_multimodal_volume(stack_cdhw, config=self.preproc_cfg)

        payload: Dict[str, Any] = {
            "case_id": rec.case_id,
            "image_cdhw": norm_cdhw,
            "brain_mask_dhw": brain_mask,
            "mask_dhw": mask_dhw,
            "spacing_dhw": np.array(ref_geom.spacing_dhw, dtype=np.float32),
            "reference_nifti_path": rec.modality_paths[ref_mod],
            "resample_meta": resample_meta,
        }

        if cache_root:
            cdir = Path(cache_root) / rec.case_id
            tmp = cdir.with_name(f"{cdir.name}.tmp{os.getpid()}")
            tmp.mkdir(parents=True, exist_ok=True)
            np.save(tmp / "image.npy", norm_cdhw.astype(np.float16))
            np.save(tmp / "brain.npy", np.asarray(brain_mask, dtype=bool))
            if mask_dhw is not None:
                np.save(tmp / "mask.npy", mask_dhw.astype(np.uint8))
            (tmp / "meta.json").write_text(json.dumps({
                "spacing_dhw": [float(s) for s in ref_geom.spacing_dhw],
                "resampled": bool(resample_meta["resampled"]),
                "original_shape": [int(s) for s in resample_meta["original_shape"]],
                "target_shape": [int(s) for s in resample_meta["target_shape"]],
            }), encoding="utf-8")
            import shutil
            try:
                tmp.rename(cdir)
            except OSError:  # another worker finished this case first
                shutil.rmtree(tmp, ignore_errors=True)

        if self.max_cached_volumes > 0:
            self._cache[rec.case_id] = payload
            while len(self._cache) > self.max_cached_volumes:
                self._cache.popitem(last=False)

        return payload

    def __getitem__(self, index: int) -> Dict[str, Any]:
        case_idx = index // self.patches_per_volume
        rec = self.records[case_idx]
        item = self._load_and_preprocess_case(rec)

        if self.mode == "train_patch":
            if item["mask_dhw"] is None:
                raise ValueError(f"Training mode requires segmentation mask for case '{rec.case_id}'.")
            # Deterministic per-(epoch, index) seed ensures reproducible sampling across DataLoader workers
            rng = np.random.default_rng(self.seed + self._epoch * 1_000_003 + index)
            img_patch, msk_patch, origin = sample_3d_patch(
                image_cdhw=item["image_cdhw"],
                mask_dhw=item["mask_dhw"],
                patch_size=self.patch_size,
                foreground_prob=self.foreground_prob,
                et_focus_prob=self.et_focus_prob,
                brain_mask_dhw=item["brain_mask_dhw"],
                rng=rng,
            )
            img_patch = img_patch.astype(np.float32, copy=False)
            img_patch, msk_patch = self.augmentor(img_patch, msk_patch, rng=rng)
            assert msk_patch is not None
            return {
                "case_id": rec.case_id,
                "image": torch.from_numpy(img_patch).float(),
                "mask": torch.from_numpy(msk_patch.astype(np.int64, copy=False)).long(),
                "spacing_dhw": torch.from_numpy(item["spacing_dhw"]).float(),
                "patch_origin_dhw": torch.tensor(origin, dtype=torch.int32),
            }

        # mode == "full_volume"
        result: Dict[str, Any] = {
            "case_id": rec.case_id,
            "image": torch.from_numpy(item["image_cdhw"]).float(),
            "spacing_dhw": torch.from_numpy(item["spacing_dhw"]).float(),
            "reference_nifti_path": item["reference_nifti_path"],
            "resampled": bool(item["resample_meta"]["resampled"]),
            "original_shape_dhw": torch.tensor(item["resample_meta"]["original_shape"], dtype=torch.int32),
        }
        if item["mask_dhw"] is not None:
            result["mask"] = torch.from_numpy(item["mask_dhw"].astype(np.int64, copy=False)).long()
        return result


def build_dataloader(
    dataset: GliomaVolumeDataset,
    data_cfg: Dict[str, Any],
    is_train: bool = True,
) -> DataLoader:
    """Create a PyTorch DataLoader with controlled worker prefetching and pin_memory."""
    dl_cfg = data_cfg.get("dataloader", {})
    batch_size = int(dl_cfg.get("batch_size", 2)) if is_train else 1
    num_workers = int(dl_cfg.get("num_workers", 0))
    pin_memory = bool(dl_cfg.get("pin_memory", True)) and torch.cuda.is_available()

    kwargs: Dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": is_train,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": False,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = int(dl_cfg.get("prefetch_factor", 2))
        kwargs["persistent_workers"] = bool(dl_cfg.get("persistent_workers", False))

    return DataLoader(**kwargs)
