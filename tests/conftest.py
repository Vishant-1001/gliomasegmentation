"""Shared synthetic NIfTI dataset fixtures for deterministic local software verification."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd


def create_synthetic_competition_dataset(
    root_dir: Path,
    num_train: int = 8,
    num_test: int = 3,
    shape_xyz: Tuple[int, int, int] = (32, 32, 24),
    spacing_xyz: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    filename_pattern: str = "{case_id}_{mod}.nii.gz",
    seed: int = 123,
) -> Dict[str, List[str]]:
    """Build a realistic on-disk synthetic NIfTI dataset matching competition directory & manifest conventions."""
    rng = np.random.default_rng(seed)
    root_dir.mkdir(parents=True, exist_ok=True)
    train_dir = root_dir / "train"
    test_dir = root_dir / "test_inputs"
    train_dir.mkdir(exist_ok=True)
    test_dir.mkdir(exist_ok=True)

    affine = np.diag([spacing_xyz[0], spacing_xyz[1], spacing_xyz[2], 1.0]).astype(np.float64)
    affine[:3, 3] = [-120.0, -120.0, -77.0]

    modalities = ["t1", "t1ce", "t2", "flair"]
    train_ids: List[str] = []
    test_ids: List[str] = []

    nx, ny, nz = shape_xyz
    grid_x, grid_y, grid_z = np.ogrid[:nx, :ny, :nz]
    brain_ellipsoid = (
        ((grid_x - nx / 2.0) / (nx * 0.42)) ** 2
        + ((grid_y - ny / 2.0) / (ny * 0.42)) ** 2
        + ((grid_z - nz / 2.0) / (nz * 0.42)) ** 2
    ) <= 1.0

    for idx in range(1, num_train + 1):
        cid = f"case_{idx:03d}"
        train_ids.append(cid)
        cdir = train_dir / cid
        cdir.mkdir(exist_ok=True)

        for m_i, mod in enumerate(modalities):
            vol = np.zeros(shape_xyz, dtype=np.float32)
            vals = rng.normal(loc=100.0 + 25.0 * m_i, scale=18.0, size=shape_xyz).astype(np.float32)
            vol[brain_ellipsoid] = np.clip(vals[brain_ellipsoid], 5.0, 500.0)
            img = nib.Nifti1Image(vol, affine)
            img.set_qform(affine, code=1)
            img.set_sform(affine, code=1)
            nib.save(img, str(cdir / filename_pattern.format(case_id=cid, mod=mod)))

        mask = np.zeros(shape_xyz, dtype=np.uint8)
        cx, cy, cz = nx // 2 + (idx % 3 - 1), ny // 2, nz // 2
        dist2 = (grid_x - cx) ** 2 + (grid_y - cy) ** 2 + (grid_z - cz) ** 2
        mask[dist2 <= 25] = 2  # Edema
        mask[dist2 <= 12] = 1  # NCR/NET
        # Leave 2 cases without ET to test empty-ET stratification & loss/metric edge cases
        if idx % 4 != 0:
            mask[dist2 <= 4] = 3  # Enhancing Tumour
        # Add a second disconnected small lesion on odd cases
        if idx % 2 == 1 and nx >= 24:
            mask[4:6, 4:6, 4:6] = 2

        m_img = nib.Nifti1Image(mask, affine)
        m_img.set_qform(affine, code=1)
        m_img.set_sform(affine, code=1)
        nib.save(m_img, str(cdir / filename_pattern.format(case_id=cid, mod="seg")))

    for idx in range(1, num_test + 1):
        cid = f"test_case_{idx:03d}"
        test_ids.append(cid)
        cdir = test_dir / cid
        cdir.mkdir(exist_ok=True)
        for m_i, mod in enumerate(modalities):
            vol = np.zeros(shape_xyz, dtype=np.float32)
            vals = rng.normal(loc=110.0 + 20.0 * m_i, scale=15.0, size=shape_xyz).astype(np.float32)
            vol[brain_ellipsoid] = np.clip(vals[brain_ellipsoid], 5.0, 500.0)
            img = nib.Nifti1Image(vol, affine)
            img.set_qform(affine, code=1)
            img.set_sform(affine, code=1)
            nib.save(img, str(cdir / filename_pattern.format(case_id=cid, mod=mod)))

    pd.DataFrame({"case_id": train_ids}).to_csv(root_dir / "train_manifest.csv", index=False)
    pd.DataFrame({"case_id": test_ids}).to_csv(root_dir / "test_case_ids.csv", index=False)
    (root_dir / "README.md").write_text(
        "# Synthetic Competition Fixture\nModalities: T1, T1ce, T2, FLAIR. Labels: 0, 1, 2, 3.\n",
        encoding="utf-8",
    )

    return {"train_ids": train_ids, "test_ids": test_ids}
