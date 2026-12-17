"""Spatial geometry inspection, axis conversion, alignment checks, and reversible resampling.

Explicit Axis Convention
------------------------
Medical NIfTI volumes in BraTS / glioma benchmarks are stored on disk with array dimensions
``(X, Y, Z)`` — here canonically ``(240, 240, 155)`` where ``Z=155`` is the axial slice axis.
PyTorch ``nn.Conv3d`` expects 5D tensors ``(B, C, D, H, W)``.

To keep axial depth in ``D`` and in-plane dimensions in ``(H, W)``, we apply an explicit,
lossless bijection:
- NIfTI ``(X, Y, Z)`` -> Tensor spatial ``(D, H, W) = (Z, X, Y)`` via ``np.transpose(arr, (2, 0, 1))``
  (for 4D ``(C, X, Y, Z)`` -> ``(C, Z, X, Y)`` via ``np.transpose(arr, (0, 3, 1, 2))``).
- Tensor spatial ``(D, H, W)`` -> NIfTI ``(X, Y, Z)`` via ``np.transpose(arr, (1, 2, 0))``.

No silent flipping or affine alteration ever occurs during this axis permutation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom


@dataclass(frozen=True)
class VolumeGeometry:
    """Spatial metadata extracted from a NIfTI header without loading full voxel arrays unnecessarily."""

    shape_xyz: Tuple[int, int, int]
    spacing_xyz: Tuple[float, float, float]
    orientation: Tuple[str, str, str]
    affine: Tuple[Tuple[float, ...], ...]
    qform_code: int
    sform_code: int
    dtype: str

    @property
    def spacing_dhw(self) -> Tuple[float, float, float]:
        """Physical voxel spacing ordered as ``(D=Z, H=X, W=Y)`` in millimetres."""
        sx, sy, sz = self.spacing_xyz
        return (float(sz), float(sx), float(sy))

    @property
    def shape_dhw(self) -> Tuple[int, int, int]:
        """Spatial array dimensions ordered as ``(D=Z, H=X, W=Y)``."""
        nx, ny, nz = self.shape_xyz
        return (int(nz), int(nx), int(ny))

    @property
    def voxel_volume_mm3(self) -> float:
        sx, sy, sz = self.spacing_xyz
        return float(sx * sy * sz)

    @property
    def affine_matrix(self) -> np.ndarray:
        return np.array(self.affine, dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["voxel_volume_mm3"] = round(self.voxel_volume_mm3, 6)
        return payload


def inspect_nifti_geometry(path: Union[str, Path]) -> VolumeGeometry:
    """Read NIfTI header geometry, affine, qform/sform codes, spacing, and orientation."""
    file_path = Path(path)
    img = nib.load(str(file_path))
    header = img.header
    shape = tuple(int(s) for s in img.shape)
    if len(shape) != 3:
        raise ValueError(f"Expected 3D NIfTI volume at {file_path}, got shape={shape}")

    zooms = tuple(float(z) for z in header.get_zooms()[:3])
    affine = np.asarray(img.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
        raise ValueError(f"Invalid or non-finite 4x4 affine in {file_path}: {affine}")

    ornt = tuple(str(code) for code in nib.aff2axcodes(affine))
    qform_code = int(header["qform_code"])
    sform_code = int(header["sform_code"])
    dtype_str = str(header.get_data_dtype())

    return VolumeGeometry(
        shape_xyz=(shape[0], shape[1], shape[2]),
        spacing_xyz=(zooms[0], zooms[1], zooms[2]),
        orientation=(ornt[0], ornt[1], ornt[2]),
        affine=tuple(tuple(float(v) for v in row) for row in affine),
        qform_code=qform_code,
        sform_code=sform_code,
        dtype=dtype_str,
    )


def verify_case_alignment(
    modality_geometries: Dict[str, VolumeGeometry],
    mask_geometry: Optional[VolumeGeometry] = None,
    expected_shape_xyz: Optional[Sequence[int]] = (240, 240, 155),
    affine_atol: float = 1e-3,
    spacing_atol: float = 1e-3,
) -> List[str]:
    """Check inter-modality and mask spatial alignment; return list of violation descriptions (empty if valid)."""
    issues: List[str] = []
    if not modality_geometries:
        return ["No modality geometries provided."]

    ref_mod, ref_geom = next(iter(modality_geometries.items()))
    if expected_shape_xyz is not None and tuple(ref_geom.shape_xyz) != tuple(int(x) for x in expected_shape_xyz):
        issues.append(
            f"Reference modality '{ref_mod}' has shape {ref_geom.shape_xyz}, expected {tuple(expected_shape_xyz)}."
        )

    ref_affine = ref_geom.affine_matrix
    for mod_name, geom in modality_geometries.items():
        if geom.shape_xyz != ref_geom.shape_xyz:
            issues.append(f"Shape mismatch: {mod_name}={geom.shape_xyz} vs {ref_mod}={ref_geom.shape_xyz}")
        if not np.allclose(geom.spacing_xyz, ref_geom.spacing_xyz, atol=spacing_atol):
            issues.append(f"Spacing mismatch: {mod_name}={geom.spacing_xyz} vs {ref_mod}={ref_geom.spacing_xyz}")
        if geom.orientation != ref_geom.orientation:
            issues.append(f"Orientation mismatch: {mod_name}={geom.orientation} vs {ref_mod}={ref_geom.orientation}")
        if not np.allclose(geom.affine_matrix, ref_affine, atol=affine_atol):
            max_diff = float(np.max(np.abs(geom.affine_matrix - ref_affine)))
            issues.append(f"Affine mismatch: {mod_name} vs {ref_mod} (max_abs_diff={max_diff:.6f})")

    if mask_geometry is not None:
        if mask_geometry.shape_xyz != ref_geom.shape_xyz:
            issues.append(f"Mask shape mismatch: mask={mask_geometry.shape_xyz} vs {ref_mod}={ref_geom.shape_xyz}")
        if not np.allclose(mask_geometry.spacing_xyz, ref_geom.spacing_xyz, atol=spacing_atol):
            issues.append(
                f"Mask spacing mismatch: mask={mask_geometry.spacing_xyz} vs {ref_mod}={ref_geom.spacing_xyz}"
            )
        if mask_geometry.orientation != ref_geom.orientation:
            issues.append(
                f"Mask orientation mismatch: mask={mask_geometry.orientation} vs {ref_mod}={ref_geom.orientation}"
            )
        if not np.allclose(mask_geometry.affine_matrix, ref_affine, atol=affine_atol):
            max_diff = float(np.max(np.abs(mask_geometry.affine_matrix - ref_affine)))
            issues.append(f"Mask affine mismatch vs {ref_mod} (max_abs_diff={max_diff:.6f})")

    return issues


def xyz_to_dhw(volume_xyz: np.ndarray) -> np.ndarray:
    """Convert 3D ``(X, Y, Z)`` or 4D ``(C, X, Y, Z)`` array to ``(D, H, W)`` or ``(C, D, H, W)``."""
    if volume_xyz.ndim == 3:
        return np.ascontiguousarray(np.transpose(volume_xyz, (2, 0, 1)))
    if volume_xyz.ndim == 4:
        return np.ascontiguousarray(np.transpose(volume_xyz, (0, 3, 1, 2)))
    raise ValueError(f"xyz_to_dhw expects 3D or 4D array, got shape={volume_xyz.shape}")


def dhw_to_xyz(volume_dhw: np.ndarray) -> np.ndarray:
    """Invert ``xyz_to_dhw``: convert ``(D, H, W)`` -> ``(X, Y, Z)`` or ``(C, D, H, W)`` -> ``(C, X, Y, Z)``."""
    if volume_dhw.ndim == 3:
        return np.ascontiguousarray(np.transpose(volume_dhw, (1, 2, 0)))
    if volume_dhw.ndim == 4:
        return np.ascontiguousarray(np.transpose(volume_dhw, (0, 2, 3, 1)))
    raise ValueError(f"dhw_to_xyz expects 3D or 4D array, got shape={volume_dhw.shape}")


def resample_volume_reversible(
    volume: np.ndarray,
    target_shape: Sequence[int],
    is_mask: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Resample a 3D or 4D volume to ``target_shape`` and record metadata for exact inverse reconstruction.

    Uses cubic spline (order=3) for continuous MRI modalities and nearest-neighbour (order=0) for integer masks.
    Never called silently; only invoked when explicit resampling is enabled.
    """
    orig_shape = volume.shape[-3:]
    tgt_shape = tuple(int(s) for s in target_shape)
    if orig_shape == tgt_shape:
        return volume, {"resampled": False, "original_shape": orig_shape, "target_shape": tgt_shape}

    factors = tuple(t / o for o, t in zip(orig_shape, tgt_shape))
    order = 0 if is_mask else 3

    if volume.ndim == 3:
        out = zoom(volume, zoom=factors, order=order, mode="nearest", prefilter=(not is_mask))
    elif volume.ndim == 4:
        channels = [
            zoom(volume[c], zoom=factors, order=order, mode="nearest", prefilter=(not is_mask))
            for c in range(volume.shape[0])
        ]
        out = np.stack(channels, axis=0)
    else:
        raise ValueError(f"Expected 3D or 4D volume for resampling, got shape={volume.shape}")

    if is_mask:
        out = out.astype(volume.dtype, copy=False)

    meta = {
        "resampled": True,
        "original_shape": orig_shape,
        "target_shape": tgt_shape,
        "factors": factors,
    }
    return out, meta


def restore_original_geometry(
    prediction: np.ndarray,
    resample_meta: Dict[str, Any],
    is_mask: bool = True,
) -> np.ndarray:
    """Invert ``resample_volume_reversible`` back to ``original_shape``."""
    if not resample_meta.get("resampled", False):
        return prediction
    orig_shape = resample_meta["original_shape"]
    restored, _ = resample_volume_reversible(prediction, target_shape=orig_shape, is_mask=is_mask)
    return restored


def save_prediction_nifti(
    mask_dhw: np.ndarray,
    reference_nifti_path: Union[str, Path],
    output_path: Union[str, Path],
    expected_labels: Sequence[int] = (0, 1, 2, 3),
) -> VolumeGeometry:
    """Export a ``(D, H, W)`` integer segmentation mask as ``.nii.gz`` inheriting reference affine & header."""
    if mask_dhw.ndim != 3:
        raise ValueError(f"Expected 3D mask_dhw (D, H, W), got shape={mask_dhw.shape}")

    unique_vals = set(np.unique(mask_dhw).tolist())
    allowed = set(int(v) for v in expected_labels)
    if not unique_vals.issubset(allowed):
        raise ValueError(f"Mask contains unexpected label values {sorted(unique_vals)}; allowed={sorted(allowed)}")

    mask_xyz = dhw_to_xyz(mask_dhw).astype(np.uint8, copy=False)
    ref_img = nib.load(str(reference_nifti_path))
    if mask_xyz.shape != tuple(int(s) for s in ref_img.shape[:3]):
        raise ValueError(
            f"Export mask XYZ shape {mask_xyz.shape} does not match reference input shape {ref_img.shape[:3]}"
        )

    header = ref_img.header.copy()
    header.set_data_dtype(np.uint8)
    # Copy exact sform and qform from reference MRI so physical coordinates match identically
    qform, qcode = ref_img.get_qform(coded=True)
    sform, scode = ref_img.get_sform(coded=True)

    out_img = nib.Nifti1Image(mask_xyz, ref_img.affine, header=header)
    if qform is not None and int(qcode) > 0:
        out_img.set_qform(qform, code=int(qcode))
    if sform is not None and int(scode) > 0:
        out_img.set_sform(sform, code=int(scode))

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, str(dest))
    return inspect_nifti_geometry(dest)
