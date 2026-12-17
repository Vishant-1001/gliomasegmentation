"""Configurable 3D spatial and intensity augmentations for 4-modality MRI + segmentation masks."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import affine_transform


class MultimodalAugmentor3D:
    """Applies anatomically conservative 3D spatial transforms jointly to all 4 MRI modalities and mask,
    followed by MRI-only intensity transforms that never alter segmentation labels.

    Every single transformation can be toggled or disabled via ``config``.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        cfg = config or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.flip_prob = float(cfg.get("flip_prob", 0.5))
        self.flip_axes = [int(a) for a in cfg.get("flip_axes", [0, 1, 2])]
        self.rotate90_prob = float(cfg.get("rotate90_prob", 0.3))
        self.small_rotation_prob = float(cfg.get("small_rotation_prob", 0.2))
        self.max_rotation_deg = float(cfg.get("max_rotation_deg", 10.0))
        self.scale_prob = float(cfg.get("scale_prob", 0.2))
        self.scale_range = tuple(float(x) for x in cfg.get("scale_range", [0.9, 1.1]))

        self.intensity_scale_prob = float(cfg.get("intensity_scale_prob", 0.3))
        self.intensity_scale_range = tuple(float(x) for x in cfg.get("intensity_scale_range", [0.9, 1.1]))
        self.intensity_shift_prob = float(cfg.get("intensity_shift_prob", 0.3))
        self.intensity_shift_range = tuple(float(x) for x in cfg.get("intensity_shift_range", [-0.1, 0.1]))
        self.gamma_prob = float(cfg.get("gamma_prob", 0.2))
        self.gamma_range = tuple(float(x) for x in cfg.get("gamma_range", [0.85, 1.15]))
        self.gaussian_noise_prob = float(cfg.get("gaussian_noise_prob", 0.2))
        self.gaussian_noise_std = float(cfg.get("gaussian_noise_std", 0.03))

    def __call__(
        self,
        image_cdhw: np.ndarray,
        mask_dhw: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if not self.enabled:
            return image_cdhw, mask_dhw

        gen = rng if rng is not None else np.random.default_rng()
        img = image_cdhw.astype(np.float32, copy=True)
        msk = mask_dhw.copy() if mask_dhw is not None else None

        # 1. Random axis reflections (D=0, H=1, W=2 -> spatial axes 1, 2, 3 on 4D image)
        for axis in self.flip_axes:
            if self.flip_prob > 0 and gen.random() < self.flip_prob:
                img = np.flip(img, axis=axis + 1)
                if msk is not None:
                    msk = np.flip(msk, axis=axis)

        # 2. Exact 90-degree axial rotations in (H, W) plane when H == W (lossless, no interpolation blur)
        if self.rotate90_prob > 0 and img.shape[2] == img.shape[3] and gen.random() < self.rotate90_prob:
            k = int(gen.integers(1, 4))
            img = np.rot90(img, k=k, axes=(2, 3))
            if msk is not None:
                msk = np.rot90(msk, k=k, axes=(1, 2))

        # 3. Combined continuous small axial rotation + mild isotropic scaling (single affine interpolation pass)
        do_rot = self.small_rotation_prob > 0 and gen.random() < self.small_rotation_prob
        do_scale = self.scale_prob > 0 and gen.random() < self.scale_prob
        if do_rot or do_scale:
            angle_rad = np.deg2rad(float(gen.uniform(-self.max_rotation_deg, self.max_rotation_deg))) if do_rot else 0.0
            scale = float(gen.uniform(self.scale_range[0], self.scale_range[1])) if do_scale else 1.0
            img, msk = self._apply_spatial_affine(img, msk, angle_rad=angle_rad, scale=scale)

        # 4. MRI-only intensity transforms (strictly restricted to non-zero brain foreground; mask untouched)
        fg = np.abs(img) > 1e-7

        if self.intensity_scale_prob > 0:
            for c in range(img.shape[0]):
                if gen.random() < self.intensity_scale_prob:
                    factor = float(gen.uniform(self.intensity_scale_range[0], self.intensity_scale_range[1]))
                    img[c][fg[c]] *= factor

        if self.intensity_shift_prob > 0:
            for c in range(img.shape[0]):
                if gen.random() < self.intensity_shift_prob:
                    shift = float(gen.uniform(self.intensity_shift_range[0], self.intensity_shift_range[1]))
                    img[c][fg[c]] += shift

        if self.gamma_prob > 0:
            for c in range(img.shape[0]):
                if gen.random() < self.gamma_prob and np.any(fg[c]):
                    gamma = float(gen.uniform(self.gamma_range[0], self.gamma_range[1]))
                    vals = img[c][fg[c]]
                    vmin, vmax = float(vals.min()), float(vals.max())
                    if vmax - vmin > 1e-6:
                        scaled = np.clip((vals - vmin) / (vmax - vmin), 0.0, 1.0)
                        img[c][fg[c]] = (scaled**gamma) * (vmax - vmin) + vmin

        if self.gaussian_noise_prob > 0 and gen.random() < self.gaussian_noise_prob:
            std = float(gen.uniform(0.0, self.gaussian_noise_std))
            if std > 0.0:
                noise = gen.normal(0.0, std, size=img.shape).astype(np.float32)
                img[fg] += noise[fg]

        img = np.ascontiguousarray(img, dtype=np.float32)
        if msk is not None:
            msk = np.ascontiguousarray(msk, dtype=mask_dhw.dtype)
        return img, msk

    @staticmethod
    def _apply_spatial_affine(
        img_cdhw: np.ndarray,
        msk_dhw: Optional[np.ndarray],
        angle_rad: float,
        scale: float,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply centered rotation around D axis + isotropic scaling via backward mapping."""
        _, d, h, w = img_cdhw.shape
        center = np.array([(d - 1) / 2.0, (h - 1) / 2.0, (w - 1) / 2.0], dtype=np.float64)

        cos_a = float(np.cos(angle_rad))
        sin_a = float(np.sin(angle_rad))
        # Inverse matrix mapping output coordinates -> input coordinates
        inv_scale = 1.0 / scale
        rot_inv = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cos_a, sin_a],
                [0.0, -sin_a, cos_a],
            ],
            dtype=np.float64,
        )
        matrix = rot_inv * inv_scale
        offset = center - matrix @ center

        warped_img = np.empty_like(img_cdhw, dtype=np.float32)
        for c in range(img_cdhw.shape[0]):
            warped_img[c] = affine_transform(
                img_cdhw[c],
                matrix=matrix,
                offset=offset,
                order=1,  # Trilinear interpolation for MRI
                mode="constant",
                cval=0.0,
                prefilter=False,
            )

        warped_msk = None
        if msk_dhw is not None:
            warped_msk = affine_transform(
                msk_dhw,
                matrix=matrix,
                offset=offset,
                order=0,  # Nearest-neighbour interpolation preserves discrete labels {0, 1, 2, 3}
                mode="constant",
                cval=0,
                prefilter=False,
            ).astype(msk_dhw.dtype, copy=False)

        return warped_img, warped_msk
