"""Primary 3D SegResNet-style Asymmetric Residual U-Net and 2.5D Alternative."""

from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.models.blocks import (
    DownsampleTransition3D,
    ResidualBlock2D,
    ResidualBlock3D,
    UpsampleFuse3D,
    make_activation,
    make_norm3d,
)


class SegResUNet3D(nn.Module):
    """Compact Asymmetric 3D Residual U-Net engineered for 4-modality glioma segmentation under a 9h T4 budget.

    Key Design Properties
    ---------------------
    - **Input**: ``(B, 4, D, H, W)`` representing 4 co-registered MRI modalities.
    - **Output**: ``(B, 4, D, H, W)`` raw unnormalized logits for classes ``{0, 1, 2, 3}``
      (plus optional multi-scale auxiliary logits during training when ``deep_supervision=True``).
    - **Asymmetric encoder-decoder**: Deeper residual feature extraction in encoder stages ``[1, 2, 2, 4]``
      paired with a lean spatial recovery decoder ``[1, 1, 1]``, capturing volumetric tumour context
      while keeping total parameters ~10.6M and FP16 training VRAM < 7.5 GB on a 16 GB T4.
    - **Small-batch stability**: GroupNorm throughout (batch size independence).
    - **Strict random initialization**: Explicit Kaiming initialization; zero pretrained dependencies.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 24,
        channel_multipliers: Sequence[int] = (1, 2, 4, 8),
        blocks_per_stage: Sequence[int] = (1, 2, 2, 4),
        decoder_blocks_per_stage: Sequence[int] = (1, 1, 1),
        norm_type: str = "group",
        num_groups: int = 8,
        activation: str = "leaky_relu",
        leaky_relu_slope: float = 0.01,
        dropout: float = 0.1,
        upsample_mode: str = "trilinear",
        deep_supervision: bool = True,
        use_checkpointing: bool = False,
        init_mode: str = "kaiming_normal",
        zero_init_residual: bool = False,
    ) -> None:
        super().__init__()
        if len(channel_multipliers) < 2:
            raise ValueError("SegResUNet3D requires at least 2 encoder stages.")
        if len(blocks_per_stage) != len(channel_multipliers):
            raise ValueError("blocks_per_stage length must match channel_multipliers length.")
        if len(decoder_blocks_per_stage) != len(channel_multipliers) - 1:
            raise ValueError("decoder_blocks_per_stage length must equal len(channel_multipliers) - 1.")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.deep_supervision = bool(deep_supervision)
        self.use_checkpointing = bool(use_checkpointing)

        widths = [int(base_channels * m) for m in channel_multipliers]
        self.widths = widths

        # Stem: 3x3x3 multimodal fusion + spatial dropout option
        self.stem = nn.Conv3d(self.in_channels, widths[0], kernel_size=3, padding=1, bias=False)

        self.encoder_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        num_stages = len(widths)
        for stage_idx, (ch, n_blocks) in enumerate(zip(widths, blocks_per_stage)):
            # Apply dropout primarily in deeper high-channel stages (stage >= 2) to regularize bottleneck
            stage_drop = dropout if stage_idx >= (num_stages - 2) else 0.0
            blocks = nn.Sequential(
                *[
                    ResidualBlock3D(
                        channels=ch,
                        norm_type=norm_type,
                        num_groups=num_groups,
                        activation=activation,
                        leaky_relu_slope=leaky_relu_slope,
                        dropout=stage_drop,
                    )
                    for _ in range(int(n_blocks))
                ]
            )
            self.encoder_stages.append(blocks)
            if stage_idx < num_stages - 1:
                self.downsamples.append(DownsampleTransition3D(ch, widths[stage_idx + 1]))

        # Decoder runs from deepest stage back up to stage 0
        self.upsamples = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()
        self.aux_heads = nn.ModuleList()

        rev_idx_pairs = list(range(num_stages - 1, 0, -1))
        for dec_pos, enc_idx in enumerate(rev_idx_pairs):
            in_ch = widths[enc_idx]
            out_ch = widths[enc_idx - 1]
            self.upsamples.append(UpsampleFuse3D(in_ch, out_ch, mode=upsample_mode))
            n_dec_blocks = int(decoder_blocks_per_stage[dec_pos])
            self.decoder_stages.append(
                nn.Sequential(
                    *[
                        ResidualBlock3D(
                            channels=out_ch,
                            norm_type=norm_type,
                            num_groups=num_groups,
                            activation=activation,
                            leaky_relu_slope=leaky_relu_slope,
                            dropout=0.0,
                        )
                        for _ in range(n_dec_blocks)
                    ]
                )
            )
            # Auxiliary deep-supervision heads for intermediate scales (excluding final full-res stage)
            if enc_idx - 1 > 0:
                self.aux_heads.append(
                    nn.Sequential(
                        make_norm3d(out_ch, norm_type=norm_type, num_groups=num_groups),
                        make_activation(activation, slope=leaky_relu_slope),
                        nn.Conv3d(out_ch, self.num_classes, kernel_size=1, bias=True),
                    )
                )

        self.final_norm = make_norm3d(widths[0], norm_type=norm_type, num_groups=num_groups)
        self.final_act = make_activation(activation, slope=leaky_relu_slope)
        self.head = nn.Conv3d(widths[0], self.num_classes, kernel_size=1, bias=True)

        self.initialize_weights(mode=init_mode, zero_init_residual=zero_init_residual)

    def initialize_weights(self, mode: str = "kaiming_normal", zero_init_residual: bool = False) -> None:
        """Explicitly initialize every learnable parameter from scratch."""
        for module in self.modules():
            if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
                if mode == "kaiming_normal":
                    nn.init.kaiming_normal_(module.weight, a=0.01, mode="fan_out", nonlinearity="leaky_relu")
                elif mode == "kaiming_uniform":
                    nn.init.kaiming_uniform_(module.weight, a=0.01, mode="fan_out", nonlinearity="leaky_relu")
                elif mode == "xavier_uniform":
                    nn.init.xavier_uniform_(module.weight)
                else:
                    raise ValueError(f"Unknown init_mode='{mode}'")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.GroupNorm, nn.InstanceNorm3d)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        if zero_init_residual:
            for module in self.modules():
                if isinstance(module, ResidualBlock3D) and module.norm2.weight is not None:
                    nn.init.zeros_(module.norm2.weight)

    def _run_stage(self, stage: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpointing and self.training and x.requires_grad:
            return checkpoint(stage, x, use_reentrant=False)
        return stage(x)

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        if x.ndim != 5 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"SegResUNet3D expected 5D input (B, {self.in_channels}, D, H, W), got shape={tuple(x.shape)}"
            )

        skips: List[torch.Tensor] = []
        feat = self.stem(x)

        for idx, stage in enumerate(self.encoder_stages):
            feat = self._run_stage(stage, feat)
            if idx < len(self.downsamples):
                skips.append(feat)
                feat = self.downsamples[idx](feat)

        aux_logits: List[torch.Tensor] = []
        aux_idx = 0
        for dec_idx, (up, dec_stage) in enumerate(zip(self.upsamples, self.decoder_stages)):
            skip = skips[-(dec_idx + 1)]
            feat = up(feat, skip)
            feat = self._run_stage(dec_stage, feat)
            if dec_idx < len(self.upsamples) - 1:
                if self.deep_supervision and self.training:
                    aux_logits.append(self.aux_heads[aux_idx](feat))
                aux_idx += 1

        primary_logits = self.head(self.final_act(self.final_norm(feat)))

        if self.deep_supervision and self.training and aux_logits:
            # Order: [full_res, ..., lower_res] -> reverse aux_logits so index 1 is 1/2 scale, index 2 is 1/4 scale
            ordered_aux = list(reversed(aux_logits))
            return (primary_logits, *ordered_aux)

        return primary_logits


class SliceStackUNet25D(nn.Module):
    """Justified 2.5D GDNet-inspired fallback architecture.

    Accepts the identical ``(B, 4, D, H, W)`` volumetric contract (so training, validation, metrics,
    and sliding-window pipelines work seamlessly without code divergence) by stacking ``slice_context``
    adjacent axial slices across the 4 MRI modalities into ``4 * slice_context`` 2D channels and
    predicting ``(B, 4, D, H, W)`` logits slice-by-slice in batched 2D form.

    When to use: Only if dataset inspection reveals extreme axial anisotropy (e.g. thick 5mm clinical
    slices) or if memory-constrained experiments require rapid 2D ablations. For 1mm isotropic
    240x240x155 glioma volumes on a 16 GB T4, ``SegResUNet3D`` is the superior primary model.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        slice_context: int = 3,
        base_channels: int = 32,
        num_groups: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if slice_context % 2 != 1 or slice_context < 1:
            raise ValueError(f"slice_context must be a positive odd integer, got {slice_context}")
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.slice_context = int(slice_context)
        in_2d = self.in_channels * self.slice_context

        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.stem = nn.Conv2d(in_2d, c1, kernel_size=3, padding=1, bias=False)
        self.enc1 = ResidualBlock2D(c1, num_groups=num_groups)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc2 = ResidualBlock2D(c2, num_groups=num_groups)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)
        self.enc3 = ResidualBlock2D(c3, num_groups=num_groups, dropout=dropout)
        self.down3 = nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1, bias=False)
        self.bottleneck = ResidualBlock2D(c4, num_groups=num_groups, dropout=dropout)

        self.up3 = nn.Conv2d(c4, c3, kernel_size=1, bias=False)
        self.fuse3 = nn.Conv2d(c3 * 2, c3, kernel_size=1, bias=False)
        self.dec3 = ResidualBlock2D(c3, num_groups=num_groups)

        self.up2 = nn.Conv2d(c3, c2, kernel_size=1, bias=False)
        self.fuse2 = nn.Conv2d(c2 * 2, c2, kernel_size=1, bias=False)
        self.dec2 = ResidualBlock2D(c2, num_groups=num_groups)

        self.up1 = nn.Conv2d(c2, c1, kernel_size=1, bias=False)
        self.fuse1 = nn.Conv2d(c1 * 2, c1, kernel_size=1, bias=False)
        self.dec1 = ResidualBlock2D(c1, num_groups=num_groups)

        self.head = nn.Conv2d(c1, self.num_classes, kernel_size=1, bias=True)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.01, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected 5D input (B, {self.in_channels}, D, H, W), got {tuple(x.shape)}")
        b, c, d, h, w = x.shape
        pad = self.slice_context // 2
        # Pad replicate along axial depth D so boundary slices retain full context
        x_pad = F.pad(x, (0, 0, 0, 0, pad, pad), mode="replicate")
        # Unfold sliding axial windows of size slice_context -> (B, C, D, H, W, K)
        windows = x_pad.unfold(dimension=2, size=self.slice_context, step=1)
        # Rearrange to (B * D, C * K, H, W)
        x_2d = windows.permute(0, 2, 1, 5, 3, 4).contiguous().view(b * d, c * self.slice_context, h, w)

        s1 = self.enc1(self.stem(x_2d))
        s2 = self.enc2(self.down1(s1))
        s3 = self.enc3(self.down2(s2))
        bn = self.bottleneck(self.down3(s3))

        u3 = F.interpolate(self.up3(bn), size=s3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(self.fuse3(torch.cat([u3, s3], dim=1)))

        u2 = F.interpolate(self.up2(d3), size=s2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(self.fuse2(torch.cat([u2, s2], dim=1)))

        u1 = F.interpolate(self.up1(d2), size=s1.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(self.fuse1(torch.cat([u1, s1], dim=1)))

        out_2d = self.head(d1)  # (B * D, num_classes, H, W)
        logits_5d = out_2d.view(b, d, self.num_classes, h, w).permute(0, 2, 1, 3, 4).contiguous()
        return logits_5d
