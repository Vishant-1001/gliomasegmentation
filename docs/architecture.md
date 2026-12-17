# Architecture Design & Engineering Rationale

## 1. Architectural Selection Under Competition Constraints

| Constraint | Implication for Architecture Design |
|---|---|
| **Dataset**: 457 labelled 3D training cases (`240 × 240 × 155`, 4 MRI modalities) | Strong enough sample size to train a ~10M-parameter 3D residual U-Net from scratch without severe overfitting, provided spatial/intensity augmentations and dropout regularization are active. |
| **Compute Budget**: **9.0 NVIDIA T4 GPU-hours** (16 GB VRAM, Turing Tensor Cores) | Rules out heavy 3D Vision Transformers (UNETR/Swin-UNETR), multi-fold 5-model nnU-Net ensembles, and 32 GB V100-scale VAE branches (original Myronenko BraTS 2018 used `160×192×128` crops + VAE reconstruction on 32 GB V100s). |
| **Random Initialization Only** (no pretrained weights) | Pre-activation residual blocks + **GroupNorm** + **multi-scale Deep Supervision** provide direct, well-conditioned gradient paths from scratch, unlike deep vanilla Conv-BN stacks or data-hungry ViT backbones. |
| **Evaluation Metric**: 85 segmentation points = WT (20) + TC (20) + ET (25) + Lesion Sensitivity (10) + FP Volume Control (10), combining `0.7 × Dice + 0.3 × S_HD95` | Requires true **3D volumetric context** across axial, coronal, and sagittal planes so 3D surface distances (`HD95` in mm) and 3D 26-connected components (lesion sensitivity & FP volume) remain coherent across slices. |

### Why Primary 3D Asymmetric SegResNet (`SegResUNet3D`) Over Pure 2.5D (`SliceStackUNet25D`)?
We evaluated both paradigms (including the 2025/2026 **GDNet** 2.5D slice-stack framework, which feeds 3 adjacent axial slices × 4 modalities = 12 channels into a GroupNorm 2D U-Net with EMA and tumour-aware sampling):

1. **Where 3D wins**: Standard `240 × 240 × 155` BraTS-style co-registered glioma volumes are resampled to `1 × 1 × 1 mm³` isotropic spacing. A 3-slice 2.5D window only sees `3 mm` of superior–inferior (`Z`) context while seeing `240 mm` in-plane—causing slice-to-slice "staircase" jitter that degrades **3D HD95** (worth `0.3 × 65 = 19.5` points) and creates isolated single-slice false-positive islands that hurt **FP Control** (10 points). A `128 × 128 × 128` 3D patch sees `128 mm` isotropically in all three anatomical planes.
2. **What we adopted from GDNet & Myronenko SegResNet**:
   - **Asymmetric encoder-decoder** (`[1, 2, 2, 4]` encoder residual blocks vs `[1, 1, 1]` lightweight decoder blocks, without Myronenko's memory-heavy VAE branch).
   - **GroupNorm (`G=8`)** for batch-size-independent normalization at `batch_size=2`.
   - **Exponential Moving Average (`EMA`, decay `0.995`)** of model weights for smoother validation generalization at near-zero compute cost.
   - **Tumour-aware + ET-focused patch sampling** (`foreground_prob=0.67`, `et_focus_prob=0.35`) paired with healthy-brain background sampling (`0.33`) to suppress false positives.
3. **When to switch to our included `unet25d` (`SliceStackUNet25D`) fallback**: If live Kaggle dataset audit (`Section 5`) unexpectedly reveals non-isotropic thick-slice clinical geometry (e.g., `5 mm` axial slice spacing) or if rapid 20-minute hyper-ablation sweeps are desired, setting `architecture: "unet25d"` in `configs/model.yaml` switches seamlessly to the 12-channel 2.5D residual backbone while keeping the exact same `(B, 4, D, H, W)` pipeline contract.

---

## 2. Primary Model Topology (`SegResUNet3D`)

```mermaid
flowchart TD
    IN["4-Modality Input Patch<br/>(B, 4, 128, 128, 128)<br/>[T1, T1ce, T2, FLAIR]"] --> STEM["3x3x3 Stem Conv3d<br/>(B, 24, 128, 128, 128)"]
    STEM --> E0["Encoder Stage 0: 1x Pre-Act ResBlock3D<br/>GroupNorm(8) + LeakyReLU + 3x3x3 Conv<br/>(B, 24, 128, 128, 128)"]
    E0 -->|"Skip 0"| D0
    E0 --> DS1["Downsample 1: Stride-2 3x3x3 Conv3d<br/>(B, 48, 64, 64, 64)"]
    DS1 --> E1["Encoder Stage 1: 2x Pre-Act ResBlock3D<br/>(B, 48, 64, 64, 64)"]
    E1 -->|"Skip 1"| D1
    E1 --> DS2["Downsample 2: Stride-2 3x3x3 Conv3d<br/>(B, 96, 32, 32, 32)"]
    E2["Encoder Stage 2: 2x Pre-Act ResBlock3D + Dropout3d(0.1)<br/>(B, 96, 32, 32, 32)"]
    DS2 --> E2
    E2 -->|"Skip 2"| D2
    E2 --> DS3["Downsample 3: Stride-2 3x3x3 Conv3d<br/>(B, 192, 16, 16, 16)"]
    DS3 --> BN["Bottleneck Stage 3: 4x Pre-Act ResBlock3D + Dropout3d(0.1)<br/>(B, 192, 16, 16, 16)"]

    BN --> D2["UpsampleFuse3D (1x1x1 Proj + Trilinear + Concat + 1x1x1)<br/>+ 1x ResBlock3D -> (B, 96, 32, 32, 32)"]
    D2 -.->|"Train Only: Aux Head 2 (w=0.25)"| AUX2["Aux Logits 1/4 Scale<br/>(B, 4, 32, 32, 32)"]
    D2 --> D1["UpsampleFuse3D + 1x ResBlock3D<br/>(B, 48, 64, 64, 64)"]
    D1 -.->|"Train Only: Aux Head 1 (w=0.50)"| AUX1["Aux Logits 1/2 Scale<br/>(B, 4, 64, 64, 64)"]
    D1 --> D0["UpsampleFuse3D + 1x ResBlock3D<br/>(B, 24, 128, 128, 128)"]
    D0 --> HEAD["GroupNorm(8) + LeakyReLU + 1x1x1 Conv3d Head<br/>Primary Logits (B, 4, 128, 128, 128)"]
```

### Detailed Specification
- **Input Multimodal Fusion**: All four co-registered modalities (`T1`, `T1ce`, `T2`, `FLAIR`) enter simultaneously at full spatial resolution via a `4 -> 24` `3×3×3` stem convolution so early layers immediately learn cross-modality contrast differences (e.g., `T1ce - T1` enhancement for ET, `FLAIR / T2` hyperintensity vs `T1` hypointensity for edema vs CSF).
- **Output Classes & Hierarchy Guarantee**: Outputs 4 mutually exclusive class logits `(0: Background, 1: NCR/NET, 2: Edema, 3: ET)`. Because every voxel receives a single discrete label `y in {0, 1, 2, 3}`, the nested competition subregions (`ET = {3}`, `TC = {1, 3}`, `WT = {1, 2, 3}`) **mathematically guarantee** `ET ⊆ TC ⊆ WT` with zero possibility of topological contradiction.
- **Normalization**: `GroupNorm(num_groups=8)` across all encoder/decoder blocks. `BatchNorm3d` is deliberately rejected because 3D patch batch sizes (`B = 2`) produce noisy batch statistics and train/eval running-mean drift across heterogeneous tumour sizes.
- **Memory-Efficient Upsampling**: Uses `1×1×1 Conv3d` channel reduction followed by parameter-free `trilinear` interpolation aligned dynamically to `skip.shape[2:]` + `1×1×1` skip-concatenation fusion, avoiding 3D checkerboard artifacts and lowering peak activation VRAM compared to `ConvTranspose3d`.
- **Measured Parameter & Analytic Memory Profile (`base_channels = 24`)**:
  - Total / Trainable Parameters: **10,601,244** (`40.44 MB` in FP32).
  - Analytic FP16 AMP training footprint at `B = 2`, `patch = 128³`: **~3.68 GB** (leaves generous headroom inside a 16 GB T4 for PyTorch CUDA caching allocator fragmentation).

---

## 3. Compound Competition-Aligned Loss Design

Training optimizes `CombinedSegmentationLoss` wrapped in `DeepSupervisionLossWrapper` (`weights = [1.0, 0.5, 0.25]`):

$$\mathcal{L}_{\text{total}} = w_{\text{CE}}\,\mathcal{L}_{\text{WCE}} + w_{\text{Dice}}\,\mathcal{L}_{\text{SoftDice}(1,2,3)} + w_{\text{Region}}\,\mathcal{L}_{\text{NestedRegionDice}(\text{WT},\text{TC},\text{ET})}$$

1. **Weighted Multiclass Cross-Entropy (`w_CE = 1.0`, weights `[0.5, 1.0, 1.0, 1.25]`)**: Provides smooth, well-behaved per-voxel gradients from epoch 0 (when Soft Dice gradients alone can be flat or noisy under random initialization) while mildly down-weighting background (`0.5`) and modestly up-weighting small Enhancing Tumour (`1.25`) without causing unvalidated false-positive ET hallucinations.
2. **Foreground Multiclass Soft Dice (`w_Dice = 1.0`)**: Optimizes discrete class overlap for NCR/NET (`1`), Edema (`2`), and ET (`3`) in explicit **FP32** precision (preventing FP16 sum overflow across `2.1M` patch voxels).
3. **Nested Regional Soft Dice (`w_Region = 0.5`, region weights `[20/65, 20/65, 25/65]`)**: Directly supervises `P(WT) = P1+P2+P3`, `P(TC) = P1+P3`, and `P(ET) = P3` weighted identically to the competition's 65 regional points.

---

## 4. Honest Limitations & Known Risks

1. **Patch Context Boundary (`128³` inside `155 × 240 × 240`)**: While `128³` covers the vast majority of brain foreground, giant pan-hemispheric gliomas spanning >13 cm rely on 50%-overlapping Gaussian-blended sliding-window inference to aggregate global context.
2. **Empty-ET Cliff Penalty (25 Points)**: Under competition rules, predicting even **1 false-positive ET voxel** on a lower-grade glioma patient whose ground-truth ET is empty drops that patient's ET score from **25.0 points to 0.0 points** (`Dice=0`, `S_HD=0`). Our post-processing module includes `replace_tiny_et_with_ncr` (which relabels sub-threshold ET dust to label `1` NCR rather than background, preserving TC and WT while protecting empty-ET cases), **disabled by default** so you can tune `min_et_volume_mm3` strictly on the 69-patient validation scorecard (`validation_results.csv`) rather than guessing blindly.
3. **Single-Model T4 Budget Ceiling**: 9.0 T4 GPU-hours allows one well-converged 3D model (or 1 primary run + lightweight validation threshold tuning), not a 5-fold full-epoch ensemble. EMA weights (`decay=0.995`) provide "temporal ensembling" inside a single training run at zero extra GPU-hour cost.
