# A 3D residual U-Net trained from scratch for glioma sub-region segmentation

**Subtitle:** Pixels to Prognosis Round 2 - one T4, 36 epochs, 74.06 / 85 on our own held-out validation patients

## 1. Thought process

The score is 85 points of segmentation quality, and 25 of them go to enhancing tumour (ET), the smallest and most irregular region. Our plan was therefore to (a) get a robust, well-understood 3D baseline trained end to end inside the compute budget, (b) spend design effort where the points are (ET sampling, a loss that optimises WT/TC/ET directly, no destructive post-processing that could lose small lesions), and (c) measure everything with the organiser's own formula rather than with loss values.

We audited all 457 training and 115 test cases before training: every case has the four modalities (`t1n`, `t1c`, `t2w`, `t2f`), shape 240x240x155, 1 mm isotropic voxels, matching geometry across modalities and labels only in {0,1,2,3}. 468 modality files are stored as a folder of the same name containing one file; the pipeline resolves these automatically. Label voxel fractions are background 98.9%, necrotic/non-enhancing 0.15%, edema 0.67%, ET 0.24%. 20 of 457 training cases have no ET, so a prediction of any ET there scores zero for that region.

## 2. Preprocessing pipeline

- Each modality is loaded as float32 and clipped to its 0.5-99.5 percentile range inside the non-zero brain mask, then z-scored over brain voxels only. Background is re-set to zero, so the model sees a consistent intensity scale across scanners.
- Volumes are used at native 1 mm resolution with no cropping or resampling (all cases already share the same grid), so predictions map back to the input affine exactly. The array is transposed (X,Y,Z) to (D,H,W) for PyTorch and transposed back on export, and the input scan's affine and header are reused for each output mask.
- Training uses random 128x128x128 patches. With probability 0.67 the patch is centred on a tumour voxel, and with probability 0.35 of those it is centred on an ET voxel (when the case has ET); otherwise it is centred on healthy brain so the network also learns to suppress false positives.
- Augmentation (applied identically to all four modalities and the mask): random flips on all three axes, 90-degree axial rotations, per-modality intensity scale and shift, gamma, and mild Gaussian noise. We disabled small-angle rotation and zoom because they are interpolation-heavy and CPU-bound on Kaggle's four cores, and we did not test their effect.
- Preprocessed volumes are cached on disk as float16 to keep the GPU fed.
- Validation split: 388 training / 69 validation patients, fixed with seed 42, stratified by ET presence and whole-tumour size quartile, split at the patient level (no overlap, checked).

## 3. Architecture

A SegResNet-style asymmetric 3D residual U-Net (10.6M parameters): four resolution levels with widths 24-48-96-192, residual blocks per stage [1,2,2,4], lightweight decoder, trilinear upsampling, GroupNorm (8 groups), LeakyReLU, spatial dropout 0.1 in deep stages, and deep supervision heads at 1/2 and 1/4 resolution. We chose it because it is a published, proven design for BraTS-type data; a residual encoder trains stably from random initialisation; GroupNorm is appropriate for the tiny 3D batch size (2 patches); and 10.6M parameters trains comfortably on a 16 GB T4 in mixed precision. All weights are randomly initialised (Kaiming normal); no pretrained weights or external data were used. A 2.5D alternative exists in the repository but was not trained.

## 4. Training strategy

| Item | Setting |
|---|---|
| Loss | Cross-entropy (class weights 0.5/1/1/1.25) + multiclass soft Dice + 0.5 x region Dice on WT/TC/ET; deep-supervision weights 1, 0.5, 0.25 |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4 |
| Schedule | 5-epoch linear warm-up, cosine decay to 1e-6 over 36 epochs |
| Batch | 2 patches x 2 gradient-accumulation steps = 4 |
| Stabilisers | fp16 mixed precision, gradient clipping at 1.0, EMA of weights (decay 0.995); validation and test inference use the EMA weights |
| Patches per epoch | 2 per patient, 388 patients |
| Seed | 42 (non-deterministic cuDNN) |
| Model selection | Highest competition score on the 69 validation patients, evaluated every 6 epochs; the final epoch was best |

The region-Dice term matters because the metric is computed on nested regions (WT = 1+2+3, TC = 1+3, ET = 3), not on the four exclusive labels. The 36-epoch length was set from measured speed (about 373 s per epoch) to leave headroom under the 9 T4-hour limit; it was not tuned.

## 5. Inference

Full 240x240x155 volumes are processed by sliding-window inference with 128^3 windows, 50% overlap and Gaussian blending, using EMA weights, followed by argmax. No test-time augmentation and no post-processing were used: component removal and ET-to-necrosis relabelling are implemented but switched off, because we had no validation evidence that they help and they can remove true small lesions. The 115 predictions were verified: 115 files named `<case_id>.nii.gz`, all 240x240x155, labels only 0-3, no sub-folders or duplicates.

## 6. Results (69 held-out validation patients)

These numbers come from our own validation split, computed with our implementation of the published scoring formula. They are not the hidden-test score.

| Region / criterion | Dice | HD95 (mm, mean over finite cases) | Points |
|---|---|---|---|
| Whole tumour (WT) | 0.895 | 10.2 | 17.91 / 20 |
| Tumour core (TC) | 0.854 | 6.6 | 17.48 / 20 |
| Enhancing tumour (ET) | 0.855 | 4.1 | 21.95 / 25 |
| Lesion-wise sensitivity | - | - | 7.51 / 10 (mean sensitivity 0.751) |
| False-positive control | - | - | 9.20 / 10 (mean FP volume 1.27 cm^3) |
| **Total** | | | **74.06 / 85 (87.1%)** |

Validation score during training: 67.6 (epoch 6), 71.3 (12), 72.3 (18), 73.1 (24), 73.8 (30), 74.1 (36). It was still rising slowly at the end, so the model is probably under-trained rather than overfitted. The per-patient score has a heavy lower tail: median 78.6, mean 74.1, minimum 29.1.

## 7. Where the model fails

- **Missed separate lesions (the largest loss, 2.5 of 10 points).** 29 of 69 patients have at least one ground-truth lesion that the prediction does not touch. On average, ground truth has 3.1 lesions per patient and the model overlaps 1.5. These are mostly small satellite lesions; the loss is dominated by large lesions and the model rarely fires on tiny ones.
- **Missed or under-segmented ET with a core error.** R2-0490 (score 29.1) has TC and ET Dice of 0, with the core mislabelled as edema. R2-0112 and R2-0053 behave similarly. ET is also where the score is most fragile: a missed ET region scores zero for that case.
- **Over-segmented edema and disconnected false positives.** R2-0576 has WT Dice 0.47 and 24 cm^3 of false-positive volume, and R2-0149 and R2-0110 have 18-21 cm^3. Our automatic tagging flagged false-positive components in 11 patients and poor WT boundaries in 9.
- **Boundaries.** WT HD95 (10.2 mm) is the weakest boundary metric; edema borders are fuzzy and a few outlier cases dominate the mean.

Likely improvements, not done here: longer training (the curve had not plateaued), flip test-time augmentation, validated component filtering, a larger patch or network, and sampling that over-weights small satellite lesions. We did not run an ablation, so we cannot say how much each would help.

## 8. Compute used

All numbers below are measured from the run log and ledger (Kaggle private notebook, competition data attached, internet off).

| Stage | Hardware | Duration |
|---|---|---|
| Data audit and split (full voxel scan of 457 + 115 cases) | CPU | 8.7 min |
| Training, 36 epochs, one session | 1 x Tesla T4 (see note) | 280.8 min = **4.68 GPU-hours** |
| Final validation (69 patients) | 1 x T4 | 10.2 min |
| Test inference (115 cases) + packaging | 1 x T4 | 13.9 min |
| Whole notebook session | | 5.23 h wall-clock |

Kaggle allocated two T4 GPUs to the session, but the code restricted itself to GPU 0 (`CUDA_VISIBLE_DEVICES=0`); the second GPU was idle. Training used 4.68 single-T4 hours, within the 9-hour budget; if both allocated GPUs were counted the figure would be about 9.4 GPU-hours, which is why we state it explicitly. Before the final run we also ran two short test sessions (the first ran on CPU only because the account's GPU access was not yet enabled; the second used a GPU for about 12 minutes on 15 patients for a smoke test). These did not contribute weights to the final model, which was trained from scratch in the single session above. Total Kaggle GPU quota consumed across all sessions: 5.44 hours.

## 9. Reproducibility and limitations

Seed 42; configs are in the repository and in the attached dataset (`final_*.yaml`); the notebook runs audit, training, validation and inference end to end. This is a single training run with one seed on a single validation split of 69 patients, so scores have sampling uncertainty (the lowest-scoring patients alone move the mean by several points). The final model was chosen using that same validation set, so the reported number is slightly optimistic. The model has not been clinically validated and must not be used for treatment decisions.
