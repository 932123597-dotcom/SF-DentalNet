# SF-DentalNet

Reference implementation accompanying *Spatial and Fourier feature fusion for ex vivo tooth surface classification with white-light and 405 nm fluorescence images*.

SF-DentalNet classifies paired RGB images of the same tooth surface region. Its three streams encode white-light spatial features with ConvNeXt-Tiny and white channel attention, fluorescence spatial features with SwinV2-Tiny, and fluorescence Fourier features with a three-block CNN. Concatenation yields a 1536-dimensional representation for three-class prediction.

## Installation

Use Python 3.9 or 3.11 and install the dependencies in a dedicated environment. The pinned PyTorch and torchvision versions also have CUDA builds listed in the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/).

```shell
python -m pip install -r requirements.txt
```

The training command initializes the two spatial backbones with the `timm` presets `convnext_tiny.in12k_ft_in1k` and `swinv2_tiny_window16_256.ms_in1k`. The first run needs network access or an existing local weight cache. CUDA is selected when available. CPU execution is supported, and `--no-pretrained` permits offline tests with random initialization.

## Data manifest

The study images, patient split manifest, and trained weights are held separately. Contact the corresponding authors to request study data. Work with prepared 512 × 512 RGB region crops, paired spatially across the two imaging modes. Each manifest row identifies one pair. The example CSV uses placeholder IDs and paths to illustrate the required columns.

| Column | Value |
| --- | --- |
| `pair_id` | Unique ID of the paired sample |
| `patient_id` | Pseudonymous group ID, consistent across all samples from one patient |
| `split` | `train`, `val`, or `test` from the fixed study split |
| `label` | `sound_surface`, `shallow_caries`, or `deposits` |
| `white_path` | Path to the white-light crop |
| `fluorescence_path` | Path to the matching 405 nm fluorescence crop |

Relative image paths are resolved against the manifest directory, or against `--data-root` if supplied. Every split must contain all three classes. The loader checks that no patient appears in multiple splits. With `--check-paper-counts` it also checks the reported 180 patients and the train/validation/test class counts from the manuscript. Matching counts alone do not identify the original split. Use the original study assignments to rerun the paper protocol.

## Training and evaluation

```shell
python train.py --manifest data/study_manifest.csv --out runs/sf_dentalnet --check-paper-counts
python evaluate.py --manifest data/study_manifest.csv --checkpoint runs/sf_dentalnet/seed_42/best_ema.pt --out runs/reevaluation
```

Training uses seeds 42, 2024, and 3407 by default. The preset follows paired augmentation, class-weighted cross-entropy and inverse-square-root class sampling, and a fused loss plus 0.20 times the mean auxiliary loss. It uses AdamW, batch size 4, gradient clipping at 1.0, an 80-epoch cosine schedule, EMA with decay 0.999, and a patience of 20 epochs based on validation macro F1. Each run saves the best EMA checkpoint, per-pair test probabilities, and metrics. The summary reports means, sample standard deviations, and the pooled row-normalized confusion matrix. Accuracy, F1, and AUC are expressed on a 0–1 scale.

Use `--variant spatial_fusion`, `--variant white_fourier`, or `--variant spatial_control` with a separate output directory to run the three frequency-input comparisons. The spatial control feeds the standardized fluorescence tensor directly into the same auxiliary CNN. SF-DentalNet, the white Fourier variant, and the spatial control have the same trainable parameter count.

For a short end-to-end pipeline check on your own small paired dataset, omit `--check-paper-counts` and add `--epochs 1 --seeds 42 --no-pretrained`.

## Occlusion sensitivity

```shell
python occlusion.py --manifest data/study_manifest.csv --checkpoint runs/sf_dentalnet/seed_42/best_ema.pt --pair-id TEST_PAIR_ID --out runs/occlusion.npz
```

Choose a correctly classified test pair. The script writes one normalized probability-drop map per modality. With fluorescence perturbations, both fluorescence branches receive features derived from the perturbed input. The defaults use a 32-pixel patch and a 16-pixel stride.

The code implements the manuscript architecture and procedures. The reported paper scores require the original study data and split and an independent full rerun.
