# Visual Recognition using Deep Learning 2026 Spring, Homework 1

Student Name: HSU, PAO-HUA
Student ID: 314581025

## Introduction

This homework includes two Python scripts:
- `data_augmentation.py`: offline augmentation.
- `main.py`: two-stage training/validation with optional inference.

The final report setting uses `timm/resnest200e.in1k` as the main backbone. The final augmentation pipeline combines 2x offline augmentation with online RandomErasing and batch-level mixup/cutmix during training.

## Conda Environment

```bash
conda create -n nycu-cv-hw1 python=3.10 -y
conda activate nycu-cv-hw1
pip install torch torchvision transformers accelerate tqdm pillow
```

## Offline Preprocess and Augmentation

### 1) Build V3 training set with fixed 1.5x policy (class folders required)

This command creates `./data/train_agg_V3` with the V3 policy per class:

- `0.5x` plain images (no mixup, no erasing)
- `0.5x` same-class mixup images
- `0.5x` random-erasing images

```bash
python data_augmentation.py \
	--input-dir ./data/train \
	--output-dir ./data/train_agg_V3 \
	--overwrite \
	--v4-fixed-1p5x \
	--center-crop-size 224 \
	--mixup-alpha 0.2
```

### 2) Build final V4 training set (2x offline augmentation)

This command creates `./data/train_agg_V4`, which corresponds to the final report setting. Each original image is converted into one deterministic preprocessed copy and one additional augmented copy.

```bash
python data_augmentation.py \
	--input-dir ./data/train \
	--output-dir ./data/train_agg_V4 \
	--overwrite \
	--balance-to-max2x \
	--center-crop-size 224 \
	--mixup-alpha 0.2
```

### 3) Build deterministic validation set (`val_aug`)

```bash
python data_augmentation.py \
	--input-dir ./data/val \
	--output-dir ./data/val_aug \
	--overwrite \
	--deterministic-only \
	--copies-per-image 1 \
	--mixup-copies-per-image 0 \
	--center-crop-size 224
```

### 4) Build deterministic test set (`test_aug`)

`./data/test` is usually a flat folder (no class subfolders). This mode is supported with `--deterministic-only`.

```bash
python data_augmentation.py \
	--input-dir ./data/test \
	--output-dir ./data/test_aug \
	--overwrite \
	--deterministic-only \
	--copies-per-image 1 \
	--mixup-copies-per-image 0 \
	--center-crop-size 224
```

## Training then Inference

Run inference right after training:

```bash
python main.py \
	--train-dir ./data/train_agg_V4 \
	--val-dir ./data/val_aug \
	--test-dir ./data/test_aug \
	--output-dir ./checkpoints \
	--batch-size 64 \
	--early-stop-patience 6 \
	--run-inference \
	--prediction-file ./prediction_resnest200e_optuna_V3.csv
```
Output files:
- `checkpoints/<model_name>_finetuned_best.pth`
- `checkpoints/<model_name>_finetuned_last.pth`
- `checkpoints/class_to_idx.pt`

## Inference Only

Use existing checkpoints without training:

```bash
python main.py \
	--inference-only \
	--output-dir ./checkpoints \
	--test-dir ./data/test_aug \
	--prediction-file ./prediction_resnest200e_V4.csv
```

## Notes

- Main report backbone: `timm/resnest200e.in1k`
- Default prediction CSV columns: `image_name,pred_label`

## Performance Snapshot
![alt text](Performance.png)