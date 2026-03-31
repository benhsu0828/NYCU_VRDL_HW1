#!/usr/bin/env python3
"""Two-stage training script (train + validation) for image classification."""

import argparse
import csv
import random
from pathlib import Path

import timm
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def clone_state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and validate an image classifier with two-stage fine-tuning.")

    parser.add_argument("--train-dir", type=Path, default=Path("./data/train_agg"), help="Training folder")
    parser.add_argument("--val-dir", type=Path, default=Path("./data/val"), help="Validation folder")
    parser.add_argument("--output-dir", type=Path, default=Path("./checkpoints"), help="Checkpoint output folder")

    parser.add_argument(
        "--model-name",
        type=str,
        default="timm/resnest200e.in1k", #default="timm/res2next50.in1k",
        help="Model name (supports timm/* as HF Hub timm model IDs)",
    )
    parser.add_argument("--num-classes", type=int, default=100, help="Number of labels")

    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")

    parser.add_argument("--epochs-stage1", type=int, default=5, help="Stage 1 epochs (head only)")
    parser.add_argument("--epochs-stage2", type=int, default=45, help="Stage 2 epochs (full model)")

    parser.add_argument("--lr-head-stage1", type=float, default=1e-3, help="Stage 1 classifier LR")
    parser.add_argument("--lr-backbone-stage2", type=float, default=5e-6, help="Stage 2 backbone LR")
    parser.add_argument("--lr-head-stage2", type=float, default=5e-5, help="Stage 2 classifier LR")

    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--label-smoothing", type=float, default=0.1, help="Label smoothing")
    parser.add_argument("--dropout-rate", type=float, default=0.4, help="Dropout rate before classifier (0.2-0.7)")
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=5,
        help="Stage 2 early stopping patience in epochs. Set to 0 to disable.",
    )
    parser.add_argument(
        "--early-stop-min-delta",
        type=float,
        default=0.0,
        help="Minimum val acc improvement (in percentage points) to reset patience.",
    )

    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping max norm")

    parser.add_argument("--seed", type=int, default=66, help="Random seed")
    parser.add_argument("--run-inference", action="store_true", help="Run inference after training")
    parser.add_argument("--inference-only", action="store_true", help="Skip training and run inference only")
    parser.add_argument("--test-dir", type=Path, default=Path("./data/test"), help="Test image directory")
    parser.add_argument(
        "--prediction-file",
        type=Path,
        default=Path("./prediction.csv"),
        help="CSV output path for inference result",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="Checkpoint path for inference. If omitted, uses best/last from output-dir.",
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_image_folder(root: Path, transform: transforms.Compose) -> datasets.ImageFolder:
    # torchvision versions differ on allow_empty support.
    try:
        return datasets.ImageFolder(root=str(root), transform=transform, allow_empty=True)
    except TypeError:
        return datasets.ImageFolder(root=str(root), transform=transform)


class TestImageDataset(Dataset):
    def __init__(self, root: Path, transform: transforms.Compose):
        if not root.exists():
            raise FileNotFoundError(f"Test directory not found: {root}")
        self.transform = transform
        self.image_paths = sorted(
            [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        )
        if not self.image_paths:
            raise RuntimeError(f"No test images found in {root}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        image_path = self.image_paths[idx]
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        image = self.transform(image)
        return image, image_path.stem


def build_train_transform() -> transforms.Compose:
    """Online transform for already-augmented images: only light/no augmentation."""
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.33), ratio=(0.3, 3.0)),
        normalize,
    ])


def build_val_transform() -> transforms.Compose:
    """Deterministic validation transform."""
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return transforms.Compose(
        [
            transforms.ToTensor(),
            normalize,
        ]
    )


def build_dataloaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader, datasets.ImageFolder]:
    train_transforms = build_train_transform()
    val_transforms = build_val_transform()

    if not args.train_dir.exists():
        raise FileNotFoundError(f"Training directory not found: {args.train_dir}")
    if not args.val_dir.exists():
        raise FileNotFoundError(f"Validation directory not found: {args.val_dir}")

    train_dataset = create_image_folder(args.train_dir, train_transforms)
    val_dataset = create_image_folder(args.val_dir, val_transforms)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )
    return train_loader, val_loader, train_dataset


def resolve_timm_model_name(model_name: str) -> str:
    if model_name.startswith("timm/"):
        return f"hf_hub:{model_name}"
    return model_name


def checkpoint_filenames_for_model(model_name: str) -> tuple[str, str]:
    # Keep filenames stable and filesystem-safe for different model IDs.
    model_tag = "".join(ch if ch.isalnum() else "_" for ch in model_name).strip("_")
    if not model_tag:
        model_tag = "model"
    return f"{model_tag}_finetuned_best.pth", f"{model_tag}_finetuned_last.pth"


def get_classifier_params(model: nn.Module) -> list[nn.Parameter]:
    if hasattr(model, "get_classifier"):
        classifier_module = model.get_classifier()
        if isinstance(classifier_module, nn.Module):
            return list(classifier_module.parameters())
    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Module):
        return list(model.classifier.parameters())
    if hasattr(model, "head") and isinstance(model.head, nn.Module):
        return list(model.head.parameters())
    raise AttributeError("Cannot locate classifier/head parameters for current model.")


def freeze_backbone(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False
    for param in get_classifier_params(model):
        param.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.cuda.amp.GradScaler,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    max_grad_norm: float,
    epoch_idx: int,
    total_epochs: int,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    print(f"loader batch size: {loader.batch_size}, number of batches: {len(loader)}")
    progress = tqdm(loader, desc=f"Epoch {epoch_idx + 1}/{total_epochs}")
    for step, (images, labels) in enumerate(progress, start=1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        running_loss += loss.item()
        preds = logits.argmax(dim=1)
        running_total += labels.size(0)
        running_correct += (preds == labels).sum().item()

        progress.set_postfix(
            {
                "loss": f"{running_loss / step:.4f}",
                "acc": f"{100.0 * running_correct / running_total:.2f}%",
            }
        )

    return running_loss / len(loader), 100.0 * running_correct / running_total


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for images, labels in tqdm(loader, desc="Validation", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        total_loss += loss.item()
        preds = logits.argmax(dim=1)
        total_count += labels.size(0)
        total_correct += (preds == labels).sum().item()

    return total_loss / len(loader), 100.0 * total_correct / total_count


def resolve_checkpoint_path(checkpoint_path: Path | None, output_dir: Path, model_name: str | None = None) -> Path:
    if checkpoint_path is not None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        return checkpoint_path

    candidates: list[Path] = []
    if model_name is not None:
        best_name, last_name = checkpoint_filenames_for_model(model_name)
        candidates.extend([output_dir / best_name, output_dir / last_name])

    # Backward compatibility for older experiments.
    candidates.extend([
        output_dir / "resnest200e_finetuned_best.pth",
        output_dir / "resnest200e_finetuned_last.pth",
        output_dir / "resnet50_finetuned_best.pth",
        output_dir / "resnet50_finetuned_last.pth",
    ])
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError("No checkpoint found. Please train first or provide --checkpoint-path.")


@torch.no_grad()
def run_inference(
    model: nn.Module,
    test_dir: Path,
    prediction_file: Path,
    class_to_idx: dict[str, int],
    batch_size: int,
    num_workers: int,
    device: torch.device,
    use_amp: bool,
) -> None:
    transform = build_val_transform()
    test_dataset = TestImageDataset(test_dir, transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    rows: list[tuple[str, str]] = []

    model.eval()
    for images, image_names in tqdm(test_loader, desc="Inference", leave=False):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        pred_indices = logits.argmax(dim=1).tolist()
        for image_name, pred_idx in zip(image_names, pred_indices):
            rows.append((image_name, idx_to_class[pred_idx]))

    prediction_file.parent.mkdir(parents=True, exist_ok=True)
    with prediction_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "pred_label"])
        writer.writerows(rows)

    print(f"Inference finished. Saved {len(rows)} rows to {prediction_file}")


def add_dropout_to_model(model: nn.Module, dropout_rate: float = 0.5) -> None:
    """Insert dropout before classifier/head in a predictable way."""
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}")
    if dropout_rate == 0.0:
        return

    def _inject_before(module: nn.Module) -> nn.Module:
        if isinstance(module, nn.Linear):
            return nn.Sequential(nn.Dropout(p=dropout_rate), module)
        if isinstance(module, nn.Sequential):
            layers = list(module)
            if layers and isinstance(layers[0], nn.Dropout):
                layers[0].p = dropout_rate
                return nn.Sequential(*layers)
            return nn.Sequential(nn.Dropout(p=dropout_rate), *layers)
        return module

    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Module):
        model.classifier = _inject_before(model.classifier)
        return

    if hasattr(model, "head") and isinstance(model.head, nn.Module):
        model.head = _inject_before(model.head)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, train_dataset = build_dataloaders(args)

    print(f"Train loader batches: {len(train_loader)}")
    print(f"Validation loader batches: {len(val_loader)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    
    # Enable cuDNN optimizations for faster training on DGX
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
    
    print(f"Using device: {device}")

    timm_model_name = resolve_timm_model_name(args.model_name)
    model = timm.create_model(timm_model_name, pretrained=True, num_classes=args.num_classes)

    # Add dropout before classifier head
    add_dropout_to_model(model, dropout_rate=args.dropout_rate)
    print(f"Added dropout (rate={args.dropout_rate}) before classifier head")
    
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params / 1e6:.2f}M (trainable: {trainable_params / 1e6:.2f}M)")

    class_to_idx_path = args.output_dir / "class_to_idx.pt"
    if args.inference_only:
        checkpoint_path = resolve_checkpoint_path(args.checkpoint_path, args.output_dir, args.model_name)
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)

        if not class_to_idx_path.exists():
            raise FileNotFoundError(f"Class mapping file not found: {class_to_idx_path}")
        class_to_idx = torch.load(class_to_idx_path)
        run_inference(
            model=model,
            test_dir=args.test_dir,
            prediction_file=args.prediction_file,
            class_to_idx=class_to_idx,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            use_amp=use_amp,
        )
        return

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_val_acc = 0.0
    best_ckpt_name, last_ckpt_name = checkpoint_filenames_for_model(args.model_name)
    best_ckpt_path = args.output_dir / best_ckpt_name

    # Save class mapping for later inference scripts.
    torch.save(train_dataset.class_to_idx, class_to_idx_path)

    # Stage 1: train classifier head only.
    freeze_backbone(model)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr_head_stage1,
        weight_decay=args.weight_decay,
    )

    stage1_steps = args.epochs_stage1 * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * stage1_steps)),
        num_training_steps=stage1_steps,
    )

    print("\n=== Stage 1: Train classifier head only ===")
    for epoch in range(args.epochs_stage1):
        train_loss, train_acc = run_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            max_grad_norm=args.max_grad_norm,
            epoch_idx=epoch,
            total_epochs=args.epochs_stage1,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, use_amp)

        print(
            f"[Stage1][Epoch {epoch + 1}/{args.epochs_stage1}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
        )

    # Stage 2: unfreeze all and fine-tune.
    unfreeze_all(model)
    classifier_params = get_classifier_params(model)
    classifier_param_ids = {id(p) for p in classifier_params}
    backbone_params = [p for p in model.parameters() if id(p) not in classifier_param_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone_stage2},
            {"params": classifier_params, "lr": args.lr_head_stage2},
        ],
        weight_decay=args.weight_decay,
    )

    stage2_steps = args.epochs_stage2 * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * stage2_steps)),
        num_training_steps=stage2_steps,
    )

    print("\n=== Stage 2: Fine-tune full model ===")
    stage2_best_acc = float("-inf")
    stage2_best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    patience = max(0, args.early_stop_patience)

    for epoch in range(args.epochs_stage2):
        train_loss, train_acc = run_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            max_grad_norm=args.max_grad_norm,
            epoch_idx=epoch,
            total_epochs=args.epochs_stage2,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, use_amp)

        print(
            f"[Stage2][Epoch {epoch + 1}/{args.epochs_stage2}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
        )

        if val_acc > stage2_best_acc + args.early_stop_min_delta:
            stage2_best_acc = val_acc
            stage2_best_state = clone_state_dict_to_cpu(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if patience > 0 and epochs_without_improvement >= patience:
            print(
                f"Early stopping triggered at stage2 epoch {epoch + 1}. "
                f"Best Val Acc: {stage2_best_acc:.2f}%"
            )
            break

    if stage2_best_state is not None:
        best_val_acc = stage2_best_acc
        torch.save(stage2_best_state, best_ckpt_path)
        print(
            f"Saved stage2 best checkpoint: {best_ckpt_path} "
            f"({best_val_acc:.2f}%)"
        )

    final_ckpt_path = args.output_dir / last_ckpt_name
    torch.save(model.state_dict(), final_ckpt_path)
    print("\nTraining finished.")
    print(f"Best Val Acc: {best_val_acc:.2f}%")
    print(f"Saved best checkpoint: {best_ckpt_path}")
    print(f"Saved final checkpoint: {final_ckpt_path}")

    if args.run_inference:
        checkpoint_path = resolve_checkpoint_path(args.checkpoint_path, args.output_dir, args.model_name)
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        run_inference(
            model=model,
            test_dir=args.test_dir,
            prediction_file=args.prediction_file,
            class_to_idx=train_dataset.class_to_idx,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            use_amp=use_amp,
        )


if __name__ == "__main__":
    main()
