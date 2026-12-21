"""Train SF-DentalNet on the fixed split supplied in a paired-image manifest."""

import argparse
from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from data import PairedImages, read_splits
from evaluate import get_device, load_checkpoint, predict, save_json, save_predictions, score
from model import CLASSES, SFDentalNet, VARIANTS


DEFAULT_SEEDS = (42, 2024, 3407)
LR = 5e-5
WEIGHT_DECAY = 1e-4
MIN_LR = 5e-7
COSINE_EPOCHS = 80
PATIENCE = 20
EMA_DECAY = 0.999
AUX_WEIGHT = 0.20


class ModelEMA:
    def __init__(self, model):
        self.model = deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        state = model.state_dict()
        for key, shadow in self.model.state_dict().items():
            current = state[key]
            if shadow.is_floating_point():
                shadow.mul_(EMA_DECAY).add_(current, alpha=1.0 - EMA_DECAY)
            else:
                shadow.copy_(current)


def make_loaders(splits, args, seed, device):
    train_labels = torch.tensor([pair.label for pair in splits["train"]])
    inverse_sqrt_counts = train_labels.bincount(minlength=len(CLASSES)).float().rsqrt()
    sampler = WeightedRandomSampler(
        inverse_sqrt_counts[train_labels],
        num_samples=len(train_labels),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    settings = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda")
    loaders = {
        split: DataLoader(
            PairedImages(pairs, training=split == "train"),
            sampler=sampler if split == "train" else None,
            **settings,
        )
        for split, pairs in splits.items()
    }
    class_weights = inverse_sqrt_counts / inverse_sqrt_counts.mean()
    return loaders, class_weights.to(device)


def train_epoch(model, ema, loader, criterion, optimizer, scaler, device):
    model.train()
    loss_sum = 0.0
    for white, fluo, labels, _ in loader:
        white, fluo, labels = white.to(device), fluo.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            fused, branches = model(white, fluo, return_auxiliary=True)
            auxiliary = torch.stack([criterion(logits, labels) for logits in branches]).mean()
            loss = criterion(fused, labels) + AUX_WEIGHT * auxiliary
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled())
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            ema.update(model)
        loss_sum += loss.item() * labels.size(0)
    return loss_sum / len(loader.dataset)


def run_seed(args, splits, seed, device):
    output = args.out / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    loaders, weights = make_loaders(splits, args, seed, device)
    model = SFDentalNet(pretrained=not args.no_pretrained, variant=args.variant).to(device)
    ema = ModelEMA(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=COSINE_EPOCHS, eta_min=MIN_LR
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not args.no_amp)
    criterion = nn.CrossEntropyLoss(weight=weights)
    checkpoint = output / "best_ema.pt"
    best_epoch, best_f1 = 0, -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss = train_epoch(model, ema, loaders["train"], criterion, optimizer, scaler, device)
        scheduler.step()
        _, targets, probabilities = predict(ema.model, loaders["val"], device)
        val_f1 = score(targets, probabilities)["macro_f1"]
        history.append({"epoch": epoch, "lr": lr, "train_loss": loss, "val_macro_f1": val_f1})
        print(f"seed={seed} epoch={epoch:02d} loss={loss:.5f} val_macro_f1={val_f1:.5f}", flush=True)
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            torch.save({"variant": model.variant, "model": ema.model.state_dict()}, checkpoint)
        if epoch - best_epoch >= PATIENCE:
            break
    del optimizer, scheduler, model, ema
    best = load_checkpoint(checkpoint, device)
    ids, targets, probabilities = predict(best, loaders["test"], device)
    test = score(targets, probabilities)
    report = {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "test": test,
        "history": history,
    }
    save_predictions(output / "test_predictions.csv", ids, targets, probabilities)
    save_json(output / "metrics.json", report)
    return test


def summarize(results):
    def mean_and_sample_sd(values):
        return {
            "mean": float(np.mean(values)),
            "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        }

    summary = {
        metric: mean_and_sample_sd([result[metric] for result in results])
        for metric in ("accuracy", "macro_f1", "macro_auc")
    }
    summary["per_class_f1"] = {
        label: mean_and_sample_sd([result["per_class_f1"][label] for result in results])
        for label in CLASSES
    }
    counts = np.sum([result["confusion_counts"] for result in results], axis=0)
    summary["pooled_confusion_counts"] = counts.tolist()
    summary["pooled_confusion_row_percent"] = (100 * counts / counts.sum(axis=1, keepdims=True)).tolist()
    summary["class_order"] = list(CLASSES)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=COSINE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--check-paper-counts", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.epochs <= COSINE_EPOCHS or args.batch_size < 1 or args.workers < 0:
        parser.error("Use 1–80 epochs, a positive batch size, and zero or more workers.")
    if len(args.seeds) != len(set(args.seeds)) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Provide distinct unsigned 32-bit seeds.")

    splits = read_splits(args.manifest, args.data_root, args.check_paper_counts)
    if any((args.out / f"seed_{seed}").exists() for seed in args.seeds):
        parser.error("An output seed directory already exists. Choose a fresh output directory.")
    device = get_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    save_json(args.out / "run_config.json", {
        "variant": args.variant,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "pretrained": not args.no_pretrained,
        "device": str(device),
        "amp": device.type == "cuda" and not args.no_amp,
        "torch": str(torch.__version__),
        "timm": timm.__version__,
    })
    results = [run_seed(args, splits, seed, device) for seed in args.seeds]
    save_json(args.out / "summary.json", summarize(results))


if __name__ == "__main__":
    main()
