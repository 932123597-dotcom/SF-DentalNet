"""Evaluate a saved EMA model with fused-classifier predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from data import PairedImages, read_splits
from model import CLASSES, SFDentalNet


def get_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = SFDentalNet(variant=checkpoint["variant"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    pair_ids, targets, probabilities = [], [], []
    for white, fluorescence, labels, batch_ids in loader:
        logits = model(white.to(device), fluorescence.to(device))
        probabilities.append(logits.float().softmax(dim=1).cpu().numpy())
        targets.extend(labels.tolist())
        pair_ids.extend(batch_ids)
    return pair_ids, np.asarray(targets), np.concatenate(probabilities, axis=0)


def score(targets, probabilities):
    labels = list(range(len(CLASSES)))
    predictions = probabilities.argmax(axis=1)
    per_class_f1 = f1_score(targets, predictions, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(per_class_f1.mean()),
        "macro_auc": float(roc_auc_score(
            targets, probabilities, labels=labels, multi_class="ovr", average="macro"
        )),
        "per_class_f1": dict(zip(CLASSES, per_class_f1.tolist())),
        "confusion_counts": confusion_matrix(targets, predictions, labels=labels).tolist(),
    }


def save_predictions(path, pair_ids, targets, probabilities):
    columns = ["pair_id", "reference_label", "prediction", *(f"p_{label}" for label in CLASSES)]
    predictions = probabilities.argmax(axis=1)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for pair_id, target, prediction, probs in zip(pair_ids, targets, predictions, probabilities):
            writer.writerow([pair_id, CLASSES[target], CLASSES[prediction], *probs.tolist()])


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    splits = read_splits(args.manifest, args.data_root)
    device = get_device(args.device)
    model = load_checkpoint(args.checkpoint, device)
    loader = DataLoader(PairedImages(splits[args.split]), batch_size=4)
    pair_ids, targets, probabilities = predict(model, loader, device)
    args.out.mkdir(parents=True, exist_ok=True)
    save_predictions(args.out / "predictions.csv", pair_ids, targets, probabilities)
    metrics = score(targets, probabilities)
    save_json(args.out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
