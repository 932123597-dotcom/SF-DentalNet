"""Calculate reference-class occlusion sensitivity for one paired test sample."""

import argparse
from pathlib import Path

import numpy as np
import torch

from data import PairedImages, read_splits
from evaluate import get_device, load_checkpoint


def starts(length, patch, stride):
    positions = list(range(0, length - patch + 1, stride))
    if positions[-1] != length - patch:
        positions.append(length - patch)
    return positions


@torch.inference_mode()
def sensitivity(model, white, fluo, label, modality, patch, stride, batch_size, reference_prob):
    height, width = white.shape[-2:]
    coordinates = [
        (y, x) for y in starts(height, patch, stride)
        for x in starts(width, patch, stride)
    ]
    drops = np.zeros((height, width), dtype=np.float32)
    coverage = np.zeros_like(drops)
    for start in range(0, len(coordinates), batch_size):
        locations = coordinates[start : start + batch_size]
        w_batch = white.expand(len(locations), -1, -1, -1)
        f_batch = fluo.expand(len(locations), -1, -1, -1)
        if modality == "white":
            w_batch = w_batch.clone()
            perturbed = w_batch
        else:
            f_batch = f_batch.clone()
            perturbed = f_batch
        for i, (y, x) in enumerate(locations):
            perturbed[i, :, y : y + patch, x : x + patch] = 0
        # SF-DentalNet recomputes Fourier features internally from f_batch.
        probabilities = model(w_batch, f_batch).softmax(dim=1)[:, label]
        decreases = (reference_prob - probabilities).clamp_min(0).cpu().numpy()
        for (y, x), decrease in zip(locations, decreases):
            drops[y : y + patch, x : x + patch] += decrease
            coverage[y : y + patch, x : x + patch] += 1
    result = drops / coverage
    maximum = result.max()
    if maximum > 0:
        result /= maximum
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pair-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patch", type=int, default=32)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not 1 <= args.stride <= args.patch <= 256 or args.batch_size < 1:
        parser.error("Use 1 <= stride <= patch <= 256 and a positive batch size.")
    pairs = read_splits(args.manifest, args.data_root)["test"]
    selected = [pair for pair in pairs if pair.pair_id == args.pair_id]
    if not selected:
        parser.error("The pair ID does not occur in the test split.")
    white, fluo, label, _ = PairedImages(selected)[0]
    target = label.item()
    device = get_device(args.device)
    white = white.unsqueeze(0).to(device)
    fluo = fluo.unsqueeze(0).to(device)
    model = load_checkpoint(args.checkpoint, device)
    if model.variant != "sf_dentalnet":
        parser.error("Occlusion for the manuscript uses an SF-DentalNet checkpoint.")
    reference = model(white, fluo).softmax(1)[0]
    if reference.argmax().item() != target:
        parser.error("Select a correctly classified test pair for manuscript-style occlusion.")
    heatmaps = {
        modality: sensitivity(
            model, white, fluo, target, modality, args.patch, args.stride, args.batch_size,
            reference[target],
        )
        for modality in ("white", "fluorescence")
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as handle:
        np.savez_compressed(
            handle, **heatmaps, target=target, reference_probability=reference[target].item()
        )


if __name__ == "__main__":
    main()
