"""Load fixed patient-level splits and preprocess registered RGB pairs."""

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as image_ops

from model import CLASSES


SPLITS = ("train", "val", "test")
PAPER_COUNTS = {"train": (70, 94, 46), "val": (15, 20, 10), "test": (15, 20, 10)}
COLUMNS = ("pair_id", "patient_id", "split", "label", "white_path", "fluorescence_path")
TARGET_SIZE = [256, 256]


@dataclass(frozen=True)
class Pair:
    pair_id: str
    patient_id: str
    label: int
    white_path: Path
    fluorescence_path: Path


def read_splits(manifest, data_root=None, check_paper_counts=False):
    manifest = Path(manifest)
    root = Path(data_root) if data_root is not None else manifest.resolve().parent
    splits = {name: [] for name in SPLITS}
    patient_splits = {}
    pair_ids = set()
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(COLUMNS).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")
        for row in reader:
            values = [(row[key] or "").strip() for key in COLUMNS]
            if not all(values):
                raise ValueError(f"Empty required field on CSV line {reader.line_num}.")
            pair_id, patient_id, split, label, white, fluorescence = values
            if split not in SPLITS or label not in CLASSES:
                raise ValueError(f"Unknown split or label on CSV line {reader.line_num}.")
            if pair_id in pair_ids:
                raise ValueError(f"Duplicate pair_id on CSV line {reader.line_num}.")
            if patient_splits.setdefault(patient_id, split) != split:
                raise ValueError(f"Patient occurs in multiple splits on CSV line {reader.line_num}.")
            pair_ids.add(pair_id)
            splits[split].append(
                Pair(pair_id, patient_id, CLASSES.index(label), root / white, root / fluorescence)
            )
    for name, pairs in splits.items():
        counts = tuple(sum(pair.label == i for pair in pairs) for i in range(len(CLASSES)))
        if min(counts) == 0:
            raise ValueError(f"Each class must occur in the {name} split.")
        if check_paper_counts and counts != PAPER_COUNTS[name]:
            raise ValueError(f"Expected {PAPER_COUNTS[name]} in {name}, received {counts}.")
    if check_paper_counts and len(patient_splits) != 180:
        raise ValueError(f"Expected 180 unique patients, received {len(patient_splits)}.")
    return splits


class PairedTransform:
    def __init__(self, training):
        self.training = training
        self.jitter = transforms.ColorJitter(0.10, 0.10, 0.05, 0.02)
        self.normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
        )

    def __call__(self, white, fluorescence):
        bilinear = InterpolationMode.BILINEAR
        images = [image_ops.resize(img, TARGET_SIZE, bilinear) for img in (white, fluorescence)]
        if self.training:
            crop = transforms.RandomResizedCrop.get_params(images[0], (0.92, 1.0), (0.95, 1.05))
            images = [image_ops.resized_crop(img, *crop, TARGET_SIZE, bilinear) for img in images]
            if random.random() < 0.5:
                images = [image_ops.hflip(img) for img in images]
            angle = random.uniform(-8, 8)
            images = [image_ops.rotate(img, angle, bilinear, fill=0) for img in images]
            images = [self.jitter(img) for img in images]
        return tuple(self.normalize(image_ops.to_tensor(img)) for img in images)


def load_rgb_crop(path):
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise ValueError(f"Expected a prepared 512 x 512 region crop: {path}")
        return image.convert("RGB")


class PairedImages(Dataset):
    def __init__(self, pairs, training=False):
        self.pairs = pairs
        self.transform = PairedTransform(training)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        pair = self.pairs[index]
        white, fluorescence = self.transform(
            load_rgb_crop(pair.white_path), load_rgb_crop(pair.fluorescence_path)
        )
        return white, fluorescence, torch.tensor(pair.label), pair.pair_id
