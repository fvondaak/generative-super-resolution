# Dataset and dataloader wrappers for imagenet-100 dataset
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms as tf

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = ROOT_DIR / "cache"              # precomputed tensors, e.g. EDSR conditioning images
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"   # model weights


class ImageNet100(Dataset):
    def __init__(self, path: str, high_res_transform, low_res_transform, condition_file=None):
        """Dataset wrapper for ImageNet100 dataset. Transform must include conversion to
        torch tensor and if necessary normalization. low_res_transform is applied to the
        high_res_transform output to generate low resolution images.

        condition_file: optional .npy written by precompute_condition.py. If given, each
        item also returns its precomputed conditioning image I^C (3, H, W) in [0, 1].
        It must have been built from the same path and transforms.
        """
        self.data = sorted(
            file for file in Path(path).rglob("*")
            if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

        if high_res_transform is None or low_res_transform is None:
            raise ValueError("Both high_res_transform and low_res_transform must be provided.")

        self.high_res_transform = high_res_transform
        self.low_res_transform = low_res_transform

        self.condition_file = condition_file
        self._condition = None
        if condition_file is not None:
            self._check_condition_file(Path(path), Path(condition_file))

    def _check_condition_file(self, root: Path, condition_file: Path):
        # row i of the cache belongs to image i, so both image lists must be identical
        meta = json.loads(condition_file.with_suffix(".json").read_text())
        if meta["files"] != [str(file.relative_to(root)) for file in self.data]:
            raise ValueError(
                f"{condition_file} was built for a different list of images "
                f"({len(meta['files'])} vs {len(self.data)}). Run precompute_condition.py again."
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        with Image.open(self.data[index]) as image:
            image = image.convert("RGB")
            high_res_image = self.high_res_transform(image)
            low_res_image = self.low_res_transform(high_res_image)
        if self.condition_file is None:
            return high_res_image, low_res_image

        if self._condition is None:
            # opened lazily: each DataLoader worker maps the file itself instead of
            # receiving a pickled copy of the whole array
            self._condition = np.load(self.condition_file, mmap_mode="r")
        condition = torch.from_numpy(self._condition[index].astype(np.float32) / 255)
        return high_res_image, low_res_image, condition

def create_split(
        dataset: ImageNet100,
        split: tuple,
        seed=42
        ):
    """
    Create train, val, test split for imagenet-100 dataset,
    'split' is a tuple of three floats that sum to 1.0, e.g. (0.7, 0.2, 0.1)
    """
    if sum(split) > 1.0:
        raise ValueError("Sum of split values must be less than 1.0")
    train, val, test = random_split(
        dataset,
        [
            int(len(dataset) * split[0]),
            int(len(dataset) * split[1]),
            len(dataset) - int(len(dataset) * split[0]) - int(len(dataset) * split[1])
            ],
        generator=torch.Generator().manual_seed(seed)
        )
    return train, val, test

def get_dataloader(
        dataset: ImageNet100,
        batch_size: int,
        shuffle: bool = True,
        num_workers: int = 4
        ):
    """
    Get dataloader for imagenet-100 dataset
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers
    )
