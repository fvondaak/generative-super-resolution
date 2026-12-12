# Dataset and dataloader wrappers for imagenet-100 dataset
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms as tf

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"    


class ImageNet100(Dataset):
    def __init__(
        self, path: str, high_res_transform, low_res_transform, *, max_samples: int | None = None
    ):
        """Dataset wrapper for ImageNet100 dataset. Transform must include conversion to
        torch tensor and if necessary normalization. low_res_transform is applied to the 
        high_res_transform output to generate low resolution images.
        Set max_samples to keep only the first max_samples paths in sorted order.
        """
        self.data = sorted(
            file for file in Path(path).rglob("*")
            if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if max_samples is not None:
            if max_samples < 1:
                raise ValueError("max_samples must be at least 1")
            self.data = self.data[:max_samples]

        if high_res_transform is None or low_res_transform is None:
            raise ValueError("Both high_res_transform and low_res_transform must be provided.")

        self.high_res_transform = high_res_transform
        self.low_res_transform = low_res_transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        with Image.open(self.data[index]) as image:
            image = image.convert("RGB")
            high_res_image = self.high_res_transform(image)
            low_res_image = self.low_res_transform(high_res_image)
        return high_res_image, low_res_image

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
