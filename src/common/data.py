# Dataset and dataloader wrappers for imagenet-100 dataset
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms as tf

from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"    


class ImageNet100(Dataset):
    def __init__(self, path: str, split: str, seed=42, transform=None):
        """Index images and select split ('train', 'val', or 'test')."""
        self.data = sorted(
            file for file in Path(path).rglob("*")
            if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        self.data = self.data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        with Image.open(self.data[index]) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
            return image

def get_dataloaders(
        dataset: ImageNet100,
        split: tuple,
        batch_size: int,
        seed=42,
        resolution=224,
        num_workers=4,
        shuffle=True
        ):
    """Get dataloader for imagenet-100 dataset"""

    train, val, test = random_split(
        dataset,
        [int(len(dataset) * split[0]), int(len(dataset) * split[1]),  len(dataset) *split[2]],
        generator=torch.Generator().manual_seed(seed)
        )
    train_dataloader = DataLoader(
        train,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
    )
    test_dataloader = DataLoader(
        test,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle
    )
    val_dataloader = DataLoader(
        val,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle
    )
    return train_dataloader, val_dataloader, test_dataloader
