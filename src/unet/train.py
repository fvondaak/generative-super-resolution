"Training script for UNet++"

# Training script for the UNet++ model

from pathlib import Path
import sys
import argparse

import torch
import torch.nn as nn

from torchvision import transforms as tf

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
DEFAULT_BATCH_SIZE = 32
DEFAULT_CHECKPOINT = ROOT_DIR / "trained_models" / "unet.pth"

LOSS_FUNCTION = nn.MSELoss()  # Mean Squared Error Loss for image reconstruction for now

sys.path.insert(0, str(ROOT_DIR))

from src.common.data import get_dataloader, ImageNet100, create_split
from src.common.transforms import adjust_resolution

from src.unet.model import UNetPlusPlus

def parse_args():
    parser = argparse.ArgumentParser(description="Train UNet++ model for image super-resolution.")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size for training.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs to train.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for the optimizer.")
    parser.add_argument("--lr_decay", type=float, default=0.95, help="Learning rate multiplier per epoch.")
    parser.add_argument("--max_samples", type=int, default=1000, help="Number of images to use from the dataset.")
    args = parser.parse_args()
    return args

def train_one_epoch(loss_function, model, optimizer, train_loader, val_loader, device):
    model.train()
    total_loss = 0.0
    for high_res_images, low_res_images in train_loader:
        high_res_images = high_res_images.to(device)
        low_res_images = low_res_images.to(device)

        optimizer.zero_grad()
        outputs = model(low_res_images)
        loss = loss_function(outputs, high_res_images)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for high_res_images, low_res_images in val_loader:
            high_res_images = high_res_images.to(device)
            low_res_images = low_res_images.to(device)

            outputs = model(low_res_images)
            loss = loss_function(outputs, high_res_images)
            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)

    return avg_train_loss, avg_val_loss

def evaluate(loss_function, model, dataloader, device):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for high_res_images, low_res_images in dataloader:
            high_res_images = high_res_images.to(device)
            low_res_images = low_res_images.to(device)

            outputs = model(low_res_images)
            loss = loss_function(outputs, high_res_images)
            total_loss += loss.item()
    avg_loss = total_loss / len(dataloader)
    return avg_loss

def save_model(model: nn.Module, path: Path = DEFAULT_CHECKPOINT):
    """Save the model's state dictionary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    print("saving model...")
    torch.save(model.state_dict(), path)


def train_model(model, train_loader, val_loader, optimizer, scheduler, num_epochs, device, loss_function):
    best_val_loss = float("inf")
    for epoch in range(num_epochs):
        avg_train_loss, avg_val_loss = train_one_epoch(
            loss_function, model, optimizer, train_loader, val_loader, device
        )
        if avg_val_loss < best_val_loss:
            save_model(model)
            best_val_loss = avg_val_loss
        lr = scheduler.get_last_lr()[0]
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, LR: {lr:.6g}")
        scheduler.step()

if __name__ == "__main__":

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    hr_transform = adjust_resolution(128)
    # Problem in the adjust resolution method, expects a PIL image but Datset wrapper calls the low_res_transform
    # on a tensor. So we need to create a new transform for low res images.
    lr_transform = tf.Compose([
        tf.Resize((32, 32), antialias=True),
        tf.Resize((128, 128), antialias=True),  # Uses bilinear interpolation by default
    ])

    dataset = ImageNet100(DATA_DIR, hr_transform, lr_transform, max_samples=args.max_samples)
    train, val, test = create_split(dataset, (0.8, 0.1, 0.1))

    train_loader = get_dataloader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = get_dataloader(val, batch_size=args.batch_size, shuffle=False)
    test_loader = get_dataloader(test, batch_size=args.batch_size, shuffle=False)

    model = UNetPlusPlus().to(device)
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
            mean = 1.0 if isinstance(module, nn.BatchNorm2d) else 0.0
            nn.init.normal_(module.weight, mean=mean, std=0.02)
            nn.init.normal_(module.bias, mean=0.0, std=0.02)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.lr_decay)
    train_model(model, train_loader, val_loader, optimizer, scheduler, args.epochs, device, LOSS_FUNCTION)
