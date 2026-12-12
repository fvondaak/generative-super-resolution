"Training script for UNet++"

# Training script for the UNet++ model

from pathlib import Path
import sys
import os
import argparse

import torch
import torch.nn as nn

sys.path.append(str(ROOT_DIR / "src" / "common"))

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
DEFAULT_BATCH_SIZE = 32

LOSS_FUCTION = nn.MSELoss()  # Mean Squared Error Loss for image reconstruction

from data import get_dataloader, ImageNet100, create_split
from transforms import adjust_resolution

from unet import UNetPlusPlus

def parse_args():
    parser = argparse.ArgumentParser(description="Train UNet++ model for image super-resolution.")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size for training.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs to train.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for the optimizer.")
    parser.add_argument("--max_samples", type=int, default=1000, help="Number of images to use from the dataset.")
    return parser.parse_args()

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

    def train_model(model, train_loader, val_loader, optimizer, num_epochs, device, loss_function):
        for epoch in range(num_epochs):
            avg_train_loss, avg_val_loss = train_one_epoch(
                loss_function, model, optimizer, train_loader, val_loader, device
            )
            print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

if __name__ == "__main__":

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hr_transform = adjust_resolution(128)
    lr_transform = adjust_resolution(32)

    dataset = ImageNet100(DATA_DIR, hr_transform, lr_transform, max_samples=args.max_samples)
    train, val, test = create_split(dataset, (0.8, 0.1, 0.1))

    train_loader = get_dataloader(train, batch_size=32, shuffle=True)
    val_loader = get_dataloader(val, batch_size=32, shuffle=False)
    test_loader = get_dataloader(test, batch_size=32, shuffle=False)

    model = UNetPlusPlus().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)