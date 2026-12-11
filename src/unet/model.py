"""UNet++ for 4× RGB image super-resolution."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.bn2(x)
        return x


class UNetPlusPlus(nn.Module):
    """Refine externally upscaled 128×128 RGB inputs into 128×128 RGB predictions."""

    def __init__(self):
        super().__init__()
        channels = (32, 64, 128, 256, 512)
        #  Encoder consisting of 5 Conv2D blocks see above
        self.encoder = nn.ModuleList(
            ConvBlock(in_channels, out_channels)
            for in_channels, out_channels in zip((3, *channels[:-1]), channels)
        )
        #  MaxPooling for downsampling between encoder blocks
        self.pool = nn.MaxPool2d(2)

        #  Decoder consisting of 4 decoder Conv blocks
        self.decoder = nn.ModuleList()
        for column in range(1, len(channels)):
            blocks = nn.ModuleList()
            for level in range(len(channels) - column):
                skip_channels = column * channels[level]
                blocks.append(ConvBlock(skip_channels + channels[level + 1], channels[level]))
            self.decoder.append(blocks)

        #  Final convolutional layer to produce the output RGB image
        self.reconstruction = nn.Conv2d(channels[0], 3, kernel_size=3, padding=1)

    def forward(self, low_res: torch.Tensor) -> torch.Tensor:
        features = []  # List because output is concatenated with skip connections at each level
        x = low_res
        for level, block in enumerate(self.encoder):
            x = block(self.pool(x) if level else x)  # Downsample except for first level
            features.append([x])

        for blocks in self.decoder:
            for level, block in enumerate(blocks):
                # Fuse all earlier nodes at this level with the previous column below.
                skips = features[level]
                upsampled = F.interpolate(
                    features[level + 1][-1], size=skips[0].shape[-2:],
                    mode="bilinear", align_corners=False,
                )
                skips.append(block(torch.cat([*skips, upsampled], dim=1)))

        return self.reconstruction(features[0][-1])
