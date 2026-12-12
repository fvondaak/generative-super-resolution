"Model class definitions for discriminator network"

import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = self.leaky_relu(out)
        return out

class GANDiscriminator(nn.Module):
    def __init__(self, in_channels=3, num_filters=64):
        super(GANDiscriminator, self).__init__()
        self.initial_conv = nn.Conv2d(in_channels, num_filters, kernel_size=3, stride=1, padding=1)
        self.leaky_relu = nn.LeakyReLU(0.2)

        # Convolutional blocks, not sure how many to use here
        self.conv_blocks = nn.Sequential(
            ConvBlock(num_filters, num_filters * 2, stride=2),  # Downsample
            ConvBlock(num_filters * 2, num_filters * 4, stride=2),  # Downsample
            ConvBlock(num_filters * 4, num_filters * 8, stride=2),  # Downsample
            ConvBlock(num_filters * 8, num_filters * 16, stride=2)  # Downsample
        )

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(num_filters * 16 * (4 * 4), 1024)  # Assuming input image size is 128x128
        self.fc2 = nn.Linear(1024, 1)  # final classifier

    def forward(self, x):
        out = self.initial_conv(x)
        out = self.leaky_relu(out)
        out = self.conv_blocks(out)
        out = self.flatten(out)
        out = self.fc1(out)
        out = self.leaky_relu(out)
        out = self.fc2(out)  # In the paper a sigmoid in the end but not sure if this is inside the loss function or not
        return out