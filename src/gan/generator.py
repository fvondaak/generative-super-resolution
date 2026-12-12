"Model class definitions for generator network"

import torch
import torch.nn as nn

# One Conv Block with residual connection
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        return out + x  # Residual connection

# Upsampling block using PixelShuffle
class UpsamplingBlock(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super(UpsamplingBlock, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * (scale_factor ** 2), kernel_size=3, stride=1, padding=1)  # 2x upsampling with PixelShuffle
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        self.prelu = nn.PReLU()

    def forward(self, x):
        out = self.conv(x)
        out = self.pixel_shuffle(out)
        out = self.prelu(out)
        return out

# Generator for GAN
class GANGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, num_residual_blocks=5, scale_factor=4):
        super(GANGenerator, self).__init__()
        self.initial_conv = nn.Conv2d(in_channels, 64, kernel_size=9, stride=1, padding=4)
        self.prelu = nn.PReLU()

        # Residual blocks
        self.residual_blocks = nn.Sequential(
            *[ConvBlock(64, 64) for _ in range(num_residual_blocks)]
        )

        # Upsampling blocks
        self.upsampling_blocks = nn.Sequential(
            *[UpsamplingBlock(64, 64) for _ in range(scale_factor // 2)]
        )

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=9, stride=1, padding=4)

    def forward(self, x):
        out1 = self.initial_conv(x)
        out1 = self.prelu(out1)
        out2 = self.residual_blocks(out1)
        out3 = self.upsampling_blocks(out2)
        out4 = self.final_conv(out3)
        return torch.tanh(out4)  # Output in range [-1, 1]