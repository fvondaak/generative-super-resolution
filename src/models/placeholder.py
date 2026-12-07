# NOT the real model: a few convolutions so the training pipeline can be tested
# end to end before the U-Net exists. Replace it in build_method() in training.py.
import torch
import torch.nn as nn


class PlaceholderNet(nn.Module):
    """Same signature as the future U-Net: net(x) or net(x, t) -> (B, out_channels, H, W)."""

    def __init__(self, in_channels: int, out_channels: int = 3, width: int = 64,
                 time_conditioned: bool = False, max_t: int = 1000):
        super().__init__()
        self.max_t = max_t
        self.inp = nn.Conv2d(in_channels, width, 3, padding=1)
        self.time = (nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
                     if time_conditioned else None)
        self.body = nn.Sequential(
            nn.SiLU(), nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(), nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
        )
        self.out = nn.Conv2d(width, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        h = self.inp(x)
        if self.time is not None:
            h = h + self.time(t.float().view(-1, 1) / self.max_t)[:, :, None, None]
        return self.out(self.body(h))
