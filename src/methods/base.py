# Interface between the Trainer (training.py) and a method (methods/diffusion.py):
# the Trainer only calls train_step and generate, and handles data, validation,
# logging and checkpoints itself.
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class Batch:
    # all on the training device and in [-1, 1]
    hr: torch.Tensor | None  # (B, 3, 128, 128) target high resolution image, x_0 (None at inference)
    lr: torch.Tensor    # (B, 3, 32, 32)   low resolution observation
    cond: torch.Tensor  # (B, 3, 128, 128) conditioning image I^C: EDSR (cache) or bicubic of lr


class Method(nn.Module, ABC):
    """A way to train a super-resolution model and to generate images with it.

    Subclasses keep their networks as attributes (so .to(), .train(), .eval() and
    state_dict() cover them) and their optimizers in self.optimizers, which the
    Trainer saves in checkpoints.
    """

    def __init__(self):
        super().__init__()
        self.optimizers: dict[str, torch.optim.Optimizer] = {}

    @abstractmethod
    def train_step(self, batch: Batch) -> dict[str, float]:
        """One optimization step: forward, loss, zero_grad, backward, step.
        Returns the losses to log, e.g. {"loss": 0.12}."""

    @abstractmethod
    def generate(self, batch: Batch) -> torch.Tensor:
        """Super-resolved images (B, 3, 128, 128) in [-1, 1].
        Uses batch.lr and batch.cond only, never batch.hr."""
