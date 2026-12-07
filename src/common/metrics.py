# Evaluation metrics, shared by every method so that results are comparable.
import torch


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """PSNR in dB per image, for images in [-1, 1]. Returns shape (B,)."""
    pred, target = (pred.clamp(-1, 1) + 1) / 2, (target.clamp(-1, 1) + 1) / 2
    mse = ((pred - target) ** 2).flatten(1).mean(dim=1)
    return 10 * torch.log10(1 / mse.clamp_min(1e-10))


# TODO: SSIM, LPIPS and FID (README, section 3)
