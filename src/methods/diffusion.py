# the forward process,
# the reverse process,
# the optimization of the diffusion model
# and the inference stage
#
# Inference on new images (see main() at the end of this file):
#     python src/methods/diffusion.py --run runs/<run> --input foto.png
import argparse
import json
import sys
from pathlib import Path

import torch
import math
import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__":  # run as a script: make src/ importable, as for training.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.edsr import load_pretrained_edsr
from methods.base import Batch, Method


class Diffusion(Method):
    """Conditional diffusion as in ACDMSR: the network sees concat(x_t, I^C) and t and
    predicts the clean image x_0 directly (eq. 10). Training uses q_sample (eq. 2);
    generation uses deterministic DDIM steps (eq. 12)."""

    def __init__(self, net: nn.Module, T: int = 1000, schedule: str = "cosine",
                 learning_rate: float = 2e-4, sampling_steps: int = 50):
        super().__init__()
        self.net = net                      # net(x, t): (B, 6, H, W), (B,) -> x0_hat (B, 3, H, W)
        self.T = T
        self.sampling_steps = sampling_steps
        self.register_buffer("alpha_bar", get_alpha_bar(schedule, T))   # moves with .to(device)
        self.optimizers = {"net": torch.optim.AdamW(net.parameters(), lr=learning_rate)}

    def train_step(self, batch: Batch) -> dict[str, float]:
        x0 = batch.hr
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)   # one t per image
        x_t, _ = q_sample(x0, t, self.alpha_bar)                          # eps is not the target
        loss = F.mse_loss(self.predict_x0(x_t, t, batch.cond, clamp=False), x0)   # ||x0 - f(x_t, t, x^C)||^2

        opt = self.optimizers["net"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return {"loss": loss.item()}

    def predict_x0(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor,
                   clamp: bool = True) -> torch.Tensor:
        x0_hat = self.net(torch.cat([x_t, cond], dim=1), t)
        # clamp only when sampling: during training it would zero the gradient outside [-1, 1]
        return x0_hat.clamp(-1, 1) if clamp else x0_hat

    @torch.no_grad()
    def generate(self, batch: Batch) -> torch.Tensor:
        cond = batch.cond
        x = torch.randn_like(cond)                                           # x_T
        ts = torch.linspace(self.T - 1, 0, self.sampling_steps, device=cond.device).round().long()
        for i, t in enumerate(ts):
            a_t = self.alpha_bar[t]
            a_prev = self.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.ones_like(a_t)
            x0_hat = self.predict_x0(x, t.expand(len(x)), cond)
            eps_hat = (x - a_t.sqrt() * x0_hat) / (1 - a_t).sqrt()
            x = a_prev.sqrt() * x0_hat + (1 - a_prev).sqrt() * eps_hat    # DDIM, no new noise
        return x

    @torch.no_grad()
    def super_resolve(self, lr: torch.Tensor, sr_model: nn.Module | None) -> torch.Tensor:
        if sr_model is not None:
            cond = conditional_lr(sr_model, lr)                        # x^C = phi(I^LR), in [-1, 1]
        else:
            cond = F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1) * 2 - 1
        sr = self.generate(Batch(hr=None, lr=lr * 2 - 1, cond=cond))    # no target at inference
        return (sr + 1) / 2

def q_sample(x0, t: torch.Tensor, alpha_bar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # x0: (B, 3, H, W), t: (B,) random timesteps, alpha_bar: (T,) precomputed schedule
    eps = torch.randn_like(x0)                  # noise sampled for every x_0
    a = alpha_bar[t].view(-1, 1, 1, 1)          # shared schedule 
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    return xt, eps                              # the U-Net learns to predict x0 (ACDMSR), not eps


def conditional_lr(sr_model, x_LR: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        x_SR = sr_model(x_LR * 255)
        x_SR = (x_SR / 255).clamp(0, 1)
    return x_SR * 2 - 1  # [-1, 1], same as x0


# hyperparameter
# compare cosine schedule with linear schedule
# both return alpha_bar with shape (T,); index i corresponds to step t = i + 1 of the paper
def linear_alpha_bar(T, beta_start=1e-4, beta_end=0.02) -> torch.Tensor:
    # Ho et al. (2020), DDPM
    betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
    return torch.cumprod(1 - betas, dim=0).float()


def cosine_alpha_bar(T, s=0.008) -> torch.Tensor:
    # Nichol & Dhariwal (2021), improved DDPM
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, dim=0).float()


SCHEDULES = {
    "linear": linear_alpha_bar,
    "cosine": cosine_alpha_bar,
}

def get_alpha_bar(name: str, T: int, **kwargs) -> torch.Tensor:
    # e.g. get_alpha_bar("cosine", 1000) or get_alpha_bar("linear", 1000, beta_end=0.01)
    if name not in SCHEDULES:
        raise ValueError(f"Unknown schedule '{name}'. Options: {list(SCHEDULES)}")
    return SCHEDULES[name](T, **kwargs)



# Inference on new images 

def load_trained_diffusion(run_dir: Path, device: torch.device) -> tuple[Diffusion, dict]:
    """Rebuilds the network of a training run (runs/<run>/config.json) and loads last.pt."""
    from training import build_method   # imported here: training.py imports this module
    config = json.loads((run_dir / "config.json").read_text())
    if config["method"] != "diffusion":
        raise ValueError(f"{run_dir} is a '{config['method']}' run, not diffusion")
    method = build_method(argparse.Namespace(**config)).to(device)
    checkpoint = torch.load(run_dir / "last.pt", map_location=device, weights_only=True)
    method.load_state_dict(checkpoint["model"])
    return method.eval(), config


def main():
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from torchvision.utils import save_image

    from common.data import CHECKPOINT_DIR
    from common.transforms import adjust_resolution, downsample

    parser = argparse.ArgumentParser(description="Super-resolve images with a trained diffusion run.")
    parser.add_argument("--run", type=Path, required=True, help="runs/<run> folder with config.json and last.pt")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="image file(s)")
    parser.add_argument("--from-hr", action="store_true",
                        help="inputs are high resolution photos: build the LR exactly as the dataset does "
                             "(crop, 128x128, bicubic to 32x32) and save a comparison with the real HR")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: <run>/inference")
    parser.add_argument("--sampling-steps", type=int, default=None, help="override the run's value")
    parser.add_argument("--num-samples", type=int, default=1, help="SR samples per image (different x_T)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--edsr-weights", type=Path, default=CHECKPOINT_DIR / "edsr_x4.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    method, config = load_trained_diffusion(args.run, device)
    if args.sampling_steps:
        method.sampling_steps = args.sampling_steps
    sr_model = load_pretrained_edsr(args.edsr_weights).to(device) if config["condition"] == "edsr" else None
    out_dir = args.output_dir or args.run / "inference"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    for path in args.input:
        with Image.open(path) as image:
            image = image.convert("RGB")
            hr = adjust_resolution(128)(image) if args.from_hr else None
            lr = downsample(32)(hr) if args.from_hr else to_tensor(image)
        if lr.shape[-2:] != (32, 32):
            print(f"warning: {path.name} is {tuple(lr.shape[-2:])}; the model was trained on 32x32 inputs")

        lr = lr.unsqueeze(0).repeat(args.num_samples, 1, 1, 1).to(device)   # (num_samples, 3, h, w)
        sr = method.super_resolve(lr, sr_model)                              # one x_T per sample
        for k, image_k in enumerate(sr):
            suffix = f"_{k}" if args.num_samples > 1 else ""
            save_image(image_k, out_dir / f"{path.stem}_sr{suffix}.png")

        if args.from_hr:  # LR (nearest) | condition | SR samples | HR
            cond = (conditional_lr(sr_model, lr[:1]) + 1) / 2 if sr_model is not None else \
                F.interpolate(lr[:1], scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)
            row = [F.interpolate(lr[:1], scale_factor=4, mode="nearest"), cond, sr, hr[None].to(device)]
            save_image(torch.cat(row), out_dir / f"{path.stem}_comparison.png", nrow=3 + args.num_samples, padding=2)
        print(f"{path.name}: {args.num_samples} SR image(s) -> {out_dir}")


if __name__ == "__main__":
    main()
