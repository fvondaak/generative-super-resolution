"""
Training loop for the conditional diffusion model.

    python src/training.py --condition edsr
    python src/training.py --condition bicubic --epochs 50
    python src/training.py --limit 64 --epochs 1 --val-batches 1        # quick test
    python src/training.py --resume runs/<run>/last.pt                  # continue a run

The method (src/methods/diffusion.py) defines how one training step works and how it
generates an image; this file handles data, validation, logging and checkpoints.
Each run writes to runs/<method>_<condition>_<time>/: config.json, metrics.jsonl
(one line per epoch) and last.pt.
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from common.data import CACHE_DIR, DATA_DIR, ROOT_DIR, ImageNet100, create_split, get_dataloader
from common.metrics import psnr
from common.transforms import adjust_resolution, downsample
from methods.base import Batch, Method
from methods.diffusion import Diffusion
from models.placeholder import PlaceholderNet

HR_SIZE, LR_SIZE = 128, 32
RUNS_DIR = ROOT_DIR / "runs"
CONDITION_FILE = CACHE_DIR / "edsr_x4_cond.npy"


def build_method(args) -> Method:
    # TODO: replace the placeholder network with the real U-Net (models/unet.py).
    # Its input has 6 channels: concat(x_t, cond).
    if args.method == "diffusion":
        net = PlaceholderNet(in_channels=6, time_conditioned=True, max_t=args.T)
        return Diffusion(net, T=args.T, schedule=args.schedule, learning_rate=args.learning_rate,
                         sampling_steps=args.sampling_steps)
    raise ValueError(f"unknown method {args.method}")


class Trainer:
    def __init__(self, method: Method, train_loader, val_loader, device: torch.device,
                 run_dir: Path, val_batches: int = 4, log_every: int = 100):
        self.method = method
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.run_dir = run_dir
        self.val_batches = val_batches
        self.log_every = log_every

    def prepare_batch(self, raw) -> Batch:
        # The dataset gives [0, 1] images: (hr, lr) or (hr, lr, cond) with the EDSR cache.
        hr, lr, *rest = (x.to(self.device, non_blocking=True) for x in raw)
        cond = rest[0] if rest else F.interpolate(
            lr, size=hr.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)
        return Batch(hr=hr * 2 - 1, lr=lr * 2 - 1, cond=cond * 2 - 1)   # every method gets [-1, 1]

    def train_epoch(self) -> dict:
        self.method.train()
        
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        
        totals, n_steps = {}, 0
        start = time.perf_counter()
        
        for raw in self.train_loader:
            logs = self.method.train_step(self.prepare_batch(raw))
        
            for name, value in logs.items():
                totals[name] = totals.get(name, 0.0) + value
        
            n_steps += 1
        
            if n_steps % self.log_every == 0:
                print(f"  step {n_steps}/{len(self.train_loader)} " +
                      " ".join(f"{k}={v:.4f}" for k, v in logs.items()), flush=True)

        stats = {f"train_{name}": total / n_steps for name, total in totals.items()}
        stats["epoch_time_s"] = time.perf_counter() - start
        
        if self.device.type == "cuda":
            stats["peak_gpu_mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 1e9
        return stats

    @torch.no_grad()
    def validate(self) -> dict:
        # Only the first val_batches batches: diffusion sampling is slow. The full
        # evaluation (all metrics, test split) belongs in evaluate.py.
        self.method.eval()
        psnr_sr, psnr_cond, gen_time = [], [], 0.0
        cuda_devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(0)   # same sampling noise every epoch, so epochs are comparable
            for i, raw in enumerate(self.val_loader):
                if i >= self.val_batches:
                    break
                batch = self.prepare_batch(raw)
                if cuda_devices:
                    torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                sr = self.method.generate(batch)
                if cuda_devices:
                    torch.cuda.synchronize(self.device)
                gen_time += time.perf_counter() - start
                psnr_sr.append(psnr(sr, batch.hr))
                # reference only: generative methods usually score a LOWER PSNR than the
                # condition (sharper but less "average" images) and win on LPIPS instead
                psnr_cond.append(psnr(batch.cond, batch.hr))
        psnr_sr, psnr_cond = torch.cat(psnr_sr), torch.cat(psnr_cond)
        return {
            "val_psnr": psnr_sr.mean().item(),
            "val_psnr_condition": psnr_cond.mean().item(),
            "ms_per_image": 1000 * gen_time / len(psnr_sr),
        }

    def save_checkpoint(self, epoch: int):
        torch.save({
            "epoch": epoch,
            "model": self.method.state_dict(),
            "optimizers": {name: opt.state_dict() for name, opt in self.method.optimizers.items()},
        }, self.run_dir / "last.pt")

    def load_checkpoint(self, path: Path) -> int:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.method.load_state_dict(checkpoint["model"])
        for name, opt in self.method.optimizers.items():
            opt.load_state_dict(checkpoint["optimizers"][name])
        return checkpoint["epoch"] + 1   # next epoch to run

    def fit(self, epochs: int, start_epoch: int = 0):
        for epoch in range(start_epoch, epochs):
            print(f"epoch {epoch + 1}/{epochs}", flush=True)
            stats = {"epoch": epoch, **self.train_epoch(), **self.validate()}
            print("  " + " ".join(f"{k}={v:.4g}" for k, v in stats.items() if k != "epoch"), flush=True)
            with open(self.run_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(stats) + "\n")
            self.save_checkpoint(epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=["diffusion"], default="diffusion")
    parser.add_argument("--condition", choices=["edsr", "bicubic"], default="edsr",
                        help="128x128 conditioning image: EDSR from the cache, or bicubic upsampling of the LR")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--val-batches", type=int, default=4, help="validation batches per epoch")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N training images")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None, help="last.pt of a run to continue")
    diffusion = parser.add_argument_group("diffusion")
    diffusion.add_argument("--T", type=int, default=1000)
    diffusion.add_argument("--schedule", choices=["linear", "cosine"], default="cosine")
    diffusion.add_argument("--sampling-steps", type=int, default=50)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    condition_file = None
    if args.condition == "edsr":
        if not CONDITION_FILE.exists():
            raise SystemExit(f"{CONDITION_FILE} not found: run `python src/precompute_condition.py` "
                             "first, or use --condition bicubic")
        condition_file = CONDITION_FILE
    dataset = ImageNet100(DATA_DIR, adjust_resolution(HR_SIZE), downsample(LR_SIZE), condition_file=condition_file)
    train_set, val_set, _ = create_split(dataset, (0.7, 0.2, 0.1))   # same split for every method; test -> evaluate.py
    if args.limit:
        train_set = Subset(train_set, range(min(args.limit, len(train_set))))
    train_loader = get_dataloader(train_set, args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = get_dataloader(val_set, args.batch_size, shuffle=False, num_workers=args.num_workers)

    method = build_method(args).to(device)
    if args.resume:
        run_dir = args.resume.parent
    else:
        run_dir = RUNS_DIR / f"{args.method}_{args.condition}_{datetime.now():%Y%m%d-%H%M%S}"
        run_dir.mkdir(parents=True)
        (run_dir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    n_params = sum(p.numel() for p in method.parameters())
    print(f"{args.method} | condition={args.condition} | {n_params / 1e6:.2f}M params | "
          f"{len(train_set)} train images | {device} | {run_dir}")

    trainer = Trainer(method, train_loader, val_loader, device, run_dir, val_batches=args.val_batches)
    start_epoch = trainer.load_checkpoint(args.resume) if args.resume else 0
    trainer.fit(args.epochs, start_epoch)


if __name__ == "__main__":
    main()
