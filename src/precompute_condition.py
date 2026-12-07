"""
Precompute the EDSR x4 conditioning images I^C for the whole dataset. Run it once.

EDSR is frozen and the transforms are deterministic, so each image always yields the
same I^C. Computing them here once avoids running a 43M-parameter network on every
training batch. Training then reads them with ImageNet100(..., condition_file=...).

    python src/precompute_condition.py               # whole dataset, about 6.6 GB as uint8
    python src/precompute_condition.py --limit 512 --out /tmp/test.npy   # quick test

Writes <out>.npy, an array (N, 3, 128, 128) uint8 whose row i is image i of the dataset,
and <out>.json with the list of images, which ImageNet100 checks before using the cache.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from common.data import CACHE_DIR, CHECKPOINT_DIR, DATA_DIR, ImageNet100
from common.transforms import adjust_resolution, downsample
from models.edsr import load_pretrained_edsr

HR_SIZE, LR_SIZE = 128, 32


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=CHECKPOINT_DIR / "edsr_x4.pt")
    parser.add_argument("--variant", choices=["edsr", "baseline"], default="edsr")
    parser.add_argument("--out", type=Path, default=CACHE_DIR / "edsr_x4_cond.npy")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only the first N images, for testing")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = ImageNet100(DATA_DIR, adjust_resolution(HR_SIZE), downsample(LR_SIZE))
    n = len(dataset) if args.limit is None else min(args.limit, len(dataset))
    # shuffle=False: row i of the cache must be image i of the dataset
    loader = DataLoader(Subset(dataset, range(n)), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers)
    model = load_pretrained_edsr(args.weights, args.variant, scale=HR_SIZE // LR_SIZE).to(device)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    meta_path = args.out.with_suffix(".json")
    meta_path.unlink(missing_ok=True)  # never leave an old index next to a new cache
    tmp_path = args.out.with_name(args.out.stem + ".tmp.npy")
    cond = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(n, 3, HR_SIZE, HR_SIZE))

    i = 0
    with torch.no_grad():
        for _, lr in loader:
            sr = model(lr.to(device) * 255)  # EDSR works in [0, 255]
            cond[i:i + len(sr)] = sr.clamp(0, 255).round().to(torch.uint8).cpu().numpy()
            i += len(sr)
            print(f"\r{i}/{n}", end="", flush=True)
    cond.flush()
    del cond
    tmp_path.replace(args.out)  # only a finished cache gets the final name

    meta = {
        "files": [str(file.relative_to(DATA_DIR)) for file in dataset.data[:n]],
        "weights": args.weights.name,
        "variant": args.variant,
        "hr_size": HR_SIZE,
        "lr_size": LR_SIZE,
        "lr_interpolation": "bicubic, antialias",
    }
    meta_path.write_text(json.dumps(meta))
    print(f"\nsaved {args.out} ({args.out.stat().st_size / 1e9:.2f} GB) and {meta_path.name}")


if __name__ == "__main__":
    main()
