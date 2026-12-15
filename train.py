"""Step 2: train the policies.

Each model is trained for 40 epochs on the same closed-loop data (AdamW,
lr 1e-3, weight decay 1e-4, batch 512, gradient clipping at 1). The loss is the
mean squared error to the counterfactual cost-gain targets over steps 4..31,
scaled by 1/0.25. The checkpoint with the lowest validation loss is kept
(earliest epoch on ties). Torch seed = 25,200,000 + model seed.

Writes <runs>/fits/<model>_s<seed>/best.pt and training.json.
Use --jobs N to train several (model, seed) runs in parallel processes on one GPU.
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# iemon.common must be imported before NumPy/PyTorch: it fixes threads and determinism.
from iemon.common import DEFAULT_RUNS, DEVICE, MODELS, SEEDS, TRAIN_SEED_OFFSET, dump

import numpy as np
import torch
from torch import nn

from iemon.models import make
from iemon.policy import checkpoint_path

EPOCHS = 40


def train_one(runs, name, seed):
    dest = checkpoint_path(runs, name, seed)
    if (dest.parent / "training.json").exists():
        print("skip (exists)", name, seed, flush=True)
        return
    data = Path(runs) / "data"
    tr = np.load(data / "train.npz")
    va = np.load(data / "validation.npz")
    x = torch.tensor(tr["observations"], device=DEVICE)
    y = torch.tensor(tr["targets"], device=DEVICE)
    vx = torch.tensor(va["observations"], device=DEVICE)
    vy = torch.tensor(va["targets"], device=DEVICE)

    torch.manual_seed(TRAIN_SEED_OFFSET + seed)
    torch.cuda.manual_seed_all(TRAIN_SEED_OFFSET + seed)
    m = make(name).to(DEVICE)
    optim = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.0001)
    best = float("inf")
    log = []
    start = time.monotonic()
    dest.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(EPOCHS):
        m.train()
        losses = []
        for ix in torch.randperm(len(x), device=DEVICE).split(512):
            optim.zero_grad(set_to_none=True)
            loss = ((m(x[ix])[:, 4:] - y[ix, 4:]) / 0.25).square().mean()
            assert torch.isfinite(loss), "non-finite loss"
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            optim.step()
            losses.append(float(loss.detach()))
        m.eval()
        with torch.no_grad():
            val = float(np.mean([float(((m(vx[i:i + 512])[:, 4:] - vy[i:i + 512, 4:]) / 0.25).square().mean())
                                 for i in range(0, len(vx), 512)]))
        log.append(dict(epoch=epoch + 1, train=float(np.mean(losses)), validation=val))
        if val < best:
            best = val
            torch.save(dict(state_dict=m.state_dict(), name=name, seed=seed, epoch=epoch + 1, validation=val), dest)
        if (epoch + 1) % 10 == 0:
            print(f"train {name} s{seed} epoch {epoch + 1} validation {val:.5f} ({time.monotonic() - start:.0f}s)", flush=True)
    dump(dest.parent / "training.json", dict(name=name, seed=seed, log=log, best_validation=best,
                                             seconds=time.monotonic() - start,
                                             parameters=sum(p.numel() for p in m.parameters())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(DEFAULT_RUNS))
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--jobs", type=int, default=1, help="parallel training processes (default 1)")
    args = ap.parse_args()
    jobs = [(name, seed) for name in args.models for seed in args.seeds]
    if args.jobs <= 1:
        for name, seed in jobs:
            train_one(args.runs, name, seed)
        return

    def launch(job):
        name, seed = job
        cmd = [sys.executable, "-X", "utf8", __file__, "--runs", args.runs, "--models", name, "--seeds", str(seed)]
        return subprocess.run(cmd).returncode

    with ThreadPoolExecutor(args.jobs) as pool:
        codes = list(pool.map(launch, jobs))
    failed = [job for job, code in zip(jobs, codes) if code != 0]
    if failed:
        sys.exit(f"failed runs: {failed}")


if __name__ == "__main__":
    main()
