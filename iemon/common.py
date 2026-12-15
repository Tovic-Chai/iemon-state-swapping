"""Shared settings, constants and small I/O helpers.

Importing this module fixes the numerical settings used for every run in the
paper: single-threaded BLAS, no TF32, and deterministic CUDA kernels. Import it
before NumPy or PyTorch do any work.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "1"

import itertools
import json
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REPO = Path(__file__).resolve().parent.parent
DEFAULT_RUNS = REPO / "runs"

# Five training seeds of the confirmation stage reported in the paper.
SEEDS = [66, 77, 88, 99, 110]
# Models retrained in the confirmation stage. The first three are the model
# families whose carriers the paper localises; local_gru (no communication
# between nodes) and message (messages but no relational state) are controls.
MODELS = ["gru", "reentrant", "phase_learn", "local_gru", "message"]
GRAPH_MODELS = ["reentrant", "message", "phase_learn"]
# Ordered need pairs (A, B): A is the dominant need, B the masked one.
PAIRS = list(itertools.permutations(range(4), 2))
SPLITS = ["analysis", "test", "confirmation"]
DELAYS = (0, 4, 8, 12)

# Random-stream offsets (combined with the model seed).
TRAIN_SEED_OFFSET = 25200000
SPLIT_SEED_OFFSET = {"analysis": 32100000, "test": 32200000, "confirmation": 32300000}
CONTROL_SEED_OFFSET = 32400000


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def save(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def read(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
