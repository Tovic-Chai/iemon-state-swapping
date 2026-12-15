"""Frozen trained policy with explicit access to its recurrent state.

The state-swapping experiments run a history through the network, edit the
final hidden state, and then continue the run from the edited state.
"""
from pathlib import Path

import numpy as np
import torch

from .common import DEVICE
from .models import make


def checkpoint_path(runs, name, seed):
    return Path(runs) / "fits" / f"{name}_s{seed}" / "best.pt"


def with_feedback_slots(x):
    """Append eight zero feedback values to 4-value event rows."""
    return torch.cat([x, torch.zeros(*x.shape[:-1], 8, device=x.device, dtype=x.dtype)], -1)


class FrozenPolicy:
    def __init__(self, runs, name, seed):
        self.name = name
        self.seed = seed
        pack = torch.load(checkpoint_path(runs, name, seed), weights_only=True, map_location=DEVICE)
        self.m = make(name).to(DEVICE).eval()
        self.m.load_state_dict(pack["state_dict"])
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.d = self.m.state_dim

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)

    def read(self, s):
        """Decision scores (network output divided by 4, the query probability)."""
        return self.m.read_state(s) / 4

    def step(self, x, s):
        return self.m.step(x, s)[1]

    @torch.no_grad()
    def encode(self, histories):
        """Final hidden state after an event-only history (n, T, 4)."""
        out = []
        for i in range(0, len(histories), 256):
            x = self.tensor(histories[i:i + 256])
            s = self.m.initial(len(x))
            for t in range(x.shape[1]):
                s = self.step(with_feedback_slots(x[:, t]), s)
            out.append(s.cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def outcomes(self, states, common, a, delay=0):
        """Continue from `states` with the shared future events `common`.

        Returns (current scores, post-treatment scores, scores right after the
        treatment step). Protocol: `delay` shared events, then shared event 12
        together with a successful treatment of need a, then events 15 and 16.
        """
        current, post, immediate = [], [], []
        for i in range(0, len(states), 256):
            q = self.tensor(states[i:i + 256])
            x = self.tensor(common[i:i + 256])
            current.append(self.read(q).cpu().numpy())
            for t in range(delay):
                q = self.step(with_feedback_slots(x[:, t]), q)
            event = with_feedback_slots(x[:, 12])
            event[:, 4 + a] = 1
            q = self.step(event, q)
            immediate.append(self.read(q).cpu().numpy())
            for t in [15, 16]:
                q = self.step(with_feedback_slots(x[:, t]), q)
            post.append(self.read(q).cpu().numpy())
        return np.concatenate(current), np.concatenate(post), np.concatenate(immediate)


def swap_and_continue(policy, recipient, donor, index_sets, common, a):
    """State swapping: for every named index set, copy those state coordinates
    from `donor` (A-only history) into `recipient` (A+B history) and continue.

    Returns current and post-treatment scores with shape (sets, n, 4).
    """
    labels = list(index_sets)
    patched = []
    for label in labels:
        ix = np.asarray(index_sets[label], dtype=int)
        s = recipient.copy()
        s[:, ix] = donor[:, ix]
        patched.append(s)
    n = len(recipient)
    v, p, _ = policy.outcomes(np.concatenate(patched), np.tile(common, (len(labels), 1, 1)), a)
    return v.reshape(len(labels), n, 4), p.reshape(len(labels), n, 4)
