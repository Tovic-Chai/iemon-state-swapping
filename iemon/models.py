"""Recurrent need policies with about 40k parameters each.

Every model reads the 12-value input of one time step (four ring events plus
success/failure feedback for the four needs) and outputs four non-negative
scores, one per need; the agent treats the need with the largest score.

Model families
  gru          one 64-unit GRU over the whole input (all nodes mixed).
  reentrant    four 16-d node states plus twelve 8-d directed edge (relation)
               states; nodes and edges update each other.
  phase_learn  complex-valued model: each node holds 8 complex channels; an
               x=-1 event rotates channel phases by learned angles, messages
               are gated by the cosine of node phase differences, and the
               readout uses only amplitudes and node inner products.
Controls
  local_gru    one 16-unit GRU per node, joined only in the readout
               (no communication between nodes).
  message      graph model with gated node-to-node messages but no edge state.

Parameter creation order is kept fixed because it determines initial weights.
"""
import itertools

import torch
from torch import nn


def _head(base, d):
    """Two-layer readout whose width brings the total to about 40,000 parameters."""
    w = min(range(8, 256), key=lambda w: abs(base + d * w + w + w * w + w + 4 * w + 4 - 40000))
    return nn.Sequential(nn.Linear(d, w), nn.Tanh(), nn.Linear(w, w), nn.Tanh(), nn.Linear(w, 4), nn.Softplus())


def _local_inputs(x):
    """Per-node input: own event, own success, own failure, one-hot node role."""
    local = torch.stack([x[..., :4], x[..., 4:8], x[..., 8:]], -1)
    roles = torch.eye(4, device=x.device, dtype=x.dtype).expand(*local.shape[:-2], 4, 4)
    return torch.cat([local, roles], -1)


class GRUPolicy(nn.Module):
    """`gru` (one shared hidden state) or `local_gru` (four isolated node GRUs)."""

    def __init__(self, name):
        super().__init__()
        assert name in ("gru", "local_gru")
        self.name = name
        self.state_dim = 64
        if name == "gru":
            self.input = nn.Sequential(nn.Linear(12, 32), nn.Tanh())
            self.gru = nn.GRU(32, 64, batch_first=True)
        else:
            self.local = nn.GRU(7, 16, batch_first=True)
        self.head = _head(sum(p.numel() for p in self.parameters()), 64)

    def initial(self, n):
        return torch.zeros(n, 64, device=next(self.parameters()).device)

    def read_state(self, s):
        return self.head(s) * 0.5

    def forward(self, x):
        if self.name == "gru":
            h = self.gru(self.input(x))[0]
        else:
            B, T, _ = x.shape
            inp = _local_inputs(x).permute(0, 2, 1, 3).reshape(B * 4, T, 7)
            h = self.local(inp)[0].reshape(B, 4, T, 16).permute(0, 2, 1, 3).flatten(2)
        return self.read_state(h)

    def step(self, x, s):
        if self.name == "gru":
            _, h = self.gru(self.input(x)[:, None], s[None])
            state = h[0]
        else:
            n = len(x)
            _, h = self.local(_local_inputs(x).reshape(n * 4, 1, 7), s.reshape(1, n * 4, 16))
            state = h.reshape(n, 64)
        return self.read_state(state), state


class GraphPolicy(nn.Module):
    """Four need nodes on a fully connected directed graph.

    Each node only receives its own event and feedback. State layout:
    [node states 4 x 16 | edge states 12 x 8] (reentrant, 160 values) or
    [node states 4 x 16] (message, 64 values). Edge j connects (dst, src) =
    PAIRS[j] in itertools.permutations order.
    """

    def __init__(self, name):
        super().__init__()
        assert name in ("reentrant", "message")
        self.name = name
        edges = list(itertools.permutations(range(4), 2))
        self.register_buffer("dst", torch.tensor([i for i, j in edges]))
        self.register_buffer("src", torch.tensor([j for i, j in edges]))
        self.has_edge = name == "reentrant"
        self.state_dim = 160 if self.has_edge else 64
        self.node = nn.GRUCell(7 + 16, 16)
        if self.has_edge:
            self.edge = nn.GRUCell(32, 8)
        self.gate = nn.Linear(40 if self.has_edge else 32, 1)
        self.value = nn.Linear(16, 16, bias=False)
        self.head = _head(sum(p.numel() for p in self.parameters()), self.state_dim)

    def initial(self, n):
        return torch.zeros(n, self.state_dim, device=next(self.parameters()).device)

    def read_state(self, s):
        return self.head(s) * 0.5

    def step(self, x, s):
        n = len(s)
        h = s[:, :64].reshape(n, 4, 16)
        e = s[:, 64:].reshape(n, 12, 8) if self.has_edge else None
        inp = _local_inputs(x)
        pieces = [h[:, self.dst], h[:, self.src]] + ([e] if self.has_edge else [])
        weight = torch.sigmoid(self.gate(torch.cat(pieces, -1)))
        messages = weight * self.value(h[:, self.src])
        msg = torch.zeros_like(h).index_add(1, self.dst, messages) / 3
        inp = torch.cat([inp, msg], -1)
        hn = self.node(inp.reshape(n * 4, -1), h.reshape(n * 4, 16)).reshape(n, 4, 16)
        if self.has_edge:
            pair = torch.cat([hn[:, self.dst], hn[:, self.src]], -1).reshape(n * 12, 32)
            en = self.edge(pair, e.reshape(n * 12, 8)).reshape(n, 96)
            state = torch.cat([hn.reshape(n, 64), en], -1)
        else:
            state = hn.reshape(n, 64)
        return self.read_state(state), state

    def forward(self, x):
        s = self.initial(len(x))
        ys = []
        for t in range(x.shape[1]):
            y, s = self.step(x[:, t], s)
            ys.append(y)
        return torch.stack(ys, 1)


class PhasePolicy(nn.Module):
    """Complex-valued phase-interference model (U(1)-equivariant update).

    State: 4 nodes x 8 complex channels, stored as 64 reals
    [node][real 8 | imag 8]. A global phase rotation of the whole state leaves
    every output unchanged, now and in the future.
    """

    eps = 1e-3

    def __init__(self, name="phase_learn"):
        super().__init__()
        assert name == "phase_learn"
        self.name = name
        self.state_dim = 64
        edges = list(itertools.permutations(range(4), 2))
        self.register_buffer("dst", torch.tensor([i for i, j in edges]))
        self.register_buffer("src", torch.tensor([j for i, j in edges]))
        self.register_buffer("pair_i", torch.tensor([i for i, j in itertools.combinations(range(4), 2)]))
        self.register_buffer("pair_j", torch.tensor([j for i, j in itertools.combinations(range(4), 2)]))
        self.A_re = nn.Parameter(0.8 * torch.eye(8) + 0.02 * torch.randn(8, 8))
        self.A_im = nn.Parameter(0.02 * torch.randn(8, 8))
        self.W_re = nn.Parameter(torch.randn(12, 8, 8) * 0.02)
        self.W_im = nn.Parameter(torch.randn(12, 8, 8) * 0.02)
        self.gain = nn.Parameter(torch.randn(2, 8) * 0.02)
        self.radial_bias = nn.Parameter(torch.full((8,), 0.02))
        self.leak = nn.Parameter(torch.tensor(-1.0986123))
        self.initial_amplitude = nn.Parameter(torch.full((4, 8), -0.43275213))
        # Learned rotation angle per channel (omega = pi would make matched
        # balanced histories collapse to the same state).
        self.omega = nn.Parameter(torch.linspace(0.35, 2.8, 8))
        self.head = _head(sum(p.numel() for p in self.parameters()), 44)

    @staticmethod
    def unpack(s):
        q = s.reshape(-1, 4, 2, 8)
        return torch.complex(q[:, :, 0], q[:, :, 1])

    @staticmethod
    def pack(z):
        return torch.stack([z.real, z.imag], 2).flatten(1)

    def initial(self, n):
        a = nn.functional.softplus(self.initial_amplitude)[None].expand(n, -1, -1)
        return self.pack(torch.complex(a, torch.zeros_like(a)))

    def features(self, s):
        z = self.unpack(s)
        amp = z.abs().flatten(1)
        gram = (z[:, self.pair_i].conj() * z[:, self.pair_j]).sum(-1)
        return torch.cat([amp, gram.real, gram.imag], -1)

    def read_state(self, s):
        return self.head(self.features(s)) * 0.5

    def step(self, x, s):
        z = self.unpack(s)
        theta = (1 - x[:, :4, None]) * 0.5 * self.omega[None, None]
        z = z * torch.complex(torch.cos(theta), torch.sin(theta))
        feedback = torch.stack([x[:, 4:8], x[:, 8:]], -1)
        z = z * (1 + torch.tanh(feedback @ self.gain))          # treatment acts on amplitude only
        S = z.sum(-1)                                            # representative node phasor
        num = (S[:, self.dst] * S[:, self.src].conj()).real
        den = torch.sqrt(S.abs().square() + self.eps ** 2)
        g = num / (den[:, self.dst] * den[:, self.src])          # ~ cos(phase difference)
        A = torch.complex(self.A_re, self.A_im)
        W = torch.complex(self.W_re, self.W_im)
        msg = torch.einsum("eok,nek->neo", W, z[:, self.src]) * g[:, :, None]
        m = torch.zeros_like(z).index_add(1, self.dst, msg)
        v = z @ A.T + m
        r = torch.sqrt(v.abs().square() + self.eps ** 2)
        radial = v * (torch.relu(r + self.radial_bias) / r)
        alpha = torch.sigmoid(self.leak)
        out = (1 - alpha) * z + alpha * radial
        state = self.pack(out)
        return self.read_state(state), state

    def forward(self, x):
        s = self.initial(len(x))
        ys = []
        for t in range(x.shape[1]):
            y, s = self.step(x[:, t], s)
            ys.append(y)
        return torch.stack(ys, 1)


def rotate(s, phi):
    """Rotate packed complex states by phi (scalar per row, or per channel)."""
    z = PhasePolicy.unpack(s)
    q = torch.as_tensor(phi, device=s.device, dtype=s.dtype)
    if q.ndim == 1:
        q = q[:, None, None]
    z = z * torch.complex(torch.cos(q), torch.sin(q))
    return PhasePolicy.pack(z)


def make(name):
    if name in ("gru", "local_gru"):
        return GRUPolicy(name)
    if name in ("reentrant", "message"):
        return GraphPolicy(name)
    if name == "phase_learn":
        return PhasePolicy(name)
    raise ValueError(name)
