"""Step 3: state swapping and selective removal.

Stage `analysis` (factorial histories only; no test data is touched):
  * estimate the A, B and C components of the final hidden state as factorial
    main effects over the 2x2x2 design;
  * rank units (GRU) or nodes (graph / complex models) by the size of the B
    component; and
  * select the single unit or node whose swap suppresses re-expression most.

Stage `test` / `confirmation` (fresh matched histories, selections fixed):
  * re-expression with delays of 0, 4, 8 and 12 shared events;
  * selective removal: subtract the B (or A) component, with three controls of
    equal size (random direction, unrelated need C, same-condition donor);
  * state swapping: copy subsets of the A-only state into the A+B state:
    best single unit/node, top-k ranked, 20 random k-subsets, named nodes,
    all node states, edge (relation) states, and edge blocks E1..E4;
  * complex model only: amplitude-only and phase-only swaps after global
    phase alignment, global phase rotation (symmetry check) and per-channel
    rotations.

Writes <runs>/swap/<model>_s<seed>/<stage>.npz and .json.
"""
import argparse
import itertools
from pathlib import Path

# iemon.common must be imported before NumPy/PyTorch: it fixes threads and determinism.
from iemon.common import (CONTROL_SEED_OFFSET, DEFAULT_RUNS, DELAYS, GRAPH_MODELS, MODELS, PAIRS,
                          SEEDS, dump, save)

import numpy as np
import torch

from iemon.environment import count_reexpression
from iemon.models import PhasePolicy, rotate
from iemon.policy import FrozenPolicy, swap_and_continue

EDGES = list(itertools.permutations(range(4), 2))  # (dst, src) of each of the 12 edge states


def node_indices(nodes):
    """State coordinates of whole nodes (16 values per node)."""
    return (np.asarray(nodes)[:, None] * 16 + np.arange(16)).reshape(-1)


def edge_indices(edges):
    """State coordinates of edge states (8 values per edge, after the 64 node values)."""
    return (64 + np.asarray(edges)[:, None] * 8 + np.arange(8)).reshape(-1)


def norm_to(v, norm):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30) * norm


def phase_aligned_donor(policy, recipient, donor):
    """Rotate the donor by the global phase that best aligns it with the recipient."""
    r = PhasePolicy.unpack(policy.tensor(recipient))
    d = PhasePolicy.unpack(policy.tensor(donor))
    phi = torch.angle((d.conj() * r).sum((1, 2)))
    return PhasePolicy.pack(d * torch.exp(1j * phi[:, None, None])).cpu().numpy()


@torch.no_grad()
def analyze(runs, name, seed):
    out = Path(runs) / "swap" / f"{name}_s{seed}" / "analysis.npz"
    if out.exists():
        return
    m = FrozenPolicy(runs, name, seed)
    data = np.load(Path(runs) / "data" / f"factorial_s{seed}.npz")
    flags = data["flags"].astype(float)
    graph = name in GRAPH_MODELS
    components, donors, ranks, best, analysis_n = [], [], [], [], []
    for pi, (a, b) in enumerate(PAIRS):
        ss = m.encode(data["history"][pi].reshape(-1, 18, 4)).reshape(8, 64, m.d)
        comp = np.einsum("gf,gns->fs", flags, ss) / 512          # half main effects of A, B, C
        s = ss[[6, 4]]                                           # A+B and A-only histories
        cur, post, _ = m.outcomes(s.reshape(-1, m.d), np.tile(data["common"][pi], (2, 1, 1)), a)
        _, success, _, _ = count_reexpression(cur.reshape(2, 64, 4), post.reshape(2, 64, 4),
                                              data["oracle_current"][pi], data["oracle_post"][pi, 0], a, b)
        candidates = np.arange(4 if graph else 64)
        sets = {str(k): (node_indices([k]) if graph else [k]) for k in candidates}
        donor = phase_aligned_donor(m, s[0], s[1]) if name == "phase_learn" else s[1]
        _, pp = swap_and_continue(m, s[0], donor, sets, data["common"][pi], a)
        lost = ((pp.argmax(-1) != b) & success[None]).sum(-1)
        best.append(int(np.argmax(lost)))                        # first index on ties
        if graph:
            rank = np.argsort(-np.linalg.norm(comp[1, :64].reshape(4, 16), axis=-1), kind="stable")
        else:
            rank = np.argsort(-abs(comp[1]), kind="stable")
        components.append(comp)
        donors.append(ss[6])
        ranks.append(rank)
        analysis_n.append(int(success.sum()))
    save(out, components=np.stack(components).astype(np.float32), donor=np.stack(donors),
         rank=np.stack(ranks), best=np.array(best), analysis_success_n=np.array(analysis_n))
    dump(out.with_suffix(".json"), dict(name=name, seed=seed, stage="analysis"))
    print("analysis done", name, seed, flush=True)


def phase_swaps(m, recipient, donor, common, a, b, rng):
    """Complex model: amplitude/phase swaps, node swaps and rotation checks."""
    r = PhasePolicy.unpack(m.tensor(recipient))
    d = PhasePolicy.unpack(m.tensor(donor))
    c = (d.conj() * r).sum((1, 2))
    phi = torch.angle(c)
    aligned = d * torch.exp(1j * phi[:, None, None])
    raw = {}
    align_error = float((4 * (m.read(m.tensor(donor)) - m.read(PhasePolicy.pack(aligned)))).abs().max())
    assert align_error < 1e-5, "donor global-phase invariance failed"
    amp_r, amp_d = r.abs(), aligned.abs()
    unit_r = torch.where(amp_r > 0, r / amp_r.clamp_min(1e-30), torch.ones_like(r))
    unit_d = torch.where(amp_d > 0, aligned / amp_d.clamp_min(1e-30), torch.ones_like(d))
    patches = {"T1_amplitude": PhasePolicy.pack(amp_d * unit_r),   # donor amplitudes, recipient phases
               "T2_phase": PhasePolicy.pack(amp_r * unit_d),       # recipient amplitudes, donor phases
               "T6_full": PhasePolicy.pack(aligned)}
    for label, ids in [("T3_B", [b]), ("T4_nextB", [(b + 1) % 4]), ("T5_endpoints", [b, (b + 1) % 4])]:
        z = r.clone()
        z[:, ids] = aligned[:, ids]
        patches[label] = PhasePolicy.pack(z)
    for label, s in patches.items():
        v, p, _ = m.outcomes(s.cpu().numpy(), common, a)
        raw[label + "_current"] = v
        raw[label + "_post"] = p
    base_cur, base_post, _ = m.outcomes(recipient, common, a)
    t0_errors, t7_current, t7_post = [], [], []
    for _ in range(10):
        # T0: one global rotation per state; outputs must not change.
        angles = rng.uniform(-np.pi, np.pi, len(r))
        v, p, _ = m.outcomes(rotate(m.tensor(recipient), m.tensor(angles)).cpu().numpy(), common, a)
        t0_errors.append(max(float(abs(4 * (v - base_cur)).max()), float(abs(4 * (p - base_post)).max())))
        # T7: the same per-channel rotation on every node (readout-invariant, update may change).
        channel = rng.uniform(-np.pi, np.pi, (len(r), 1, 8))
        v, p, _ = m.outcomes(rotate(m.tensor(recipient), m.tensor(channel)).cpu().numpy(), common, a)
        t7_current.append(v)
        t7_post.append(p)
    raw["T0_errors"] = np.array(t0_errors)
    assert max(t0_errors) < 1e-5, "global phase symmetry broken"
    raw["T7_current"] = np.stack(t7_current)
    raw["T7_post"] = np.stack(t7_post)
    beta = torch.angle((r.conj() * aligned).sum(1))
    v, p, _ = m.outcomes(rotate(m.tensor(recipient), beta[:, None, :]).cpu().numpy(), common, a)
    raw["T7_donor_current"] = v
    raw["T7_donor_post"] = p
    return raw


@torch.no_grad()
def evaluate(runs, name, seed, split):
    folder = Path(runs) / "swap" / f"{name}_s{seed}"
    out = folder / f"{split}.npz"
    if out.exists():
        return
    analysis = np.load(folder / "analysis.npz")
    m = FrozenPolicy(runs, name, seed)
    data = np.load(Path(runs) / "data" / f"{split}_s{seed}.npz")
    graph = name in GRAPH_MODELS
    units = 4 if graph else 64
    ks = [1, 2, 4] if graph else [1, 2, 4, 8, 16, 32, 64]
    expand = node_indices if graph else np.asarray
    current, posts, raw, rows = [], [], {}, []
    for pi, (a, b) in enumerate(PAIRS):
        s = m.encode(data["history"][pi].reshape(-1, 18, 4)).reshape(2, 64, m.d)
        common = data["common"][pi]
        cur, _, _ = m.outcomes(s.reshape(-1, m.d), np.tile(common, (2, 1, 1)), a)
        cur = cur.reshape(2, 64, 4)
        current.append(cur)
        pp = []
        for delay in DELAYS:
            _, p, _ = m.outcomes(s.reshape(-1, m.d), np.tile(common, (2, 1, 1)), a, delay)
            pp.append(p.reshape(2, 64, 4))
        posts.append(np.stack(pp))

        # Selective removal with equal-norm controls.
        va, vb, vc = analysis["components"][pi]
        delta = -2 * vb
        norm = np.linalg.norm(delta)
        rng = np.random.default_rng(np.random.SeedSequence([CONTROL_SEED_OFFSET + seed, pi, 10]))
        removals = {"remove_B": s[0] + delta,
                    "remove_A": s[0] - 2 * va,
                    "noise": s[0] + norm_to(rng.normal(size=s[0].shape), norm),
                    "unrelated_C": s[0] + norm_to(-2 * vc[None], norm),
                    "same_condition_donor": s[0] + norm_to(analysis["donor"][pi] - s[0], norm)}
        for label, patched in removals.items():
            v, p, _ = m.outcomes(patched, common, a)
            raw.setdefault(label + "_current", []).append(v)
            raw.setdefault(label + "_post", []).append(p)

        # State swapping (selections fixed in the analysis stage).
        sets = {"best_single": expand([int(analysis["best"][pi])])}
        for k in ks:
            sets[f"top{k}"] = expand(analysis["rank"][pi, :k])
            for rep in range(20):
                sets[f"random{k}_{rep}"] = expand(rng.choice(units, k, replace=False))
        if graph:
            for label, ids in [("node_B", [b]), ("node_nextB", [(b + 1) % 4]), ("endpoints", [b, (b + 1) % 4]),
                               ("nodes_AB", sorted({a, b})), ("all_nodes", list(range(4)))]:
                sets[label] = expand(ids)
            sets["whole_state"] = np.arange(m.d)
        if name == "reentrant":
            sets["edges"] = np.arange(64, m.d)
            # Edge resolution: E1 = the two edges between B and B+1, E2 = all ten
            # edges touching B or B+1, E3 = the two remaining edges, E4 = all 12.
            end = {b, (b + 1) % 4}
            blocks = {"E1": [j for j, (u, v) in enumerate(EDGES) if {u, v} == end],
                      "E2": [j for j, (u, v) in enumerate(EDGES) if u in end or v in end],
                      "E3": [j for j, (u, v) in enumerate(EDGES) if u not in end and v not in end],
                      "E4": list(range(12))}
            edge_rng = np.random.default_rng(np.random.SeedSequence([CONTROL_SEED_OFFSET + seed, pi, 20]))
            for label, ids in blocks.items():
                sets[label] = edge_indices(ids)
                for rep in range(20):
                    sets[f"{label}_random{rep}"] = edge_indices(edge_rng.choice(12, len(ids), replace=False))
        donor = phase_aligned_donor(m, s[0], s[1]) if name == "phase_learn" else s[1]
        labels = list(sets)
        v, p = swap_and_continue(m, s[0], donor, sets, common, a)
        raw.setdefault("unit_current", []).append(v)
        raw.setdefault("unit_post", []).append(p)
        if name == "phase_learn":
            for key, val in phase_swaps(m, s[0], s[1], common, a, b, rng).items():
                raw.setdefault(key, []).append(val)
    save(out, current=np.stack(current), post=np.stack(posts), oracle_current=data["oracle_current"],
         oracle_post=data["oracle_post"], k_values=np.array(ks), **{k: np.stack(v) for k, v in raw.items()})
    meta = dict(name=name, seed=seed, split=split, unit_labels=labels)
    if name == "phase_learn":
        omega = m.m.omega.cpu().numpy()
        meta["omega"] = omega.tolist()
        meta["distance_to_pi"] = np.abs(np.angle(np.exp(1j * (omega - np.pi)))).tolist()
    dump(out.with_suffix(".json"), meta)
    print("evaluated", name, seed, split, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(DEFAULT_RUNS))
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--splits", nargs="+", default=["test", "confirmation"], choices=["test", "confirmation"])
    args = ap.parse_args()
    for name in args.models:
        for seed in args.seeds:
            analyze(args.runs, name, seed)
            for split in args.splits:
                evaluate(args.runs, name, seed, split)


if __name__ == "__main__":
    main()
