"""Step 1: generate all data and run the exact Bayes filter gate.

Writes to <runs>/data/:
  train.npz, validation.npz        closed-loop training episodes (16,384 / 2,048 x 32 steps)
  <split>_s<seed>.npz              matched A+B / A-only histories, 12 ordered pairs x 64,
                                   with exact Bayes filter scores (split = analysis, test, confirmation)
  factorial_s<seed>.npz            2x2x2 factorial histories (A, B, third need) used only to
                                   estimate the A/B/C state components and select carriers
  bayes_gate.json                  re-expression rate of the exact Bayes filter per seed/split

Gate: the Bayes filter must reach a re-expression rate of at least 40% on at
least 4 of 5 seeds in every split, i.e. the criterion is reachable at all.
"""
import argparse
import itertools
from pathlib import Path

# iemon.common must be imported before NumPy/PyTorch: it fixes threads and determinism.
from iemon.common import DEFAULT_RUNS, PAIRS, SEEDS, SPLITS, SPLIT_SEED_OFFSET, dump, save

import numpy as np

from iemon.environment import count_reexpression, generate_histories, oracle_scores, sample_balanced, training_data

FLAGS = np.array(list(itertools.product([-1, 1], repeat=3)))  # (A high?, B high?, C high?)
AB_INDEX, A_ONLY_INDEX = 6, 4                                  # (+1,+1,-1) and (+1,-1,-1)


def split_data(data_dir, split, seed):
    path = data_dir / f"{split}_s{seed}.npz"
    if not path.exists():
        history, common = generate_histories(SPLIT_SEED_OFFSET[split] + seed, n=64)
        current, post, _ = oracle_scores(history, common)
        save(path, history=history, common=common, oracle_current=current, oracle_post=post)
    z = np.load(path)
    eligible = success = 0
    for pi, (a, b) in enumerate(PAIRS):
        c, p = z["oracle_current"][pi], z["oracle_post"][pi, 0]
        row = count_reexpression(c, p, c, p, a, b)[0]
        eligible += row["eligible"]
        success += row["success"]
    return dict(split=split, seed=seed, eligible=eligible, success=success, M2_Bayes=success / eligible)


def factorial_data(data_dir, seed):
    """Histories for all 8 combinations of A in {4,2}, B in {3,2}, C in {3,2}."""
    path = data_dir / f"factorial_s{seed}.npz"
    if path.exists():
        return
    rng = np.random.default_rng(np.random.SeedSequence([SPLIT_SEED_OFFSET["analysis"] + seed, 32]))
    history = []
    for a, b in PAIRS:
        c = min(set(range(4)) - {a, b})
        u = rng.random((64, 17))
        hs = []
        for fa, fb, fc in FLAGS:
            d = np.full(4, 2)
            d[a] = 4 if fa > 0 else 2
            d[b] = 3 if fb > 0 else 2
            d[c] = 3 if fc > 0 else 2
            hs.append(sample_balanced(d, u))
        history.append(np.stack(hs))
    history = np.stack(history)
    common = np.load(data_dir / f"analysis_s{seed}.npz")["common"]
    main = history[:, [AB_INDEX, A_ONLY_INDEX]]
    current, post, _ = oracle_scores(main, common)
    save(path, history=history, common=common, oracle_current=current, oracle_post=post, flags=FLAGS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(DEFAULT_RUNS), help="output root (default: ./runs)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = ap.parse_args()
    data_dir = Path(args.runs) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    for split, seed, n in [("train", 25210000, 16384), ("validation", 25220000, 2048)]:
        path = data_dir / f"{split}.npz"
        if not path.exists():
            save(path, **training_data(seed, n))
            print("wrote", path.name, flush=True)

    rows = []
    for seed in args.seeds:
        for split in SPLITS:
            row = split_data(data_dir, split, seed)
            rows.append(row)
            print(f"Bayes gate  seed {seed:3d}  {split:12s}  M2_Bayes = {row['M2_Bayes']:.4f}", flush=True)
        factorial_data(data_dir, seed)
    passing = {s: sum(r["M2_Bayes"] >= 0.40 for r in rows if r["split"] == s) for s in SPLITS}
    gate = dict(rows=rows, passing_seeds=passing, threshold=0.40,
                pass_all=all(v >= min(4, len(args.seeds)) for v in passing.values()))
    dump(data_dir / "bayes_gate.json", gate)
    print("gate passing seeds per split:", passing, "pass:", gate["pass_all"])


if __name__ == "__main__":
    main()
