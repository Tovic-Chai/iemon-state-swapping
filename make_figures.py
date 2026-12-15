"""Step 5 (optional): draw the two result figures from results/per_seed.json.

  results/fig_gru_unit_ladder.png   GRU: swap effect R(k) of the top-k B-ranked units vs
                                    20 random k-unit subsets (test split, one line per seed).
  results/fig_carrier_swaps.png     Re-entrant network and complex model: swap effect R of
                                    node, edge, amplitude and phase swaps (test split).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from iemon.common import REPO


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--split", default="test", choices=["test", "confirmation"])
    args = ap.parse_args()
    res = Path(args.results)
    records = json.loads((res / "per_seed.json").read_text(encoding="utf8"))["records"]
    pick = lambda name: sorted([r for r in records if r["name"] == name and r["split"] == args.split], key=lambda r: r["seed"])

    gru = pick("gru")
    if gru:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for r in gru:
            ks = [x["k"] for x in r["ladder"]]
            ax.plot(ks, [x["R_top"] for x in r["ladder"]], "o-", color="tab:blue", alpha=0.7, lw=1.2, ms=3)
            ax.plot(ks, [x["R_random_mean"] for x in r["ladder"]], "s--", color="tab:gray", alpha=0.6, lw=1, ms=3)
        ax.plot([], [], "o-", color="tab:blue", label="top-k units by B component")
        ax.plot([], [], "s--", color="tab:gray", label="random k units (mean of 20)")
        ax.axhline(0.8, color="k", lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("number of swapped GRU units k (of 64)")
        ax.set_ylabel("swap effect R(k)")
        ax.set_title(f"GRU, {len(gru)} seeds ({args.split} split)", fontsize=10)
        ax.legend(fontsize=7, loc="lower right", frameon=False)
        fig.tight_layout()
        fig.savefig(res / "fig_gru_unit_ladder.png", dpi=150)
        plt.close(fig)

    bars = []
    for r in pick("reentrant"):
        for label, key in [("node B", "node_B"), ("all node states", "all_nodes"), ("all edge states", "edges")]:
            bars.append(("re-entrant", label, r["swaps"][key]["R"]))
        for label, key in [("edge block B<->B+1 (E1)", "E1"), ("2 edges not touching B, B+1 (E3)", "E3")]:
            if "edge_blocks" in r:
                bars.append(("re-entrant", label, r["edge_blocks"][key]["R"]))
    for r in pick("phase_learn"):
        for label, key in [("amplitudes only", "T1_amplitude"), ("phases only", "T2_phase"),
                           ("node B", "T3_B"), ("node B+1", "T4_nextB")]:
            bars.append(("complex", label, r["phase"]["swaps"][key]["R"]))
    if bars:
        groups = list(dict.fromkeys((g, l) for g, l, _ in bars))
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        for i, (g, l) in enumerate(groups):
            vals = [v for gg, ll, v in bars if (gg, ll) == (g, l) and v is not None]
            color = "tab:orange" if g == "re-entrant" else "tab:purple"
            ax.bar(i, np.mean(vals), color=color, alpha=0.75)
            ax.plot(np.full(len(vals), i) + np.linspace(-0.15, 0.15, len(vals)), vals, "k.", ms=3)
        ax.set_xticks(range(len(groups)), [f"{g}\n{l}" for g, l in groups], rotation=45, ha="right", fontsize=7)
        ax.axhline(0.8, color="k", lw=0.8, ls=":")
        ax.set_ylabel("swap effect R")
        ax.set_title(f"Which part carries the masked need ({args.split} split)", fontsize=10)
        fig.tight_layout()
        fig.savefig(res / "fig_carrier_swaps.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
