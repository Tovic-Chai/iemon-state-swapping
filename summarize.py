"""Step 4: aggregate the swap evaluations into the result tables.

Reads <runs>/swap/*/{test,confirmation}.npz and <runs>/data/bayes_gate.json.
Writes (default ./results):
  per_seed.json        every per-seed record (integer counts, R values, verdicts)
  model_summary.csv    per model and split: re-expression, criteria, removal and swap effects
  edge_blocks.csv      re-entrant network: edge-block swaps E1..E4 (mean over seeds)
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from iemon.common import DEFAULT_RUNS, MODELS, REPO, dump
from iemon.metrics import CONTROLS, aggregate


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def span(values):
    values = [v for v in values if v is not None]
    return (float(min(values)), float(max(values))) if values else (None, None)


def fmt(x, digits=3):
    return "" if x is None else f"{x:.{digits}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(DEFAULT_RUNS))
    ap.add_argument("--out", default=str(REPO / "results"))
    args = ap.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    records = []
    for path in sorted((runs / "swap").glob("*/*.npz")):
        if path.stem in ("test", "confirmation"):
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
            with np.load(path) as z:
                records.append(aggregate(z, meta))
    gate = json.loads((runs / "data" / "bayes_gate.json").read_text(encoding="utf8"))
    dump(out / "per_seed.json", dict(bayes_gate=gate, records=records))

    rows = []
    for split in ("test", "confirmation"):
        for name in MODELS:
            rr = sorted([r for r in records if r["name"] == name and r["split"] == split], key=lambda r: r["seed"])
            if not rr:
                continue
            m2 = [r["delays"][0]["M2"] for r in rr]
            rem = lambda label, key: mean([r["removals"][label][key] for r in rr])
            sw = lambda label: [r["swaps"][label]["R"] for r in rr if label in r["swaps"]]
            row = dict(model=name, split=split, seeds=" ".join(str(r["seed"]) for r in rr),
                       M2_mean_pct=fmt(100 * np.mean(m2), 2),
                       M2_sd_pct=fmt(100 * np.std(m2, ddof=1), 2) if len(m2) > 1 else "",
                       M2_Bayes_mean_pct=fmt(100 * np.mean([r["delays"][0]["M2_Bayes"] for r in rr]), 2),
                       K1=sum(r["K1"] for r in rr), K2=sum(r["K2"] for r in rr), K3=sum(r["K3"] for r in rr),
                       pass_all=f"{sum(r['pass_all'] for r in rr)}/{len(rr)}",
                       carrier=" ".join(f"{k}:{v}" for k, v in Counter(r["carrier"] for r in rr).items()),
                       k80=" ".join(str(r["k80"]) for r in rr),
                       removeB_A_keep_pct=fmt(100 * rem("remove_B", "A_keep"), 2) if rem("remove_B", "A_keep") is not None else "",
                       removeB_reduction_pct=fmt(100 * rem("remove_B", "reduction"), 2) if rem("remove_B", "reduction") is not None else "",
                       max_control_reduction_pct=fmt(100 * max(rem(c, "reduction") or 0 for c in CONTROLS), 2),
                       removeA_immediate_B_pct=fmt(100 * rem("remove_A", "immediate_B"), 2) if rem("remove_A", "immediate_B") is not None else "",
                       M2_delay_0_4_8_12_pct=" ".join(fmt(100 * np.mean([r["delays"][d]["M2"] for r in rr]), 2) for d in range(4)),
                       R_best_single_mean=fmt(mean(sw("best_single"))),
                       R_best_single_min=fmt(span(sw("best_single"))[0]),
                       R_best_single_max=fmt(span(sw("best_single"))[1]))
            for label in ["node_B", "node_nextB", "all_nodes", "edges"]:
                row[f"R_{label}_mean"] = fmt(mean(sw(label)))
            if name == "phase_learn":
                ph = lambda label: [r["phase"]["swaps"][label]["R"] for r in rr]
                for label in ["T1_amplitude", "T2_phase", "T3_B", "T4_nextB"]:
                    lo, hi = span(ph(label))
                    row[f"R_{label}_mean"] = fmt(mean(ph(label)))
                    row[f"R_{label}_range"] = f"{fmt(lo)}-{fmt(hi)}"
                row["phase_carrier"] = " ".join(f"{k}:{v}" for k, v in Counter(r["phase"]["carrier"] for r in rr).items())
                row["T0_max_output_change"] = f"{max(r['phase']['T0_global_rotation_max_output_change'] for r in rr):.3e}"
                row["min_distance_omega_to_pi_rad"] = fmt(min(min(r["phase"]["distance_to_pi"]) for r in rr))
            rows.append(row)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model_summary.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    edge_rows = []
    for split in ("test", "confirmation"):
        rr = [r for r in records if r["name"] == "reentrant" and r["split"] == split and "edge_blocks" in r]
        for e in ["E1", "E2", "E3", "E4"]:
            if rr:
                edge_rows.append(dict(split=split, block=e, seeds=len(rr),
                                      R_mean=fmt(mean([r["edge_blocks"][e]["R"] for r in rr])),
                                      R_random_same_size_mean=fmt(mean([r["edge_blocks"][e]["R_random_mean"] for r in rr]))))
    if edge_rows:
        with open(out / "edge_blocks.csv", "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(edge_rows[0]))
            w.writeheader()
            w.writerows(edge_rows)

    for row in rows:
        print(f"{row['split']:12s} {row['model']:12s} M2 {row['M2_mean_pct']:>6s} +- {row['M2_sd_pct']:>5s}  "
              f"Bayes {row['M2_Bayes_mean_pct']}  pass {row['pass_all']}  carrier {row['carrier']}  k80 {row['k80']}")


if __name__ == "__main__":
    main()
