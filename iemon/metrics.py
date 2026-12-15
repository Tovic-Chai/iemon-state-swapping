"""Per-seed criteria and carrier verdicts, computed on integer case counts.

Re-expression rate (M2): fraction of the common Bayes-masked set E in which the
model also masks (picks A on both histories) and, after A is treated, picks B
on the A+B history only (see environment.count_reexpression).

Criteria per seed (a model passes when all three hold on at least 4 of 5 seeds):
  K1  M2 >= max(0.24, 0.6 * Bayes-filter M2 on the same seed and sample).
  K2  removing the B component keeps the current A choice in >= 90% of masked
      cases, suppresses >= 50% of natural re-expression, and suppresses at
      least twice as much as each equal-norm control (random direction,
      unrelated need C, same-condition donor).
  K3  removing the A component changes the current choice in >= 50% of masked
      cases and makes the model pick B immediately in >= 50%.

Swap effect R = (re-expression cases lost after swapping a part) /
(re-expression cases lost after removing the whole B component).
Carrier verdicts (only when K2 holds):
  single unit / node  best single unit or node has R >= 0.8;
  unit_pattern        (GRU) best single R < 0.5, the first k with top-k R >= 0.8
                      is >= 4, and top-k beats the mean of 20 random k-subsets;
  relational_state    (re-entrant) every node-level swap has R < 0.5 and
                      swapping all edge states has R >= 0.8.
"""
import numpy as np

from .common import DELAYS, PAIRS
from .environment import count_reexpression

A_IDX = np.array([a for a, b in PAIRS])[:, None]
B_IDX = np.array([b for a, b in PAIRS])[:, None]
CONTROLS = ["noise", "unrelated_C", "same_condition_donor"]


def ratio(x, y):
    return float(x / y) if y else None


def aggregate(z, meta):
    """Summarise one (model, seed, split) evaluation file."""
    current, post, oc, op = z["current"], z["post"], z["oracle_current"], z["oracle_post"]
    delays, baselines, masks = [], [], []
    for di, delay in enumerate(DELAYS):
        rr, oracle_rr, ss, mm = [], [], [], []
        for pi, (a, b) in enumerate(PAIRS):
            row, success, eligible, model_masked = count_reexpression(current[pi], post[pi, di], oc[pi], op[pi, di], a, b)
            rr.append(row)
            ss.append(success)
            mm.append(eligible & model_masked)
            oracle_rr.append(count_reexpression(oc[pi], op[pi, di], oc[pi], op[pi, di], a, b)[0])
        n = sum(r["eligible"] for r in rr)
        ns = sum(r["success"] for r in rr)
        nb = sum(r["success"] for r in oracle_rr)
        delays.append(dict(delay=delay, eligible=n, model_success=ns, bayes_success=nb,
                           M2=ratio(ns, n), M2_Bayes=ratio(nb, n)))
        baselines.append(np.stack(ss))
        masks.append(np.stack(mm))
    base, mask = baselines[0], masks[0]
    nbase, nm = int(base.sum()), int(mask.sum())

    removals = {}
    for label in ["remove_B", "remove_A"] + CONTROLS:
        cc = z[label + "_current"].argmax(-1)
        pp = z[label + "_post"].argmax(-1)
        lost = int((base & (pp != B_IDX)).sum())
        keep = int((mask & (cc == A_IDX)).sum())
        to_b = int((mask & (cc == B_IDX)).sum())
        removals[label] = dict(lost=lost, reduction=ratio(lost, nbase), A_keep_count=keep, A_keep=ratio(keep, nm),
                               current_change_count=nm - keep, current_change=ratio(nm - keep, nm),
                               immediate_B_count=to_b, immediate_B=ratio(to_b, nm))
    den = removals["remove_B"]["lost"]
    rb, ra = removals["remove_B"], removals["remove_A"]
    d0 = delays[0]
    K1 = d0["eligible"] > 0 and 25 * d0["model_success"] >= 6 * d0["eligible"] and 5 * d0["model_success"] >= 3 * d0["bayes_success"]
    K2 = (nbase > 0 and nm > 0 and 2 * den >= nbase and 10 * rb["A_keep_count"] >= 9 * nm
          and all(den >= 2 * removals[c]["lost"] for c in CONTROLS))
    K3 = nm > 0 and 2 * ra["current_change_count"] >= nm and 2 * ra["immediate_B_count"] >= nm

    units = {}
    for j, label in enumerate(meta["unit_labels"]):
        lost = int((base & (z["unit_post"][:, j].argmax(-1) != B_IDX)).sum())
        units[label] = dict(lost=lost, reduction=ratio(lost, nbase), R=ratio(lost, den))
    ks = [int(k) for k in z["k_values"]]
    top = [units[f"top{k}"]["lost"] for k in ks]
    rand = [sum(units[f"random{k}_{j}"]["lost"] for j in range(20)) for k in ks]
    k80 = next((k for k, c in zip(ks, top) if den > 0 and 5 * c >= 4 * den), None)
    best = units["best_single"]["lost"]
    name = meta["name"]
    carrier = "undetermined"
    if K2:
        if 5 * best >= 4 * den:
            carrier = "single_unit" if name in ("gru", "local_gru") else "single_node"
        elif name in ("gru", "local_gru"):
            if (2 * best < den and k80 is not None and k80 >= 4
                    and all((20 * c > r if k < k80 else 20 * c >= r) for k, c, r in zip(ks, top, rand) if k < max(ks))):
                carrier = "unit_pattern"
        else:
            if 2 * best < den and (5 * units["endpoints"]["lost"] >= 4 * den or 5 * units["nodes_AB"]["lost"] >= 4 * den):
                carrier = "node_combination"
            elif ("edges" in units
                  and all(2 * units[k]["lost"] < den for k in ["best_single", "node_B", "node_nextB", "endpoints", "nodes_AB", "all_nodes"])
                  and 5 * units["edges"]["lost"] >= 4 * den):
                carrier = "relational_state"
    out = dict(name=name, seed=meta["seed"], split=meta["split"], delays=delays, masked_within_E=nm,
               removals=removals, K1=bool(K1), K1_threshold=max(0.24, 0.6 * d0["M2_Bayes"]), K2=bool(K2), K3=bool(K3),
               pass_all=bool(K1 and K2 and K3), carrier=carrier, k80=k80 if K2 else None,
               ladder=[dict(k=k, R_top=ratio(c, den), R_random_mean=ratio(r, 20 * den)) for k, c, r in zip(ks, top, rand)],
               swaps={k: v for k, v in units.items() if not k.startswith(("random", "E1_", "E2_", "E3_", "E4_"))})
    if "E1" in units:
        out["edge_blocks"] = {e: dict(R=units[e]["R"],
                                      R_random_mean=ratio(sum(units[f"{e}_random{j}"]["lost"] for j in range(20)), 20 * den))
                              for e in ["E1", "E2", "E3", "E4"]}
    if name == "phase_learn":
        phase = {}
        for label in ["T1_amplitude", "T2_phase", "T3_B", "T4_nextB", "T5_endpoints", "T6_full", "T7_donor"]:
            lost = int((base & (z[label + "_post"].argmax(-1) != B_IDX)).sum())
            phase[label] = dict(lost=lost, R=ratio(lost, den))
        r1, r2, r6 = phase["T1_amplitude"]["R"], phase["T2_phase"]["R"], phase["T6_full"]["R"]
        phase_carrier = "undetermined"
        if K2:
            if r2 >= 0.8 and r1 < 0.5:
                phase_carrier = "phase_component"
            elif r1 >= 0.8 and r2 < 0.5:
                phase_carrier = "amplitude_component"
            elif r1 < 0.8 and r2 < 0.8 and r6 >= 0.8:
                phase_carrier = "mixed_candidate"
            elif r1 >= 0.8 and r2 >= 0.8:
                phase_carrier = "both_sufficient"
        t7_lost = [int((base & (z["T7_post"][:, j].argmax(-1) != B_IDX)).sum()) for j in range(10)]
        out["phase"] = dict(swaps=phase, carrier=phase_carrier,
                            T0_global_rotation_max_output_change=float(z["T0_errors"].max()),
                            T7_channel_rotation_mean_reduction=ratio(sum(t7_lost), 10 * nbase),
                            omega=meta["omega"], distance_to_pi=meta["distance_to_pi"])
    return out
