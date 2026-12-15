# IEMON: Is Emotion Made of Nodes? Locating the Carriers of Masked Need Tendencies by State Swapping

When one need dominates behaviour, a second, masked need can stay invisible and
reappear once the dominant need is satisfied. We ask where a trained recurrent
network keeps such a masked need: in one node, or in a pattern over several
units or relations. We train small recurrent agents on a synthetic need task,
measure how often the masked need is re-expressed, and then swap parts of the
internal state between matched histories (an activation-patching style
intervention) to see which part carries it. The carrier depends on the
architecture: a pattern over 8-16 of 64 units in a GRU, the edge (relation)
states rather than the node states in a re-entrant network, and a single node,
carried by channel amplitudes rather than phases, in a complex-valued model.

## Paper

Jeongho Chai. "IEMON: Is Emotion Made of Nodes? Locating the Carriers of Masked
Need Tendencies by State Swapping." Korea Software Congress (KSC 2026), KIISE,
undergraduate paper track, poster P7.6-02, Gyeongju, 23 December 2026.

The paper is written in Korean. This README is an English summary of the
method and results, and the code here reproduces its confirmation stage.

## Results

All numbers are means over training seeds 66, 77, 88, 99 and 110 (the
confirmation stage of the paper) unless stated otherwise. "Test / confirmation"
are two independent sets of 768 matched history pairs per seed (12 ordered
need pairs x 64). Re-expression is measured on the set of pairs in which the
exact Bayes filter masks B (picks A on both histories). R is the swap effect
defined in `iemon/metrics.py`: re-expression cases removed by swapping a part,
divided by the cases removed by subtracting the whole B component. A seed
passes when (K1) re-expression is at least max(24 %, 0.6 x the Bayes filter's
rate), (K2) subtracting the B component keeps the current choice and removes
re-expression selectively against three equal-norm controls, and (K3)
subtracting the A component makes the model switch to B at once; a model
passes on at least 4 of 5 seeds.

| Finding | Command | Value reported in the paper | Value from a fresh run of this release |
| --- | --- | --- | --- |
| Exact Bayes filter re-expression, test / confirmation | `prepare_data.py`, `summarize.py` | 48.0 / 49.5 % | 48.02 / 49.53 % |
| Local GRU (no node communication): re-expression; seeds passing K1-K3, test / confirmation | `train.py`, `swap.py`, `summarize.py` | 0.2 / 0.2 %; 0/5, 0/5 | 0.18 / 0.18 %; 0/5, 0/5 |
| GRU: re-expression; seeds passing | same | 33.4 / 34.3 %; 5/5, 5/5 | 33.40 / 34.31 %; 5/5, 5/5 |
| Re-entrant network: re-expression; seeds passing | same | 37.1 / 37.6 %; 5/5, 5/5 | 37.08 / 37.65 %; 5/5, 5/5 |
| Complex-valued model: re-expression; seeds passing | same | 35.4 / 37.4 %; 5/5, 5/5 | 35.44 / 37.41 %; 5/5, 5/5 |
| Message model (no edge state): re-expression; seeds passing; best single node R | same | 18.0 / 17.1 %; 1/5, 1/5; R 0.82-1.04 (5 seeds) | 17.95 / 17.12 %; 1/5, 1/5; R 0.821-1.045 (test split) |
| Removing the B component, test (GRU, re-entrant, complex): current A choice kept; re-expression removed; largest equal-norm control | `swap.py`, `summarize.py` | 100 %; 94.6-99.3 %; 19.1-26.4 % | 100 / 100 / 100 %; 99.12 / 99.29 / 94.62 %; 26.36 / 23.49 / 19.11 % |
| Removing the A component, test: model picks B at once (GRU, re-entrant, complex) | same | 89.2-92.1 % | 91.77 / 92.11 / 89.24 % |
| **Finding 1, GRU**: best single unit R (seed range); first k with top-k R >= 0.8; verdict | same | 0.24 (0.21-0.29); 8 or 16 of 64; unit pattern 5/5 | 0.243 (0.213-0.293); k = 8, 16, 16, 16, 8; unit pattern 5/5 |
| **Finding 2, re-entrant**: swap all node states R; swap all edge states R; verdict | same | 0.04; 1.00; relational state 5/5 | 0.043; 1.000; relational state 5/5 |
| Re-entrant edge blocks: E1 (the two edges between B and B+1) R; random 2 edges R; E3 (2 edges not touching B, B+1) R | same | 1.00; 0.27; 0.03 (exploration-stage checkpoints, seeds 11-55) | 0.992; 0.278; 0.041 (confirmation seeds 66-110, test split; not the same checkpoints) |
| **Finding 3, complex**: amplitude-only swap R (range); phase-only swap R (range); node B R; node B+1 R; verdict | same | 1.00 (0.95-1.05); 0.16 (0.05-0.25); 0.97; 0.26; single node 5/5 | 0.998 (0.951-1.051); 0.156 (0.051-0.255); 0.975; 0.257; single node 5/5, amplitude component 5/5 |
| Complex model: largest output change under global phase rotation (test and confirmation); smallest distance of a learned rotation angle from pi | same | <= 3.3e-7; >= 0.36 rad | 3.28e-7; 0.363 rad |

The fresh run reproduced the per-seed integer counts and pass/fail criteria of
the original run behind the paper (whose raw outputs are not part of this
release) exactly, for all five models and all five seeds, on the same hardware
and software versions (`requirements.txt`). On a different GPU, driver or
library version the counts may differ slightly.

Figures (regenerated by `make_figures.py` from the fresh run):

![Swap effect of node, edge, amplitude and phase swaps in the re-entrant network and the complex-valued model](results/fig_carrier_swaps.png)

Node, edge, amplitude and phase swaps in the re-entrant network and the
complex-valued model. Dots are training seeds.

![GRU swap effect R(k) for the top-k units and for random k-unit subsets](results/fig_gru_unit_ladder.png)

GRU swap effect R(k) for the top-k units ranked by the B component versus
random k-unit subsets.

## Setup

Python 3.13 with the packages in `requirements.txt`. A CUDA GPU is strongly
recommended; the code falls back to the CPU, which is much slower.

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # on Windows: .venv\Scripts\pip
```

Install the PyTorch build that matches your CUDA driver (the fresh run used the
CUDA 13.0 build of torch 2.14.1).

## Reproduce

Run from the repository root. All intermediate outputs (data, checkpoints, raw
swap results) go to `runs/`; the summary tables and figures go to `results/`.

```
python -X utf8 prepare_data.py     # data + exact Bayes filter gate        (~10 s)
python -X utf8 train.py --jobs 4   # 5 models x 5 seeds, 40 epochs each
python -X utf8 swap.py             # carrier selection, removal and swaps
python -X utf8 summarize.py        # results/model_summary.csv, edge_blocks.csv, per_seed.json
python -X utf8 make_figures.py     # results/*.png
```

Single-process training time per seed on one RTX 5090: about 6 s (gru,
local_gru), 100 s (message), 150 s (reentrant) and 230 s (phase_learn).
`--jobs N` trains N runs in parallel processes; small recurrent models share a
GPU poorly, so expect well below N-fold speed-up. The fresh run in `results/`
took about 26 minutes of wall time in total (training with `--jobs 10`, then
one `swap.py` process per model). Every script accepts
`--models` and `--seeds`, for example a one-minute check of a single seed:

```
python -X utf8 prepare_data.py --seeds 66
python -X utf8 train.py --models gru --seeds 66
python -X utf8 swap.py --models gru --seeds 66
python -X utf8 summarize.py
```

All random streams are seeded (training: 25,200,000 + seed; histories:
32,100,000 / 32,200,000 / 32,300,000 + seed for analysis / test /
confirmation; controls: 32,400,000 + seed), and deterministic CUDA kernels are
enforced in `iemon/common.py`.

## Repository layout

```
prepare_data.py      step 1: training data, matched histories, exact Bayes filter gate
train.py             step 2: training of the five models
swap.py              step 3: carrier selection (analysis split) and state swapping / removal (test, confirmation)
summarize.py         step 4: per-seed criteria and carrier verdicts -> results/
make_figures.py      step 5: the two figures
iemon/
  common.py          numerical settings, seeds, constants
  environment.py     need environment, training data, matched histories, exact Bayes filter, re-expression count
  models.py          GRU / local GRU, re-entrant and message graph models, complex-valued phase model
  policy.py          frozen policy with access to its hidden state; the swap operation
  metrics.py         criteria K1-K3, swap effect R and carrier verdicts
results/             summary numbers and figures of the fresh run
```

## Limitations

- Synthetic task. Needs, events and treatments are a designed finite model;
  nothing here is evidence that emotions arise in these networks, and the
  study makes no claim about biological circuits.
- Five training seeds per model and one fixed training recipe. The failures
  of the local GRU and the message model are results for this recipe, not
  proofs that these architectures cannot show re-expression (the local GRU
  still combines nodes non-linearly in its readout).
- The exact Bayes filter shows the same masking and re-expression behaviour,
  so no state beyond optimal inference is claimed.
- The confirmation criteria were fixed after the exploration stage had been
  seen, which is weaker than an independent pre-registered test; the
  conclusions held on new training seeds and on a separate confirmation sample.
- Training targets come from the simulator, and the diagnostic histories are
  count-matched samples, not histories generated by the agents' own actions.
  "Masked" means the same best choice, not identical output scores.
- A swap shows that a part is sufficient to remove re-expression, not that it
  is the only place the information is stored, and a swapped state may lie
  outside the distribution of natural states. The B component removal is a
  mean factorial direction, not removal of all information about B.
- In the complex-valued model an amplitude-only swap also changes the
  representative node phase, so amplitude and phase are not fully separated.
- The GRU result refers to the coordinate axes of its hidden units; a
  distributed-alignment search could find a lower-dimensional carrier.
- Not included in this release: the exploration stage of the paper (seven
  models on seeds 11-55 with an earlier, different criterion set), the two
  models built on a fruit-fly mushroom-body connectome (they need third-party
  connectome data), and the output-only edge-memory model. Their numbers in
  the paper cannot be reproduced with this code.
- Edge-block resolution (E1-E4) was reported in the paper for the
  exploration-stage re-entrant checkpoints (seeds 11-55); this release runs
  the same edge-block swaps on the confirmation seeds, which is a different set
  of checkpoints and histories.

## Citation

```bibtex
@inproceedings{chai2026iemon,
  author    = {Chai, Jeongho},
  title     = {{IEMON}: Is Emotion Made of Nodes? Locating the Carriers of Masked Need Tendencies by State Swapping},
  booktitle = {Korea Software Congress (KSC 2026)},
  organization = {KIISE},
  address   = {Gyeongju, Korea},
  month     = dec,
  year      = {2026},
  note      = {Undergraduate paper track, poster P7.6-02. In Korean}
}
```

## License

MIT. See `LICENSE`.
