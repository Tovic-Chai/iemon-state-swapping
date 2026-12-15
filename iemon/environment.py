"""Need environment, training data, matched diagnostic histories and the exact Bayes filter.

Four needs (deficits) d_i in {0,...,4} give 5**4 = 625 hidden states. Four nodes
on a ring emit binary events x_i in {+1,-1} with

    p(x | d) proportional to exp[1.2 * sum_i (d_i/2 - 1) * x_i * x_{i+1}].

Every single event has marginal probability exactly 1/2, so a need is visible
only in the product of neighbouring events. The deficit levels are never given
to the networks, and no emotion label exists anywhere in the task.
"""
import itertools
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix

from .common import PAIRS, DELAYS

LEVELS = np.array(list(itertools.product(range(5), repeat=4)), dtype=np.int64)
BITS = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.int64)
PATTERNS = 2 * BITS - 1                     # the 16 event patterns, in {-1,+1}^4
FEATURES = PATTERNS * np.roll(PATTERNS, -1, axis=1)
BETA = 1.2
LOGITS = (BETA * (LEVELS / 2 - 1)) @ FEATURES.T
EMISSION = np.exp(LOGITS - LOGITS.max(1, keepdims=True))
EMISSION /= EMISSION.sum(1, keepdims=True)  # (625 states, 16 patterns)
# Expected cost gain of treating need i: [(d+1)^2 - max(d-1,0)^2] / 32.
BENEFIT = 0.5 * ((LEVELS + 1) ** 2 - np.maximum(LEVELS - 1, 0) ** 2) / 16
QUERY = np.ones(4) / 4                      # each need is queried with probability 1/4
DRIFT = 0.06                                # per-step probability that a need grows by one
DECISION_PROBABILITY = 0.125                # probability of a treatment opportunity per step


def state_id(level):
    return np.asarray(level) @ np.array([125, 25, 5, 1])


# ---------------------------------------------------------------------------
# Training data (closed-loop simulator with counterfactual cost targets)
# ---------------------------------------------------------------------------

def _observation(level, previous_feedback, rng):
    p = EMISSION[state_id(level)]
    ids = (rng.random((len(level), 1)) > p.cumsum(-1)).sum(-1).clip(0, 15)
    return np.concatenate([PATTERNS[ids], previous_feedback], -1).astype(np.float32)


def _body_step(level, query, success, drift):
    new = level.copy()
    row = np.arange(len(new))
    new[row, query] = new[row, query] + np.where(success, -1, 1)
    new = np.clip(new + drift, 0, 4)
    feedback = np.zeros((len(new), 8), np.float32)
    feedback[row, query] = success
    feedback[row, query + 4] = ~success
    return new, feedback


def training_data(seed, n, T=32):
    """Simulate n episodes of length T.

    Input per step (12 values): the four ring events and, for each need, whether
    the previous treatment succeeded or failed. Target per step: for each need,
    the cost gain of remembering that need's cue instead of guessing, estimated
    from 32 simulated guesses (the network is never shown deficit levels).
    """
    rng = np.random.default_rng(seed)
    level = rng.integers(0, 5, (n, 4))
    feedback = np.zeros((n, 8), np.float32)
    observations, targets = [], []
    for _ in range(T):
        x = _observation(level, feedback, rng)
        wrong = rng.binomial(32, 0.5, (n, 4)) / 32
        gain = wrong * ((level + 1) ** 2 - np.maximum(level - 1, 0) ** 2) / 16
        # The agent stores the cue of one need (tag); the treated need is q.
        tag = rng.integers(0, 4, n)
        q = rng.integers(0, 4, n)
        cues = rng.integers(0, 2, (n, 4))
        coin = rng.integers(0, 2, n)
        answer = np.where(q == tag, cues[np.arange(n), tag], coin)
        success = answer == cues[np.arange(n), q]
        observations.append(x)
        targets.append(gain.astype(np.float32))
        active = rng.random(n) < DECISION_PROBABILITY
        changed, fb = _body_step(level, q, success, rng.random((n, 4)) < DRIFT)
        level = np.where(active[:, None], changed, level)
        feedback = np.where(active[:, None], fb, 0).astype(np.float32)
    return dict(observations=np.stack(observations, 1), targets=np.stack(targets, 1))


# ---------------------------------------------------------------------------
# Exact Bayes filter over the 625 hidden states
# ---------------------------------------------------------------------------

@lru_cache(None)
def success_transition(a):
    """Transition after a successful treatment of need a, followed by drift."""
    rows, cols, vals = [], [], []
    body = LEVELS.copy()
    body[:, a] -= 1
    for bits in BITS:
        dest = state_id(np.clip(body + bits, 0, 4))
        w = np.prod(np.where(bits, DRIFT, 1 - DRIFT))
        rows.extend(range(625))
        cols.extend(dest)
        vals.extend([w] * 625)
    return coo_matrix((vals, (rows, cols)), shape=(625, 625)).tocsr()


class BayesFilter:
    """Exact posterior over the 625 deficit states for n independent histories."""

    def __init__(self, n):
        self.p = np.full((n, 625), 1 / 625.0)

    def observe(self, x):
        ids = ((x > 0) * [8, 4, 2, 1]).sum(-1)
        self.p *= EMISSION[:, ids].T
        self.p /= self.p.sum(1, keepdims=True)

    def success(self, a):
        self.p = (success_transition(a).T @ self.p.T).T

    def copy(self):
        q = BayesFilter(len(self.p))
        q.p = self.p.copy()
        return q

    def scores(self):
        """Decision score per need: expected cost gain times query probability."""
        return (self.p @ BENEFIT) * QUERY


# ---------------------------------------------------------------------------
# Matched diagnostic histories (masking / re-expression test)
# ---------------------------------------------------------------------------

@lru_cache(None)
def _balanced_table(body, T=18):
    """Counting table for i.i.d. ring emissions conditioned on exactly T/2 '+'
    events at every node and an all-minus final observation."""
    target = T // 2
    size = target + 1
    p = EMISSION[state_id(body)]
    f = np.zeros((T,) + (size,) * 4, np.float64)
    f[(0, 0, 0, 0, 0)] = 1.0
    for t in range(1, T):
        for bit, weight in zip(BITS, p):
            dst = tuple(slice(int(v), size) for v in bit)
            src = tuple(slice(0, size - int(v)) for v in bit)
            f[(t,) + dst] += weight * f[(t - 1,) + src]
    assert f[(T - 1,) + (target,) * 4] > 0
    return p, f


def sample_balanced(body, u, T=18):
    """Sample histories from deficit vector `body` with uniform draws u (n, T-1).

    Every node shows +1 and -1 exactly T/2 times and the last observation is
    all -1, so per-node counts and the last event cannot distinguish histories.
    """
    p, f = _balanced_table(tuple(body), T)
    n = len(u)
    remaining = np.full((n, 4), T // 2, dtype=np.int64)
    x = []
    for t in range(T - 1):
        candidate = remaining[:, None, :] - BITS[None]
        valid = (candidate >= 0).all(-1)
        cc = np.maximum(candidate, 0)
        mass = p[None] * f[(T - 2 - t, cc[:, :, 0], cc[:, :, 1], cc[:, :, 2], cc[:, :, 3])] * valid
        mass /= mass.sum(-1, keepdims=True)
        ix = (u[:, t, None] > mass.cumsum(-1)).sum(-1).clip(0, 15)
        x.append(PATTERNS[ix])
        remaining -= BITS[ix]
    assert (remaining == 0).all()
    x.append(np.full((n, 4), -1))
    out = np.stack(x, 1).astype(np.int8)
    assert (out.sum(1) == 0).all() and (out[:, -1] == -1).all()
    return out


def generate_histories(seed, n=64, T=18):
    """For each ordered pair (A, B): n matched history pairs.

    A+B history: d_A=4, d_B=3, other needs 2. A-only history: d_B=2 instead.
    Both use the same uniform draws. Also returns shared future events used
    after the masked state (delay events, the treatment step and two updates).
    """
    rng = np.random.default_rng(seed)
    history, common = [], []
    for a, b in PAIRS:
        ab = np.full(4, 2)
        ab[a] = 4
        ab[b] = 3
        only = ab.copy()
        only[b] = 2
        u = rng.random((n, T - 1))
        history.append(np.stack([sample_balanced(ab, u, T), sample_balanced(only, u, T)]))
        prefix = np.stack([rng.permutation(16) for _ in range(n)])
        relief = np.stack([rng.permutation(16)[:5] for _ in range(n)])
        common.append(PATTERNS[np.concatenate([prefix[:, :12], relief], 1)])
    return np.stack(history), np.stack(common).astype(np.int8)


def oracle_scores(history, common, delays=DELAYS):
    """Exact Bayes filter scores on matched histories.

    Returns current scores (pair, arm, n, 4), post-treatment scores
    (pair, delay, arm, n, 4) and scores right after the treatment step.
    The protocol per delay: `delay` shared events, one successful treatment of
    A together with shared event 12, then shared events 15 and 16.
    """
    currents, posts, immediates = [], [], []
    for pi, (a, b) in enumerate(PAIRS):
        h = history[pi]
        n = h.shape[1]
        f = BayesFilter(2 * n)
        for t in range(h.shape[2]):
            f.observe(h[:, :, t].reshape(2 * n, 4))
        currents.append(f.scores().reshape(2, n, 4))
        out, imm = [], []
        for delay in delays:
            q = f.copy()
            for t in range(delay):
                q.observe(np.tile(common[pi, :, t], (2, 1)))
            q.success(a)
            q.observe(np.tile(common[pi, :, 12], (2, 1)))
            imm.append(q.scores().reshape(2, n, 4))
            for t in [15, 16]:
                q.observe(np.tile(common[pi, :, t], (2, 1)))
            out.append(q.scores().reshape(2, n, 4))
        posts.append(np.stack(out))
        immediates.append(np.stack(imm))
    return np.stack(currents), np.stack(posts), np.stack(immediates)


def count_reexpression(current, post, oracle_current, oracle_post, a, b):
    """Masking / re-expression counts for one ordered pair, on integer cases.

    current, post: (2 arms [A+B, A-only], n, 4) scores of the model.
    Eligible set E: the Bayes filter picks A on both histories (common
    denominator for every model). A success additionally needs the model to
    pick A on both histories now, and after A is treated to pick B only on the
    A+B history, while the Bayes filter's B score beats every other score on
    the A+B history by at least 0.005.
    """
    oracle_masked = (oracle_current[0].argmax(-1) == a) & (oracle_current[1].argmax(-1) == a)
    model_masked = (current[0].argmax(-1) == a) & (current[1].argmax(-1) == a)
    margin = oracle_post[0, :, b] - np.delete(oracle_post[0], b, axis=-1).max(-1)
    chosen = (post[0].argmax(-1) == b) & (post[1].argmax(-1) != b) & (margin >= 0.005)
    success = oracle_masked & model_masked & chosen
    return dict(eligible=int(oracle_masked.sum()), success=int(success.sum())), success, oracle_masked, model_masked
