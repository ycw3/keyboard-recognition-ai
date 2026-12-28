"""Work out which click is which key, given only a recording and the text that was typed.

Matching clicks to letters in order does not work: one missed key or stray click shifts
everything after it. Instead this uses the method speech recognizers use to line up audio
with a transcript (a hidden Markov model trained by expectation-maximization). It starts
from a rough guess, learns what each key sounds like, uses that to improve the matching,
and repeats. Each step it may treat a click as "not a key" or a character as "not heard".
"""
import numpy as np

MAX_SKIP = 3       # most characters in a row that may go unheard between two clicks
SKIP_COST = np.log([0.96, 0.03, 0.007, 0.003])
ROUNDS = 25


def _logsum(a):
    top = a.max(axis=0)
    safe = np.where(np.isfinite(top), top, 0)
    with np.errstate(divide="ignore"):
        return np.where(np.isfinite(top), safe + np.log(np.exp(a - safe).sum(axis=0)), -np.inf)


def _shift(v, by):
    """Move the last axis right (by > 0) or left (by < 0), filling with -inf."""
    out = np.full_like(v, -np.inf)
    if by > 0:
        out[..., by:] = v[..., :-by]
    else:
        out[..., :by] = v[..., -by:]
    return out


def match(feats, context, strength, keys):
    """Return an array [click, character] of how likely each pairing is."""
    n, m = len(feats), len(keys)
    names, key_id = np.unique(keys, return_inverse=True)
    K = len(names)

    # Compress each click to a few numbers (PCA), plus how sharp it was and
    # how it relates to the click before.
    F = (feats - feats.mean(axis=0)) / (feats.std(axis=0) + 1e-3)
    U, s, _ = np.linalg.svd(F, full_matrices=False)
    d = max(min(40, n // 4), 1)
    loud = np.log(strength)
    Z = np.column_stack([U[:, :d] * s[:d] / (U[:, 0] * s[0]).std(),
                         (loud - loud.mean()) / (loud.std() + 1e-9),
                         (context - context.mean(axis=0)) / (context.std(axis=0) + 1e-9)])

    # First guess: the sharpest clicks are the key presses, in order, give or take several.
    press = np.zeros(n)
    press[np.argsort(-strength)[:m]] = 1
    where = np.cumsum(press) * m / press.sum() - 1
    G = np.exp(-0.5 * ((np.arange(m) - where[:, None]) / 6) ** 2) + 1e-12
    G *= (0.8 * press + 0.1)[:, None] / G.sum(axis=1, keepdims=True)

    for step in range(ROUNDS):
        # Learn: average sound of each key, and of non-key clicks (last column).
        R = np.zeros((n, K + 1))
        np.add.at(R.T, key_id, G.T)
        R[:, K] = np.maximum(1 - G.sum(axis=1), 0)
        weight = R.sum(axis=0)
        typical = R[:, :K].sum(axis=1) @ Z / weight[:K].sum()
        mean = (R.T @ Z + 2 * typical) / (weight[:, None] + 2)
        dist2 = (Z[:, None] - mean) ** 2
        var = (R[:, :, None] * dist2).sum(axis=(0, 1)) / n + 1e-3
        # Trust the sound only a little at first, fully by the later rounds.
        like = -0.5 * (dist2 / var).sum(axis=2) * min(1, 0.15 + 0.85 * step / (0.6 * ROUNDS))

        # Match: consider every way to line up clicks and characters (forward-backward).
        p_none = np.clip(weight[K] / n, 0.02, 0.9)
        none = like[:, K] + np.log(p_none)
        hit = np.column_stack([np.full(n, -np.inf), like[:, key_id] + np.log(1 - p_none)])
        fwd = np.full((n + 1, m + 1), -np.inf)
        fwd[0, 0] = 0
        for i in range(n):
            fwd[i + 1] = _logsum(np.stack([fwd[i] + none[i]] + [
                _shift(fwd[i], j + 1) + SKIP_COST[j] + hit[i] for j in range(MAX_SKIP + 1)]))
        bwd = np.full((n + 1, m + 1), -np.inf)
        bwd[n] = -1.5 * (m - np.arange(m + 1))          # characters left over at the end
        for i in range(n - 1, -1, -1):
            bwd[i] = _logsum(np.stack([bwd[i + 1] + none[i]] + [
                _shift(bwd[i + 1] + hit[i], -(j + 1)) + SKIP_COST[j]
                for j in range(MAX_SKIP + 1)]))
        G = np.exp(_logsum(np.stack([_shift(fwd[:-1], j + 1) + SKIP_COST[j]
                                     for j in range(MAX_SKIP + 1)]))
                   + hit + bwd[1:] - bwd[0, 0])[:, 1:]
    return G
