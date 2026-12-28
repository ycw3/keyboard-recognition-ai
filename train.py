"""Learn what each key sounds like, and measure how well it works.

    python train.py                         # everything in data/
    python train.py --key-files DIR         # a folder of a.wav, b.wav, ... (one key each)

data/ can hold recordings with the text that was typed in them, as pairs with the same
name (desk1.mp4 + desk1.txt), and sessions made by collect.py.
"""
import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import dsp
from align import match

NAMES = {" ": "space", "\n": "enter", "\t": "tab"}
NONE = "<none>"    # clicks that were not a key press: releases, bumps, chair creaks


def align(x, events):
    """Match logged key presses to clicks in the audio.

    The microphone lags the keyboard by some constant, unknown delay. Find the delay
    that lines up best, then take the click nearest each press.
    Returns [(sample position, key)], number of presses with no click found.
    """
    times = np.array([t for _, t in events])
    onsets, _ = dsp.find_onsets(x)
    if len(onsets) == 0:
        return [], len(events)
    # Score each delay by how many presses land on a click. Counting, rather than
    # adding up loudness, keeps a few loud bumps from outvoting the real key presses.
    clicks = onsets / dsp.SR
    lags = np.arange(-0.3, 0.5, 0.0025)
    want = times[:, None] + lags
    i = np.searchsorted(clicks, want).clip(1, max(len(clicks) - 1, 1))
    near = np.minimum(np.abs(clicks[i - 1] - want), np.abs(clicks[i.clip(max=len(clicks) - 1)] - want))
    lag = lags[np.exp(-(near / 0.012) ** 2).sum(axis=0).argmax()]

    found, used, missed = [], set(), 0
    for key, t in events:
        gap = np.abs(clicks - (t + lag))
        i = int(gap.argmin())
        if gap[i] <= 0.05 and i not in used:
            used.add(i)
            found.append((onsets[i], key))
        else:
            missed += 1
    # Leave out clicks before the first / after the last press: nothing is known about them.
    lo, hi = times[0] + lag, times[-1] + lag
    found += [(o, NONE) for i, o in enumerate(onsets)
              if i not in used and lo < clicks[i] < hi]
    return sorted(found), missed


def clips(x, found):
    """[(position, key)] -> one record per click: sound, position, context, key, progress"""
    near = dsp.context(x, [o for o, _ in found])
    return [(x, o, c, k, i / len(found)) for i, ((o, k), c) in enumerate(zip(found, near))]


def load_sessions(folder):
    for d in sorted(p.parent for p in Path(folder).glob("*/events.json")):
        x = dsp.load_audio(d / "audio.wav")
        found, missed = align(x, json.loads((d / "events.json").read_text()))
        n = sum(k != NONE for _, k in found)
        print(f"  {d.name}: {n} presses matched to a click, {missed} not found")
        if missed > n:
            print("    Most presses were not heard. Move the mic closer, or delete this session.")
        yield d.name, clips(x, found)


def load_transcribed(folder):
    """Recordings that come with a .txt of what was typed. Timing is worked out."""
    for f in sorted(Path(folder).glob("*")):
        script = f.with_suffix(".txt")
        if not f.is_file() or f.suffix.lower() == ".txt" or f.name.startswith("."):
            continue
        if not script.exists():
            print(f"  {f.name}: skipped, no {script.name} saying what was typed")
            continue
        text = script.read_text(encoding="utf-8-sig").strip().lower()
        keys = np.array([NAMES.get(c, c) for c in text])
        x = dsp.load_audio(f)
        onsets, strength = dsp.find_onsets(x)
        if len(keys) > 4000 or len(onsets) > 8000:
            sys.exit(f"{f.name} is too long to line up with its text. Split it into parts of "
                     "about 10 minutes, each with its own .txt.")
        if len(keys) < 20 or len(onsets) < len(keys) / 2:
            print(f"  {f.name}: skipped, {len(onsets)} clicks heard for {len(keys)} characters")
            continue
        G = match(np.array([dsp.features(x, o) for o in onsets]), dsp.context(x, onsets),
                  strength, keys)
        best, sure = G.argmax(axis=0), G.max(axis=0) > 0.5
        found = [(onsets[i], k) for i, k in zip(best[sure], keys[sure])]
        found += [(o, NONE) for o, p in zip(onsets, G.sum(axis=1)) if p < 0.1]
        found.sort()
        print(f"  {f.name}: {len(onsets)} clicks heard, {sure.sum()} of {len(keys)} "
              "characters matched to one")
        yield f.name, clips(x, found)


def load_key_files(folder, presses):
    for f in sorted(Path(folder).glob("*.wav")):
        x = dsp.load_audio(f)
        o, strength = dsp.find_onsets(x, min_gap=0.2)   # 0.2 s: skip key releases
        if presses and len(o) > presses:
            o = np.sort(o[np.argsort(-strength)[:presses]])
        yield "files", clips(x, [(p, f.stem.lower()) for p in o])


def noisy(x, o, rng):
    """The same keystroke with random extra hiss, so a noisier room is no surprise."""
    a = max(int(o - 1.5 * dsp.SR), 0)
    seg = x[a:int(o + dsp.POST * dsp.SR) + 1]
    peak = np.abs(x[max(int(o), 0):int(o + 0.05 * dsp.SR)]).max()
    hiss = rng.normal(0, peak * 10 ** rng.uniform(-3.5, -1.3), len(seg)).astype(np.float32)
    return dsp.features(seg + hiss, o - a)


def fit(clean, extra, y):
    model = make_pipeline(StandardScaler(),
                          LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    copies = extra.shape[1]
    X = np.concatenate([clean, extra.reshape(-1, clean.shape[1])])
    return model.fit(X, np.concatenate([y, np.repeat(y, copies)]))


def evaluate(clean, extra, y, group, pos):
    """Score only on recordings the model was not trained on."""
    groups = sorted(set(group))
    if len(groups) > 1:
        print(f"\nTest: train on all recordings but one, test on that one ({len(groups)} ways)")
        folds = [group != g for g in groups]
    else:
        print("\nTest: train on the first 75%, test on the last 25%. Optimistic: it is all one"
              "\nrecording. Add more recordings to see how well it carries over.")
        folds = [pos < 0.75]
    truth, top3 = [], []
    for tr in folds:
        m = fit(clean[tr], extra[tr], y[tr])
        order = np.argsort(-m.predict_proba(clean[~tr]), axis=1)[:, :3]
        truth += list(y[~tr])
        top3 += list(m.classes_[order])
    truth, top3 = np.array(truth), np.array(top3)
    key = truth != NONE
    hit = top3[:, 0] == truth
    print(f"  right key first try: {hit[key].mean():.1%} of {key.sum()} presses "
          f"(guessing would get {1 / len(set(truth[key])):.1%})")
    print(f"  right key in top 3:  {(top3 == truth[:, None]).any(axis=1)[key].mean():.1%}")
    if (~key).any():
        print(f"  non-key clicks correctly ignored: {hit[~key].mean():.1%} of {(~key).sum()}")
    wrong = Counter((t, p) for t, p in zip(truth[key], top3[key, 0]) if t != p)
    if wrong:
        print("  most common mix-ups: " +
              ", ".join(f"{t} heard as {p} ({n})" for (t, p), n in wrong.most_common(6)))
    return hit[key].mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder of training recordings")
    ap.add_argument("--key-files", help="folder with one recording per key instead")
    ap.add_argument("--presses", type=int, help="with --key-files: presses in each file")
    ap.add_argument("--model", default="model.pkl")
    args = ap.parse_args()

    print("Loading recordings")
    source = (load_key_files(args.key_files, args.presses) if args.key_files
              else [*load_transcribed(args.data), *load_sessions(args.data)])
    data = [(name, *c) for name, session in source for c in session]
    if not data:
        sys.exit(f"No usable training data in {args.key_files or args.data}. See README.md.")
    rng = np.random.default_rng(0)
    clean = np.array([np.append(dsp.features(x, o), c) for _, x, o, c, _, _ in data])
    extra = np.array([[np.append(noisy(x, o, rng), c) for _ in range(3)]
                      for _, x, o, c, _, _ in data])
    group, y, pos = (np.array([d[i] for d in data]) for i in (0, 4, 5))

    counts = Counter(y)
    rare = sorted(k for k, n in counts.items() if n < 5)
    if rare:
        print(f"  skipping, fewer than 5 examples: {' '.join(rare)}")
        keep = ~np.isin(y, rare)
        clean, extra, y, group, pos = (a[keep] for a in (clean, extra, y, group, pos))
    if len(set(y) - {NONE}) < 2:
        sys.exit("Need at least 2 different keys with 5 or more presses each.")
    print(f"  {len(set(y) - {NONE})} keys, {(y != NONE).sum()} presses, "
          f"{(y == NONE).sum()} non-key clicks")

    if evaluate(clean, extra, y, group, pos) < 0.4:
        print("\n  This is poor. Check that each .txt is exactly what was typed in its recording,"
              "\n  that the keys are clearly audible, and that there is no talking or music.")
    with open(args.model, "wb") as f:
        pickle.dump(fit(clean, extra, y), f)
    print(f"\nSaved {args.model} (trained on everything). Next: python predict.py yourfile.mp4")


if __name__ == "__main__":
    main()
