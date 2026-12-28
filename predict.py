"""Recognize the keys typed in an audio or video file.

    python predict.py recording.mp4
    python predict.py recording.mp4 --start 1:05 --end 2:30
    python predict.py --live            # listen to the microphone instead
"""
import argparse
import pickle
import queue
import sys

import numpy as np

import dsp

NONE = "<none>"
AS_TEXT = {"space": " ", "enter": "\n"}


def as_text(key):
    return AS_TEXT.get(key, key if len(key) == 1 else f"<{key}>")


def guess(model, x, onset, context):
    """The three likeliest keys, best first."""
    p = model.predict_proba(np.append(dsp.features(x, onset), context)[None])[0]
    return list(model.classes_[np.argsort(-p)[:3]])


def seconds(text):
    """'95', '1:35' or '0:01:35' -> 95.0"""
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def clock(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


def from_file(model, path, sensitivity, start, end):
    x = dsp.load_audio(path)
    length = len(x) / dsp.SR
    if start >= min(end, length):
        sys.exit(f"Nothing to analyze: the file is {clock(length)} long.")
    x = x[int(start * dsp.SR):int(min(end, length) * dsp.SR)]
    text = ""
    onsets = dsp.find_onsets(x, sensitivity)[0]
    for o, near in zip(onsets, dsp.context(x, onsets)):
        top = guess(model, x, o, near)
        if top[0] != NONE:
            print(f"{clock(start + o / dsp.SR):>9}  {top[0]:<10} or {', '.join(top[1:])}")
            text += as_text(top[0])
    print(f"\nHeard: {text}" if text else "No key presses found. Try --sensitivity 2.")


def live(model, device, sensitivity):
    import sounddevice as sd
    sr = int(sd.query_devices(device, "input")["default_samplerate"])
    blocks = queue.Queue()
    raw, start, last = np.zeros(0, np.float32), 0, -1.0    # start: samples dropped so far
    with sd.InputStream(samplerate=sr, channels=1, device=device, dtype="float32",
                        blocksize=sr // 20, callback=lambda b, *_: blocks.put(b[:, 0].copy())):
        print("Listening. Ctrl-C to stop.")
        while True:
            new = [blocks.get()]
            while not blocks.empty():
                new.append(blocks.get())
            raw = np.concatenate([raw, *new])
            drop = max(len(raw) - 3 * sr, 0)               # remember the last 3 seconds
            raw, start = raw[drop:], start + drop
            if len(raw) < sr:
                continue
            x = dsp.to_mono(raw, sr)
            onsets = dsp.find_onsets(x, sensitivity)[0]
            for o, near in zip(onsets, dsp.context(x, onsets)):
                when = start / sr + o / dsp.SR
                # Wait until the whole keystroke has arrived; report each one once.
                if when > last + 0.09 and o + (dsp.POST + 0.02) * dsp.SR < len(x):
                    last = when
                    top = guess(model, x, o, near)
                    if top[0] != NONE:
                        print(as_text(top[0]), end="", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="audio or video file")
    ap.add_argument("--start", type=seconds, default=0.0, help="skip to this time, e.g. 1:05")
    ap.add_argument("--end", type=seconds, default=float("inf"), help="stop at this time")
    ap.add_argument("--live", action="store_true", help="listen to the microphone instead")
    ap.add_argument("--model", default="model.pkl", help="only open models you made yourself")
    ap.add_argument("--sensitivity", type=float, default=1.0,
                    help="raise if key presses are missed, lower if noise is reported as keys")
    ap.add_argument("--device", help="input device name or number (see: python -m sounddevice)")
    args = ap.parse_args()
    if bool(args.file) == args.live:
        ap.error("give an audio or video file, or --live")
    try:
        with open(args.model, "rb") as f:
            model = pickle.load(f)
    except FileNotFoundError:
        sys.exit(f"{args.model} not found. Run train.py first.")
    if args.live:
        device = int(args.device) if args.device and args.device.isdigit() else args.device
        try:
            live(model, device, args.sensitivity)
        except KeyboardInterrupt:
            print()
    else:
        from_file(model, args.file, args.sensitivity, args.start, args.end)


if __name__ == "__main__":
    main()
