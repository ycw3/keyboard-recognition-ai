"""Record training data: type what you are shown while the microphone listens.

    python collect.py                   # random keys, 25 rounds
    python collect.py --text            # sentences, for natural typing rhythm

Only keys typed into this window are logged. Each run is saved as its own session
in data/. Stop early with Ctrl-C; what you have typed so far is kept.
"""
import argparse
import json
import random
import string
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import wavfile

NAMES = {" ": "space", "\r": "enter", "\n": "enter", "\x7f": "backspace",
         "\b": "backspace", "\t": "tab"}
SENTENCES = [
    "the quick brown fox jumps over the lazy dog",
    "pack my box with five dozen liquor jugs",
    "how vexingly quick daft zebras jump",
    "sphinx of black quartz judge my vow",
    "we promptly judged antique ivory buckles for the next prize",
    "a wizards job is to vex chumps quickly in fog",
]


class Keyboard:
    """Read single key presses from this terminal without waiting for Enter."""

    def __enter__(self):
        try:
            import msvcrt
            self.read = msvcrt.getwch
            self._restore = lambda: None
        except ImportError:
            import os, termios, tty
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            self.read = lambda: os.read(fd, 32).decode(errors="ignore")
            self._restore = lambda: termios.tcsetattr(fd, termios.TCSADRAIN, old)
        return self

    def __exit__(self, *_):
        self._restore()


class Recorder:
    """Microphone recording that can say 'how many seconds in are we right now?'"""

    def __init__(self, device):
        import sounddevice as sd
        self.sr = int(sd.query_devices(device, "input")["default_samplerate"])
        self.blocks, self.count, self.stamp = [], 0, None
        self.stream = sd.InputStream(samplerate=self.sr, channels=1, device=device,
                                     dtype="float32", callback=self._on_audio)

    def _on_audio(self, block, frames, _time, _status):
        self.blocks.append(block[:, 0].copy())
        self.count, self.stamp = self.count + frames, time.perf_counter()

    def now(self):
        # Measured from the latest block, so the clocks cannot drift apart.
        return self.count / self.sr + (time.perf_counter() - self.stamp)

    def audio(self):
        return np.concatenate(self.blocks) if self.blocks else np.zeros(0, np.float32)


def prompts(args):
    if args.text:
        for i in range(args.rounds):
            yield SENTENCES[i % len(SENTENCES)], ""
    else:
        for _ in range(args.rounds):
            keys = list(args.keys)
            random.shuffle(keys)
            yield "".join(keys), " "


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keys", default=string.ascii_lowercase + " ",
                    help="characters to practise (default: a-z and space)")
    ap.add_argument("--rounds", type=int, default=25, help="presses of each key")
    ap.add_argument("--text", action="store_true", help="type sentences instead")
    ap.add_argument("--device", help="input device name or number (see: python -m sounddevice)")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    device = int(args.device) if args.device and args.device.isdigit() else args.device

    rec, events = Recorder(device), []
    print("Recording. Type each line as shown; typos are fine, the key you actually")
    print("press is what gets saved. Ctrl-C to stop early.\n")
    with rec.stream, Keyboard() as kb:
        try:
            time.sleep(1.0)                     # a little background noise first
            if rec.stamp is None:
                sys.exit("The microphone opened but sent no audio.")
            for i, (line, gap) in enumerate(prompts(args), 1):
                head = f"{i:>3}/{args.rounds}  "
                shown = line if args.text else line.replace(" ", "␣")
                print(head + gap.join(shown) + "\n" + " " * len(head), end="", flush=True)
                for _ in line:
                    while True:
                        ch = kb.read()
                        when = rec.now()
                        if ch == "\x03":
                            raise KeyboardInterrupt
                        key = NAMES.get(ch, ch.lower())
                        held = events and events[-1][0] == key and when - events[-1][1] < 0.07
                        # Skip arrow keys etc. (several characters) and auto-repeat.
                        if (len(ch) == 1 and (ch.isprintable() or ch in NAMES)) and not held:
                            break
                    events.append([key, round(when, 4)])
                    print({"space": "␣"}.get(key, key if len(key) == 1 else "·"),
                          end=gap, flush=True)
                print()
            time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopped early.")

    audio = rec.audio()
    if not events:
        sys.exit("No keys typed; nothing saved.")
    if np.abs(audio).max() < 1e-4:
        sys.exit("The recording is silent, so nothing was saved. Check that your terminal "
                 "app has microphone permission and that the right --device is selected.")
    out = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    wavfile.write(out / "audio.wav", rec.sr, (np.clip(audio, -1, 1) * 32767).astype(np.int16))
    (out / "events.json").write_text(json.dumps(events))
    print(f"\nSaved {len(events)} key presses to {out}. Next: python train.py")


if __name__ == "__main__":
    main()
