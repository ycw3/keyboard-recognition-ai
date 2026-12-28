"""Shared audio code: load sound, find keystrokes, turn each one into numbers.

Training and prediction must process audio identically, so both import this.
"""
from math import gcd
from pathlib import Path
import shutil
import subprocess
import warnings

import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 32000            # everything is resampled to this rate
HOP = 80              # onset detector step: 2.5 ms
PRE, POST = 0.010, 0.110   # seconds kept before / after the start of a keystroke
N_MEL, WIN, STEP, NFFT = 48, 640, 320, 1024
FLOOR_DB = 50         # ignore anything this far below the keystroke's peak


def to_mono(x, sr):
    """Any int/float, mono/stereo array -> float32 mono at SR."""
    if x.dtype.kind == "u":                      # 8-bit wav is unsigned
        x = (x.astype(np.float32) - 128) / 128
    elif x.dtype.kind == "i":
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = gcd(int(sr), SR)
        x = signal.resample_poly(x, SR // g, int(sr) // g)
    return x.astype(np.float32)


def _ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg                        # pip package with its own copy of ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_audio(path):
    """Sound from any audio or video file -> float32 mono at SR."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"{path}: no such file")
    if path.suffix.lower() == ".wav":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", wavfile.WavFileWarning)
                sr, x = wavfile.read(path)
            return to_mono(x, sr)
        except ValueError:
            pass                                 # unusual wav encoding: let ffmpeg try
    run = subprocess.run([_ffmpeg(), "-v", "error", "-nostdin", "-i", str(path.resolve()),
                          "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True)
    x = np.frombuffer(run.stdout, np.float32)
    if len(x) == 0:
        why = run.stderr.decode(errors="replace").strip().splitlines()
        raise SystemExit(f"{path}: could not read any sound from this file"
                         + (f"\n  ffmpeg says: {why[-1]}" if why else ""))
    return x


def onset_strength(x):
    """How sharply the sound gets louder at each step (averaged over >500 Hz)."""
    if len(x) < 4 * WIN:
        return np.zeros(1)
    frames = (len(x) - 320) // HOP + 1
    rise = []
    # A piece at a time, so an hour-long video does not fill up memory.
    for a in range(0, frames - 2, 20000):
        b = min(a + 20002, frames)
        _, _, Z = signal.stft(x[a * HOP:(b - 1) * HOP + 320], SR, nperseg=320,
                              noverlap=320 - HOP, boundary=None, padded=False)
        L = np.log(np.abs(Z[5:]) + 1e-5)
        rise.append(np.maximum(L[:, 2:] - L[:, :-2], 0).mean(axis=0))
    return np.concatenate([[0], *rise, [0]])


def find_onsets(x, sensitivity=1.0, min_gap=0.10):
    """Return (sample positions, strengths) of sudden clicks in x.

    Higher sensitivity finds quieter keys, and more false alarms.
    """
    e = onset_strength(x)
    mid = np.median(e)
    spread = np.median(np.abs(e - mid))
    # The absolute term matters when silence is digital zero (noise-gated audio).
    height = mid + max(15 * spread, 0.25) / sensitivity
    peaks, info = signal.find_peaks(e, height=height, distance=int(min_gap * SR / HOP))
    return peaks * HOP + 160, info["peak_heights"]


def _mel_bank(lo=100, hi=15000):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    p = hz(np.linspace(mel(lo), mel(hi), N_MEL + 2))
    f = np.fft.rfftfreq(NFFT, 1 / SR)
    up = (f - p[:-2, None]) / (p[1:-1] - p[:-2])[:, None]
    down = (p[2:, None] - f) / (p[2:] - p[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down))


_MEL = _mel_bank()


def _mel_power(x, start, length):
    seg = np.zeros(length, np.float32)
    a, b = max(start, 0), min(start + length, len(x))
    if b > a:
        seg[a - start:b - start] = x[a:b]
    _, _, Z = signal.stft(seg, SR, nperseg=WIN, noverlap=WIN - STEP, nfft=NFFT,
                          boundary=None, padded=False)
    return _MEL @ (np.abs(Z) ** 2)


def features(x, onset):
    """Loudness-independent mel spectrogram of one keystroke, background removed.

    Removing the background is what stops the model from cheating by learning
    "the fan was louder when I recorded the letter Q".
    """
    P = _mel_power(x, int(onset - PRE * SR), int((PRE + POST) * SR))
    # Background = the quietest moments of the last 1.5 s. Past audio only, so live
    # and recorded predictions see the same thing.
    a, b = max(int(onset - 1.5 * SR), 0), min(int(onset + POST * SR), len(x))
    around = _mel_power(x, a, max(b - a, WIN))
    noise = 4 * np.percentile(around, 20, axis=1, keepdims=True)
    P = np.maximum(P - noise, 0)
    return np.log10(P / (P.max() + 1e-20) + 10 ** (-FLOOR_DB / 10)).ravel().astype(np.float32)


def context(x, onsets):
    """How soon each click follows the one before, and how much louder or quieter it is.

    A key makes a second, quieter click when let go. On its own that can sound just like
    another press; these numbers give it away.
    """
    level = np.array([np.abs(x[o:o + int(0.03 * SR)]).max() for o in onsets]) + 1e-9
    out = np.zeros((len(onsets), 3), np.float32)
    for i in range(1, len(onsets)):
        gap = (onsets[i] - onsets[i - 1]) / SR
        soon = np.exp(-(gap / 0.15) ** 2)
        louder = np.clip(np.log(level[i] / level[i - 1]), -2, 2) if gap < 0.3 else 0
        out[i] = soon, louder, soon * louder
    return out
