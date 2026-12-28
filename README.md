# keyboard-recognition-ai

Works out which keys were typed in an audio or video file, from sound alone. It reads mp4,
mov, m4a, mp3, wav, webm and most other formats.

It has to learn your keyboard first, from a recording where you know what was typed.

## Setup

```bash
pip install -r requirements.txt
```

## Use

1. **Make a training recording.** Film or record yourself typing everything in
   `practice.txt`, pressing Enter at the end of each line. It has 24 lines and covers every
   letter at least 24 times.
2. **Put it in a folder called `data`**, with a copy of the text under the same name:
   ```
   data/desk1.mp4
   data/desk1.txt
   ```
3. **Train.** Prints how accurate it is on typing it has not heard.
   ```bash
   python train.py
   ```
4. **Analyze another file.** Add `--start 1:05 --end 2:30` to look at only part of it.
   ```bash
   python predict.py video.mp4
   ```

## Getting good accuracy

- **Train and analyze under the same conditions:** same keyboard, same phone or mic, same
  position. A model trained on one setup will not work on another.
- **The `.txt` must be exactly what was typed**, corrections included. A few typos are fine.
  Any text works, not just `practice.txt`, but each key needs plenty of examples.
- **Make two or more training recordings.** Accuracy improves, and the score `train.py`
  prints becomes trustworthy, because it tests on a whole recording it did not train on.
- **Avoid talking and music.** Sharp sounds can be mistaken for keys. Trim them out.
- **Record close by**, 10-30 cm from the keyboard, without noise suppression if possible.
- Keys missed, or noise reported as keys? Adjust `predict.py --sensitivity`.

## Using a microphone directly (optional)

`python collect.py` records training data while you type and logs the exact keys, so no
`.txt` is needed. `python predict.py --live` recognizes keys as you type. On Linux these need
`sudo apt install libportaudio2`; on macOS, allow your terminal app under System Settings >
Privacy & Security > Microphone.

## Try it without recording anything

[Keystroke-Datasets](https://github.com/JBFH-Dev/Keystroke-Datasets) has 36 keys on a
MacBook Pro, 25 presses each:

```bash
git clone https://github.com/JBFH-Dev/Keystroke-Datasets
python train.py --key-files Keystroke-Datasets/MBPWavs --presses 25
```

## How it works

1. `dsp.py` finds sudden clicks and cuts out 120 ms around each one.
2. Each click becomes a spectrogram (loudness by pitch and time) with the background noise
   subtracted and volume evened out, plus how soon and how loud it was after the last click.
3. `align.py` works out which click is which character of the `.txt`, allowing for missed
   keys and stray sounds.
4. `train.py` fits a linear classifier (LDA), using extra copies with added hiss so a noisier
   room does not break it. Leftover clicks, such as key releases, become "not a key".

## Limits

- Presses less than 0.1 s apart merge into one.
- It hears physical keys, not characters: `a` and `A` are the same.
- Typing sounds can reveal passwords. Only analyze recordings of people who have agreed to it,
  and do not type anything secret while recording.
