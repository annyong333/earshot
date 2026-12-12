"""Find beats and bar lines (downbeats) in a song with the Beat This! model."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


def track_beats(wav_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (beat times, downbeat times) in seconds."""
    from beat_this.inference import File2Beats

    start = time.time()
    f2b = File2Beats(checkpoint_path="final0", device="cpu", dbn=False)
    beats, downbeats = f2b(str(wav_path))
    print(f"Tracked beats in {time.time() - start:.1f} s")
    return np.asarray(beats), np.asarray(downbeats)


if __name__ == "__main__":
    import sys

    beats, downs = track_beats(Path(sys.argv[1]))
    ibi = np.diff(beats)
    print(f"{len(beats)} beats, {len(downs)} bars, tempo ~{60 / np.median(ibi):.1f} BPM")
    per_bar = np.diff(np.searchsorted(beats, downs))
    print("beats per bar:", np.bincount(per_bar))
    print("first beats:", np.round(beats[:12], 2))
    print("first downbeats:", np.round(downs[:6], 2))


def steady_beats(beats: np.ndarray, stem_wav: Path, tightness: float = 400) -> np.ndarray:
    """Re-pick beats so the tempo can only drift gradually.

    The beat tracker sometimes switches to counting a faster pulse for a while,
    or adds stray beats, which shifts every later bar line. Here we build a
    "beat strength" curve from the tracker's beats plus the instrument's note
    attacks, then use a dynamic-programming beat picker (librosa) that strongly
    prefers a steady tempo near the song's typical beat spacing.
    """
    import librosa
    import soundfile as sf

    y, sr = sf.read(str(stem_wav), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    hop = 512
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    env = env / (env.max() + 1e-9)
    t = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=hop)
    for b in beats:
        env += np.exp(-0.5 * ((t - b) / 0.03) ** 2)
    period = float(np.median(np.diff(beats)))
    _, steady = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=hop,
                                        bpm=60 / period, tightness=tightness,
                                        units="time", trim=False)
    return np.asarray(steady)
