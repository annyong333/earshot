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


SLOWEST_BPM = 50   # a "beat" slower than this is really two beats


def split_slow_beats(beats: np.ndarray, slowest: float = SLOWEST_BPM) -> np.ndarray:
    """In a slow, rubato solo piano piece the tracker can count every other
    beat (Yiruma's Love Me: 39 BPM against the published sheet's 70), so the
    sheet music came out in half notes with each bar holding two real bars.
    Real songs are almost never written that slow, so put a beat halfway
    between each pair (later steps line the new beats up with the notes)."""
    if len(beats) < 2 or 60 / float(np.median(np.diff(beats))) >= slowest:
        return beats
    mids = (beats[:-1] + beats[1:]) / 2
    return np.sort(np.concatenate([beats, mids]))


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


def lock_to_attacks(beats: np.ndarray, attacks: np.ndarray, sub: int = 4,
                    reach: float = 2.0, most: float = 0.25, passes: int = 3) -> np.ndarray:
    """Nudge each beat so the instrument's own note attacks nearby sit on the
    sixteenth-note grid (`sub` slots per beat).

    The beat tracker listens to the whole mix (voice, guitar, drums), which in
    a loosely played song isn't locked to the piano: in Oh My Mother the piano
    wandered 60 ms either side of the grid from one stretch to the next, so
    notes were written in the wrong rhythm slots. For each beat we take the
    attacks within `reach` beats (closer ones count more), find where they sit
    within a slot on average, and move the beat by that much, at most `most`
    of a slot, and only where the attacks agree. Shifts are smoothed so the
    tempo stays even; the number of beats never changes."""
    def to_beats(t: float, b: np.ndarray) -> float:
        i = int(np.clip(np.searchsorted(b, t) - 1, 0, len(b) - 2))
        return i + (t - b[i]) / (b[i + 1] - b[i])

    b = np.asarray(beats, dtype=float).copy()
    if len(b) < 3 or len(attacks) < 3:
        return b
    for _ in range(passes):
        pos = np.array([to_beats(t, b) for t in attacks])
        shift = np.zeros(len(b))
        for i in range(len(b)):
            near = np.abs(pos - i) <= reach
            if near.sum() < 3:
                continue
            w = 1 - np.abs(pos[near] - i) / reach
            z = (w * np.exp(2j * np.pi * pos[near] * sub)).sum() / w.sum()
            if abs(z) < 0.2:          # attacks don't agree on a grid here: leave it
                continue
            off = np.clip(np.angle(z) / (2 * np.pi) / sub, -most / sub, most / sub)
            span = (b[min(i + 1, len(b) - 1)] - b[max(i - 1, 0)]) / 2
            shift[i] = off * span
        b = b + np.convolve(shift, np.ones(3) / 3, mode="same")
        b = np.maximum.accumulate(b + np.arange(len(b)) * 1e-6)   # keep them in order
    return b
