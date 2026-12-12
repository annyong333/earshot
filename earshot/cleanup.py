"""Fix a common transcription mistake: one long ringing note heard as many taps.

Under the sustain pedal, the piano model often chops a single held note into a
string of quick re-strikes of the same key. A real re-strike makes the sound at
that pitch jump up suddenly; a ringing note just decays. So for each suspected
repeat we measure the jump in loudness at the note's pitch (from a constant-Q
spectrogram, i.e. one bin per third of a semitone) and merge the repeat into the
previous note when there is no real jump.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from earshot.piano import Note

HOP = 256
BINS_PER_SEMITONE = 3
LOWEST = 21  # A0


def _pitch_db(wav_path: Path) -> tuple[np.ndarray, float]:
    import librosa

    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    cqt = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=librosa.midi_to_hz(LOWEST),
                             n_bins=88 * BINS_PER_SEMITONE,
                             bins_per_octave=12 * BINS_PER_SEMITONE))
    return librosa.amplitude_to_db(cqt, ref=np.max), sr / HOP


def _rise(db: np.ndarray, fps: float, pitch: int, t: float) -> float:
    """Loudness jump (dB) at `pitch` around time `t`: fundamental + 2nd harmonic."""
    base = BINS_PER_SEMITONE * (pitch - LOWEST)
    rows = [base, base + 1, base + 2]
    harmonic = BINS_PER_SEMITONE * (pitch + 12 - LOWEST) + 1
    if harmonic < db.shape[0]:
        rows.append(harmonic)
    f = int(t * fps)
    before = db[rows, max(f - int(0.10 * fps), 0):max(f - int(0.02 * fps), 1)].mean()
    after = db[rows, f:f + int(0.08 * fps)].max(axis=1).mean()
    return float(after - before)


def merge_false_repeats(notes: list[Note], wav_path: Path, small_rise: float = 3.0,
                        quick_rise: float = 6.0, quick_gap: float = 0.2) -> list[Note]:
    """Merge re-strikes that show no real jump in loudness into the previous note."""
    db, fps = _pitch_db(wav_path)
    out: list[Note] = []
    sounding: dict[int, Note] = {}  # pitch -> the note we're keeping
    for n in sorted(notes, key=lambda n: n.start):
        prev = sounding.get(n.pitch)
        if prev is not None and n.start - prev.end < 0.05:
            rise = _rise(db, fps, n.pitch, n.start)
            gap = n.start - prev.start
            if rise < small_rise or (rise < quick_rise and gap < quick_gap):
                prev.end = max(prev.end, n.end)  # keep ringing instead of re-striking
                continue
        kept = Note(n.pitch, n.start, n.end, n.velocity)
        out.append(kept)
        sounding[n.pitch] = kept
    print(f"Merged {len(notes) - len(out)} false re-strikes; {len(out)} notes remain")
    return out
