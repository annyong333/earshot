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
