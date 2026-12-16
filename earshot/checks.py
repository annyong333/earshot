"""Automatic checks on a finished piano lesson: catch results that can't be
right (a whole song as one chord, almost no notes) before they reach the phone.

They don't stop the lesson; the worker shows them on the website next to the
song, so a broken result is flagged instead of looking confident (exile came
out as a single C chord with no warning)."""
from __future__ import annotations

import numpy as np


def check_piano(notes: list, beats: np.ndarray, chords: list, duration: float) -> list[str]:
    """Plain-English problems found, or [] when the lesson looks sound."""
    problems = []
    minutes = max(duration / 60, 1e-6)
    if len(notes) < 20 * minutes:
        problems.append(f"Very few notes were found ({len(notes)} in {duration / 60:.1f} minutes); "
                        "the piano may be too quiet in this recording.")
    if len(beats) < 4 or not np.all(np.isfinite(beats)):
        problems.append("The beat couldn't be followed.")
    elif np.any(np.diff(beats) <= 0):
        problems.append("The beat times are out of order.")
    else:
        bpm = 60 / float(np.median(np.diff(beats)))
        if not 40 <= bpm <= 220:
            problems.append(f"The tempo looks wrong ({bpm:.0f} beats per minute).")
    if duration > 60:
        names = {c.name() for c in chords}
        if len(names) < 3:
            problems.append(f"Only {len(names)} different chord{'s' if len(names) != 1 else ''} "
                            "found in the whole song; the chords are probably wrong.")
        elif chords:
            longest = max(chords, key=lambda c: c.end - c.start)
            if longest.end - longest.start > 0.5 * duration:
                problems.append(f"One chord ({longest.name()}) covers over half the song; "
                                "the chords are probably wrong.")
        if len(beats) > 1 and chords:
            beat = float(np.median(np.diff(beats)))
            blips = sum(1 for c in chords if c.end - c.start < 1.5 * beat)
            if blips > 0.5 * len(chords):
                problems.append("Most chords last a beat or less; the chord names may be jumpy.")
    return problems
