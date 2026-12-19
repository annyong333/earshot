"""A second guitar note detector, and how its notes are combined with ours.

Earshot's own detector (basic-pitch, a general-purpose model) and Guitab (made
for fingerpicked steel-string guitar) make different mistakes, so a note both
hear is very likely real. Scored against nine published tabs
(`python -m earshot.evaluate --guitar`), keeping

- every note both detectors hear,
- notes only ours hears, if they're fairly loud (or below low E, which Guitab
  can't hear at all: it only knows standard tuning),
- notes only Guitab hears, if it is quite sure of them,

took the share of right notes from 60% to 68% on average, and the share of
the tab's notes found from 74% to 76%. Two later rules:

- a note only ours hears an octave or two above a note sounding at the same
  moment is dropped: it is usually the lower string's overtone (of such notes
  the tabs had 94 as ghosts, 31 as real);
- when a note is plucked again, at least as loudly, within DOUBLE_GAP, the
  first one is dropped: it is usually the same pluck heard early (in Carissa,
  a soft G joined to the bass note just before the real G). Notes right went
  up 1-2 points in five of the eight tab songs; tab notes found went down a
  point at most.

What's left over (December 2026, eight tab songs): about 9% of notes fall
in stretches the tab leaves out, about 5% are open strings the tab doesn't
have there, and octaves and fifths of real notes are about 2-3% each. None
of loudness, time since the same note, or Guitab's confidence picked these
out: at every level, most such notes were real.

Guitab is optional: if it isn't set up (see scripts/guitab_notes.py), the
notes are used as they are.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from dataclasses import replace

from earshot.piano import Note

REPO = Path(__file__).resolve().parents[1]
GUITAB_PYTHON = REPO / "models" / "guitab" / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
SAME_NOTE = 0.07     # seconds: two detectors' notes this close, same pitch, are one note
OURS_LOUD = 65       # keep a note only we hear from this loud (0-127)
THEIRS_SURE = 0.8    # keep a note only Guitab hears from this sure (0-1)
LOWEST_THEY_HEAR = 40   # low E: Guitab can't report anything lower
# Guitab places notes about 10 ms after the pick attacks found in the audio
# (ours: 3-11 ms before them), so the notes only Guitab hears are moved this
# much earlier. (Taking Guitab's time for the notes both hear, too, split
# some of Fast Car's chords: tab notes found 82% -> 78%.)
THEIR_LAG = 0.010
SAME_TIME = 0.06     # seconds: an octave above a note starting this close is a likely overtone
DOUBLE_GAP = 0.25    # seconds: a note this soon before the same pitch, no louder, is a double


def guitab_notes(stem: Path, song_dir: Path) -> list[tuple[Note, float]] | None:
    """Guitab's notes with how sure it is of each (cached next to the stem),
    or None when Guitab isn't set up or fails."""
    cache = song_dir / f"{stem.stem}_guitab_notes.json"
    if not cache.exists():
        if not GUITAB_PYTHON.exists():
            return None
        # absolute paths: Guitab runs from its own folder
        p = subprocess.run([str(GUITAB_PYTHON), str(REPO / "scripts" / "guitab_notes.py"),
                            str(stem.resolve()), str(cache.resolve())],
                           cwd=GUITAB_PYTHON.parents[2], capture_output=True, text=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if p.returncode != 0 or not cache.exists():
            print("Guitab failed, using our own notes only: " + (p.stderr or p.stdout).strip()[-300:])
            return None
    return [(Note(pitch=n["pitch"], start=n["start"], end=max(n["end"], n["start"] + 0.05),
                  velocity=int(min(127, max(1, round(n["score"] * 100))))), n["score"])
            for n in json.loads(cache.read_text())]


def _heard_by(notes: list[Note], others: list[Note]) -> np.ndarray:
    """For each note: the index of the note in `others` with the same pitch
    starting within SAME_NOTE of it (the closest), or -1."""
    starts: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k, n in enumerate(others):
        starts.setdefault(n.pitch, []).append((n.start, k))
    starts = {p: (np.array([t for t, _ in v]), np.array([k for _, k in v])) for p, v in
              ((p, sorted(v)) for p, v in starts.items())}
    out = []
    for n in notes:
        if n.pitch not in starts:
            out.append(-1)
            continue
        s, idx = starts[n.pitch]
        i = np.searchsorted(s, n.start)
        near = [j for j in (i - 1, i) if 0 <= j < len(s) and abs(s[j] - n.start) <= SAME_NOTE]
        out.append(int(idx[min(near, key=lambda j: abs(s[j] - n.start))]) if near else -1)
    return np.array(out, int)


def combine(ours: list[Note], theirs: list[tuple[Note, float]]) -> list[Note]:
    their_notes = [replace(n, start=n.start - THEIR_LAG, end=n.end - THEIR_LAG) for n, _ in theirs]
    match = _heard_by(ours, their_notes)
    starts = np.array([n.start for n in ours])
    pitches = np.array([n.pitch for n in ours])

    def overtone(n: Note) -> bool:
        return bool(np.any((np.abs(starts - n.start) <= SAME_TIME) & np.isin(n.pitch - pitches, (12, 24))))
    kept = [n for n, m in zip(ours, match)
            if m >= 0 or ((n.velocity >= OURS_LOUD or n.pitch < LOWEST_THEY_HEAR) and not overtone(n))]
    seen = _heard_by(their_notes, ours) >= 0
    kept += [n for n, (_, sure), b in zip(their_notes, theirs, seen) if not b and sure >= THEIRS_SURE]
    return _drop_early_doubles(sorted(kept, key=lambda n: (n.start, n.pitch)))


def _drop_early_doubles(notes: list[Note]) -> list[Note]:
    """Drop a note when the same pitch starts again, at least as loud, within
    DOUBLE_GAP (but not as part of the same chord)."""
    next_same: dict[int, Note] = {}
    out = []
    for n in reversed(notes):
        later = next_same.get(n.pitch)
        if not (later and SAME_NOTE / 2 < later.start - n.start <= DOUBLE_GAP and later.velocity >= n.velocity):
            out.append(n)
        next_same[n.pitch] = n
    return out[::-1]
