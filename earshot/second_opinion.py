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
the tab's notes found from 74% to 76%.

Guitab is optional: if it isn't set up (see scripts/guitab_notes.py), the
notes are used as they are.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from earshot.piano import Note

REPO = Path(__file__).resolve().parents[1]
GUITAB_PYTHON = REPO / "models" / "guitab" / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
SAME_NOTE = 0.07     # seconds: two detectors' notes this close, same pitch, are one note
OURS_LOUD = 65       # keep a note only we hear from this loud (0-127)
THEIRS_SURE = 0.8    # keep a note only Guitab hears from this sure (0-1)
LOWEST_THEY_HEAR = 40   # low E: Guitab can't report anything lower


def guitab_notes(stem: Path, song_dir: Path) -> list[tuple[Note, float]] | None:
    """Guitab's notes with how sure it is of each (cached next to the stem),
    or None when Guitab isn't set up or fails."""
    cache = song_dir / f"{stem.stem}_guitab_notes.json"
    if not cache.exists():
        if not GUITAB_PYTHON.exists():
            return None
        p = subprocess.run([str(GUITAB_PYTHON), str(REPO / "scripts" / "guitab_notes.py"), str(stem), str(cache)],
                           cwd=GUITAB_PYTHON.parents[2], capture_output=True, text=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if p.returncode != 0 or not cache.exists():
            print("Guitab failed, using our own notes only: " + (p.stderr or p.stdout).strip()[-300:])
            return None
    return [(Note(pitch=n["pitch"], start=n["start"], end=max(n["end"], n["start"] + 0.05),
                  velocity=int(min(127, max(1, round(n["score"] * 100))))), n["score"])
            for n in json.loads(cache.read_text())]


def _heard_by(notes: list[Note], others: list[Note]) -> np.ndarray:
    """For each note: does `others` have the same pitch starting within SAME_NOTE?"""
    starts: dict[int, np.ndarray] = {}
    for n in others:
        starts.setdefault(n.pitch, []).append(n.start)
    starts = {p: np.sort(v) for p, v in starts.items()}
    out = []
    for n in notes:
        s = starts.get(n.pitch)
        if s is None:
            out.append(False)
            continue
        i = np.searchsorted(s, n.start)
        out.append(any(abs(s[j] - n.start) <= SAME_NOTE for j in (i - 1, i) if 0 <= j < len(s)))
    return np.array(out, bool)


def combine(ours: list[Note], theirs: list[tuple[Note, float]]) -> list[Note]:
    their_notes = [n for n, _ in theirs]
    both = _heard_by(ours, their_notes)
    kept = [n for n, b in zip(ours, both) if b or n.velocity >= OURS_LOUD or n.pitch < LOWEST_THEY_HEAR]
    seen = _heard_by(their_notes, ours)
    kept += [n for (n, sure), b in zip(theirs, seen) if not b and sure >= THEIRS_SURE]
    return sorted(kept, key=lambda n: (n.start, n.pitch))
