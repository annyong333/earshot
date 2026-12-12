"""Score Earshot's fingering against published tabs (Ultimate Guitar).

For each test song: take the notes Earshot already found, choose strings and
frets with the current settings, and line the result up note by note with
the published tab's intro. The tabs are not stored in the repo: save each
one's text into a folder and pass that folder, e.g.
    uv run python tools/bench_fretting.py path/to/tabs
Reports:
- found:   share of the published notes Earshot has at the exact pitch
- place:   of those, share on the same string and fret as the published tab
- open:    share of Earshot's notes on open strings (published share in brackets)
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earshot import fretting  # noqa: E402
from earshot.piano import Note  # noqa: E402

UG_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
OPEN = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
STR_NUM = {"e": 1, "B": 2, "G": 3, "D": 4, "A": 5, "E": 6}

SONGS = [  # (name, work id, tab file, section start, section end, seconds, tuning, capo)
    ("Little Wing", "35luFxHO5E0", "tab.txt", "[Intro]", "[Verse]", (0, 31), -1, 0),
    ("Fast Car", "JpscHOoGIqQ", "fastcar.txt", "[Intro]", "[Verse]", (0, 20.5), 0, 2),
]


def parse_tab(text: str, start: str, end: str) -> list[tuple[int, int, int]]:
    """(order, string, fret) for each note in a section of a text tab."""
    part = text[text.index(start):text.index(end)]
    lines = [l for l in part.splitlines() if re.match(r"^[eBGDAE]\|", l)]
    out, order = [], 0
    for i in range(0, len(lines) - 5, 6):
        block = lines[i:i + 6]
        width = max(len(l) for l in block)
        block = [l.ljust(width, "-") for l in block]
        for col in range(2, width):
            hit = False
            for l in block:
                m = re.match(r"\d+", l[col:])
                if m and not l[col - 1].isdigit():
                    out.append((order, STR_NUM[l[0]], int(m.group())))
                    hit = True
            order += hit
    return out


def align(a: list[int], b: list[int]) -> list[tuple[int, int]]:
    """Pairs (i, j) of matching pitches, in order (edit-distance alignment)."""
    n, m = len(a), len(b)
    S = np.zeros((n + 1, m + 1))
    S[:, 0] = -np.arange(n + 1)
    S[0, :] = -np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            S[i, j] = max(S[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1),
                          S[i - 1, j] - 1, S[i, j - 1] - 1)
    i, j, pairs = n, m, []
    while i > 0 and j > 0:
        if S[i, j] == S[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1):
            if a[i - 1] == b[j - 1]:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif S[i, j] == S[i - 1, j] - 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def cleaned_notes(work_id: str) -> list[Note]:
    cache = Path("work") / work_id / "bench_notes.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    from earshot.cleanup import merge_false_repeats
    from earshot.guitar import keep_plucked_notes
    d = Path("work") / work_id
    raw = [Note(**n) for n in json.loads((d / "guitar_notes.json").read_text())["notes"]]
    notes = merge_false_repeats(keep_plucked_notes(raw, d / "guitar.wav"), d / "guitar.wav")
    cache.write_bytes(pickle.dumps(notes))
    return notes


def score(verbose: bool = True) -> dict[str, tuple[float, float, float]]:
    results = {}
    for name, wid, tab, s0, s1, (t0, t1), shift, capo in SONGS:
        ref = parse_tab((UG_DIR / tab).read_text(encoding="utf-8"), s0, s1)
        notes = [n for n in cleaned_notes(wid) if t0 <= n.start < t1]
        fr = fretting.fret_song(notes, capo, shift)
        mine = sorted(fr.notes, key=lambda n: (n.start, -n.string))
        a = [OPEN[s] + f for _, s, f in ref]
        b = [OPEN[n.string] + n.fret for n in mine]
        pairs = align(a, b)
        found = len(pairs) / len(a)
        place = np.mean([(ref[i][1], ref[i][2]) == (mine[j].string, mine[j].fret) for i, j in pairs])
        open_share = np.mean([n.fret == 0 for n in mine])
        ref_open = np.mean([f == 0 for _, _, f in ref])
        results[name] = (found, place, open_share)
        if verbose:
            print(f"  {name:12s} found {found:4.0%}   place {place:4.0%}   "
                  f"open {open_share:4.0%} ({ref_open:.0%})   median fret "
                  f"{np.median([n.fret for n in mine]):.0f} ({np.median([f for *_, f in ref]):.0f})")
    return results


if __name__ == "__main__":
    print("Current weights:", getattr(fretting, "WEIGHTS", "old code"))
    score()
