"""Score Earshot's fingering against published tabs (Ultimate Guitar).

For each test song: take the notes Earshot already found, choose strings and
frets with the current settings, and line the result up note by note with
one section of the published tab. The section is found in the recording
automatically: the tab's notes are matched against the first part of the song
and Earshot's notes before and after the best-matching stretch are ignored.

The tabs are not stored in the repo: save each one's text into a folder
(file names as in SONGS) and pass that folder, e.g.
    uv run python tools/bench_fretting.py path/to/tabs
Songs whose tab file or transcription is missing are skipped.

Reports, per song:
- found:   share of the published notes Earshot has at the exact pitch
- place:   of those, share on the same string and fret as the published tab
- techniques: published hammer-ons, pull-offs, slides and bends Earshot also marked
  (and how many techniques Earshot marked where the tab has none)
- open:    share of Earshot's matched notes on open strings (published share in brackets)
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

OPEN = {1: 64, 2: 59, 3: 55, 4: 50, 5: 45, 6: 40}
STR_NUM = {"e": 1, "B": 2, "G": 3, "D": 4, "A": 5, "E": 6}

# (name, work id, tab file, section start, section end, (from, to) seconds to search, tuning, capo)
SONGS = [
    ("Little Wing", "35luFxHO5E0", "tab.txt", "[Intro]", "[Verse]", (0, 40), -1, 0),
    ("Fast Car", "JpscHOoGIqQ", "fastcar.txt", "[Intro]", "[Verse]", (0, 30), 0, 2),
    ("Nothing Else", "ozXZnwYTMbs", "nem.txt", "[Intro]", "[Verse]", (0, 80), 0, 0),
    ("Stairway", "X791IzOwt3Q", "stairway.txt", "[Intro]", "[Verse]", (0, 80), 0, 0),
    ("Dust in Wind", "zVokojoF_lY", "dust.txt", "[Intro]", "[Chorus]", (0, 70), 0, 0),
    ("Blackbird", "Man4Xw8Xypo", "blackbird.txt", "[Intro]", "[Fill]", (0, 50), 0, 0),
    # lead parts, high on the neck
    ("NEM solo", "ozXZnwYTMbs", "nem.txt", "[Solo]", "[Outro]", (200, 340), 0, 0),
    ("Stairway solo", "X791IzOwt3Q", "stairway.txt", "[Solo]", "[Outro]", (300, 440), 0, 0),
]


def parse_tab(text: str, start: str, end: str) -> list[tuple[int, int, int, str]]:
    """(order, string, fret, technique) for each note in a section of a text tab.

    technique is "h", "p", "/" or "\\" when the note is reached by a
    hammer-on, pull-off or slide, "b" when the note is bent, else "".
    Bend targets and releases (7b9, 14(16), r15) are not new notes."""
    part = text[text.index(start):text.index(end, text.index(start))]
    lines = [l for l in part.splitlines() if re.match(r"^[eBGDAE]\|", l)]
    out, order = [], 0
    for i in range(0, len(lines) - 5, 6):
        block = lines[i:i + 6]
        width = max(len(l) for l in block)
        block = [l.ljust(width + 2, "-") for l in block]
        for col in range(2, width):
            hit = False
            for l in block:
                m = re.match(r"\d+", l[col:])
                if not m or l[col - 1].isdigit():
                    continue
                before = l[:col].rstrip("-")[-1:]   # releases can sit after dashes
                if l[col - 1] in "b(" or before == "r":
                    continue
                after = l[col + len(m.group()):col + len(m.group()) + 1]
                tech = "b" if after in ("b", "(") else (l[col - 1] if l[col - 1] in "hp/\\" else "")
                out.append((order, STR_NUM[l[0]], int(m.group()), tech))
                hit = True
            order += hit
    return out


def align(a: list[int], b: list[int]) -> list[tuple[int, int]]:
    """Pairs (i, j) of matching pitches, in order. Every note of `a` (the tab)
    takes part, but `b` (Earshot) may have any amount of unmatched music before
    and after the matching stretch."""
    n, m = len(a), len(b)
    S = np.zeros((n + 1, m + 1))
    S[:, 0] = -np.arange(n + 1)          # skipping tab notes costs
    # S[0, :] = 0: skipping Earshot notes before the section is free
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            S[i, j] = max(S[i - 1, j - 1] + (2 if a[i - 1] == b[j - 1] else -1),
                          S[i - 1, j] - 1, S[i, j - 1] - 1)
    i, j = n, int(np.argmax(S[n]))       # ... and after it
    pairs = []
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
    from earshot.guitar import join_bends, keep_plucked_notes
    d = Path("work") / work_id
    raw = [Note(**n) for n in json.loads((d / "guitar_notes.json").read_text())["notes"]]
    notes = merge_false_repeats(keep_plucked_notes(join_bends(raw), d / "guitar.wav"),
                                d / "guitar.wav")
    cache.write_bytes(pickle.dumps(notes))
    return notes


def attacks(work_id: str) -> np.ndarray:
    cache = Path("work") / work_id / "bench_attacks.npy"
    if not cache.exists():
        from earshot.pipeline import pick_attacks
        np.save(cache, pick_attacks(Path("work") / work_id / "guitar.wav"))
    return np.load(cache)


def available(tab_dir: Path):
    for song in SONGS:
        if (tab_dir / song[2]).exists() and (Path("work") / song[1] / "guitar_notes.json").exists():
            yield song


def matched(tab_dir: Path, song) -> tuple[list, list, list[tuple[int, int]]]:
    """(published notes, Earshot's tab notes, aligned index pairs) for one song."""
    name, wid, tab, s0, s1, (t0, t1), shift, capo = song
    ref = parse_tab((tab_dir / tab).read_text(encoding="utf-8"), s0, s1)
    notes = [n for n in cleaned_notes(wid) if t0 <= n.start < t1]
    fr = fretting.fret_song(notes, capo, shift)
    fretting.mark_legato(fr.notes, attacks(wid))
    mine = sorted(fr.notes, key=lambda n: (n.start, -n.string))
    pairs = align([OPEN[r[1]] + r[2] for r in ref], [OPEN[n.string] + n.fret for n in mine])
    return ref, mine, pairs


def score(tab_dir: Path, verbose: bool = True) -> dict[str, tuple]:
    results = {}
    for song in available(tab_dir):
        ref, mine, pairs = matched(tab_dir, song)
        found = len(pairs) / len(ref)
        place = float(np.mean([(ref[i][1], ref[i][2]) == (mine[j].string, mine[j].fret)
                               for i, j in pairs]))
        tech = [(ref[i][3], mine[j]) for i, j in pairs if ref[i][3]]
        caught = sum(1 for t, n in tech if (n.bend if t == "b" else n.technique == t
                                            or (t in "/\\" and n.technique in ("/", "\\"))))
        false_marks = sum(1 for i, j in pairs if not ref[i][3]
                          and (mine[j].technique or mine[j].bend))
        results[song[0]] = (found, place, caught / len(tech) if tech else None)
        if verbose:
            used = [mine[j] for _, j in pairs]
            print(f"  {song[0]:12s} notes {len(ref):4d}   found {found:4.0%}   place {place:4.0%}   "
                  f"open {np.mean([n.fret == 0 for n in used]):4.0%} "
                  f"({np.mean([r[2] == 0 for r in ref]):.0%})   median fret "
                  f"{np.median([n.fret for n in used]):.0f} ({np.median([r[2] for r in ref]):.0f})   "
                  f"[{mine[pairs[0][1]].start:.0f}-{mine[pairs[-1][1]].start:.0f} s]   "
                  f"techniques {caught}/{len(tech)} (+{false_marks} wrong)")
    if verbose and results:
        print(f"  {'average':12s}            found {np.mean([r[0] for r in results.values()]):4.0%}"
              f"   place {np.mean([r[1] for r in results.values()]):4.0%}")
    return results


if __name__ == "__main__":
    print("Current weights:", getattr(fretting, "WEIGHTS", "old code"))
    score(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."))
