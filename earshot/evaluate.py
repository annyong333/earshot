"""Test suite: score Earshot against sheet music.

Each file in tests/answer_keys/ is one song's chords from sheet music (see
exile.json for the format). This runs the same piano steps as a real lesson
(earshot.pipeline.piano_steps), using only files already on this PC, scores
the chords, and compares with the last saved scores (tests/scores.json):

    python -m earshot.evaluate           score every song, show changes
    python -m earshot.evaluate --save    ...and save these scores as the new baseline
    python -m earshot.evaluate --guitar  also check the guitar tuning and capo
                                         Earshot picks (tests/guitar_tunings.json; slow),
                                         and score the guitar notes against tabs
                                         (tests/tabs/, see earshot.tabscore), and the
                                         lesson's bar lines against the tabs' bar lines

A chord counts as right when its root and major/minor match the sheet
(sevenths, sus and power chords aside), or when it names the same bass note
as a slash chord on the sheet. Songs whose audio isn't on this PC are skipped.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
KEYS = REPO / "tests" / "answer_keys"
SCORES = REPO / "tests" / "scores.json"
WORK = REPO / "work"
ROOTS = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6,
         "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}


def parse(name: str, transpose: int = 0) -> tuple[int, bool, int | None]:
    """'Dm7/G' -> (root, minor, bass), moved by `transpose` semitones."""
    head, _, bass = name.partition("/")
    root = head[:2] if len(head) > 1 and head[1] in "#b" else head[:1]
    rest = head[len(root):]
    minor = rest.startswith("m") and not rest.startswith("maj")
    move = lambda r: (ROOTS[r] + transpose) % 12
    return move(root), minor, (move(bass) if bass else None)


def right(got, ref: str, transpose: int) -> bool:
    if got is None:
        return False
    root, minor, bass = parse(ref, transpose)
    got_minor = got.quality.startswith("m") and not got.quality.startswith("maj")
    return ((got.root, got_minor) == (root, minor)
            or (bass is not None and got.root == bass)
            or (got.bass is not None and got.bass == root))


def chord_over(chords, t0: float, t1: float):
    """The chord sounding longest between t0 and t1."""
    best, most = None, 0.0
    for c in chords:
        overlap = min(c.end, t1) - max(c.start, t0)
        if overlap > most:
            best, most = c, overlap
    return best


def score_part(part: dict, chords, beats: np.ndarray, transpose: int) -> dict[str, list[bool]]:
    """Line the part up where it fits best (starting within its search window);
    right or wrong for each chord on the sheet, per section."""
    refs = [(s["name"], c) for s in part["sections"] for c in s["chords"].split()]
    step = part["beats_per_chord"]
    lo, hi = part["search_seconds"]
    best = None
    for start in [i for i, b in enumerate(beats) if lo <= b <= hi]:
        ok = []
        for k, (_, ref) in enumerate(refs):
            a, b = start + k * step, start + (k + 1) * step
            got = chord_over(chords, beats[a], beats[b]) if b < len(beats) else None
            ok.append(right(got, ref, transpose))
        if best is None or sum(ok) > sum(best):
            best = ok
    best = best or [False] * len(refs)
    return {name: [o for (n, _), o in zip(refs, best) if n == name]
            for name in dict.fromkeys(n for n, _ in refs)}


def evaluate_song(key: dict) -> dict | None:
    from earshot.checks import check_piano
    from earshot.pipeline import piano_steps
    import soundfile as sf

    wav, song_dir = WORK / f"{key['video']}.wav", WORK / key["video"]
    if not wav.exists() or not song_dir.exists():
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        steps = piano_steps(wav, song_dir, online=False)
    result, every = {}, []
    for part in key["parts"]:
        for name, marks in score_part(part, steps.chords, steps.beats, key["transpose"]).items():
            result[name] = float(np.mean(marks))
            every += marks
    result["whole song"] = float(np.mean(every))
    result["_checks"] = check_piano(steps.notes, steps.beats, steps.chords, sf.info(str(wav)).duration)
    return result


def check_guitar_tunings(old: dict, new: dict) -> list[str]:
    """Run the guitar lesson's tuning-and-capo choice on each song in
    tests/guitar_tunings.json (notes already on this PC) and list mismatches.
    Songs with a tab also get their final notes scored against it; those
    scores go in `new` and are compared with `old`."""
    from earshot import tabscore
    from earshot.fretting import TUNINGS
    from earshot.pipeline import guitar_bar_lines, guitar_stem, guitar_tab

    wrong = []
    for song in json.loads((REPO / "tests" / "guitar_tunings.json").read_text(encoding="utf-8"))["songs"]:
        folder = WORK / song["videoId"]
        if not (folder / "guitar_notes.json").exists():
            print(f"  {song['title']}: skipped (not on this PC)")
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            f, _, _, _ = guitar_tab(guitar_stem(folder.with_suffix(".wav"), folder, online=False), folder)
        got = (f.tuning, f.tuning_shift, f.capo)
        want = (song["tuning"], song["shift"], song["capo"])
        ok = got == want
        print(f"  {song['title']:45s} {'right' if ok else 'WRONG'}: {got[0]} {got[1]:+d}, capo {got[2]}")
        if not ok:
            wrong.append(f"{song['title']}: picked {got}, should be {want}")
        if "tab" in song:
            opens = [p + song["shift"] + song["capo"] for p in TUNINGS[song["tuning"]]]
            text = (REPO / "tests" / "tabs" / song["tab"]).read_text(encoding="utf-8")
            res = tabscore.score(f.notes, tabscore.parse_tab(text, opens))
            key = "guitar: " + song["title"]
            new[key] = {"notes right": res.right, "tab notes found": res.found}
            if folder.with_suffix(".wav").exists():
                with contextlib.redirect_stdout(io.StringIO()):
                    bars = tabscore.bar_check(res, guitar_bar_lines(folder), tabscore.bar_starts(text, opens))
                if bars:   # the tab has bar lines
                    new[key]["tab bars with a bar line"], new[key]["bar lines on a tab bar"] = bars
            for name, share in new[key].items():
                before = old.get(key, {}).get(name)
                change = "" if before is None else f"  (was {before:.0%})" if abs(share - before) > 1e-9 else "  (same)"
                print(f"  {'':45s} {name:24s} {share:5.0%}{change}")
                if before is not None and share < before - 0.005:
                    wrong.append(f"{song['title']}: {name} {before:.0%} -> {share:.0%}")
    return wrong


def main(save: bool = False, guitar: bool = False) -> int:
    old = json.loads(SCORES.read_text()) if SCORES.exists() else {}
    new, worse = {}, []
    for path in sorted(KEYS.glob("*.json")):
        key = json.loads(path.read_text(encoding="utf-8"))
        print(f"\n{key['title']}")
        res = evaluate_song(key)
        if res is None:
            print("  skipped: its audio isn't on this PC (run the song through Earshot first)")
            continue
        checks = res.pop("_checks")
        new[path.stem] = res
        for name, share in res.items():
            before = old.get(path.stem, {}).get(name)
            change = "" if before is None else f"  (was {before:.0%})" if abs(share - before) > 1e-9 else "  (same)"
            print(f"  {name:45s} {share:5.0%}{change}")
            if before is not None and share < before - 1e-9:
                worse.append(f"{key['title']}: {name} {before:.0%} -> {share:.0%}")
        for c in checks:
            print(f"  CHECK: {c}")
    if guitar:
        print()
        print("Guitar tuning and capo")
        worse += check_guitar_tunings(old, new)
    else:   # keep the guitar baseline when only the piano songs ran
        new.update({k: v for k, v in old.items() if k.startswith("guitar: ")})
    print()
    if worse:
        print("WORSE THAN BEFORE:\n  " + "\n  ".join(worse))
    else:
        print("Nothing got worse.")
    if save:
        SCORES.write_text(json.dumps(new, indent=1) + "\n")
        print(f"Saved these scores to {SCORES.relative_to(REPO)}")
    return 1 if worse else 0


if __name__ == "__main__":
    sys.exit(main(save="--save" in sys.argv, guitar="--guitar" in sys.argv))
