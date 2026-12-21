"""Score Earshot's piano sheet music against published sheet music.

The answer keys come from github.com/jkleinne/PianoSheets: solo piano pieces
whose recordings are on YouTube (the composer's own recordings, or YouTube
pianists playing their own arrangements). Each sheet is downloaded and
turned into MusicXML on this PC:
- Overture files (.ove) hold the exact notes; MuseScore 3 converts them.
- PDFs are read by Audiveris (sheet-music recognition). Its reading can
  have mistakes of its own, so check a PDF song's answer key before
  trusting its score (render it and compare page one with the PDF).
Neither the sheets nor the MusicXML go in this repo (the arrangements are
copyrighted); they're kept in work/piano_refs/, which git ignores.

Earshot's side uses what's already on this PC (the song must have been
through the piano pipeline once, so its Transkun notes are cached); the
notation steps are re-run with the current code, so a change to
earshot/notation.py shows up straight away:
    uv run python tools/bench_piano.py            # all songs
    uv run python tools/bench_piano.py "Love Me"  # one song

The recording and the sheet are lined up automatically (dynamic time
warping on which notes sound when), since the performer's tempo drifts and
Earshot's beats needn't be the sheet's quarter notes. Reports, per song:
- heard:   share of the sheet's notes that Transkun heard (right key, within
           0.1 s of where the sheet puts them); "extra" = heard notes not in
           the sheet. This part is the note detector's, not Earshot's.
- written: the same for the notes Earshot writes in its sheet music
- hands:   of the written notes that match, share on the same staff
           (treble = right hand, bass = left hand) as the published sheet
- rhythm:  share of the gaps between consecutive matched notes that are
           written the same length as in the published sheet
- bars:    share of matched notes written at the same spot in the bar
           (so the bar lines fall where the published sheet's do)
- key / meter: Earshot's key signature and time signature, and the sheet's
"""
from __future__ import annotations

import bisect
import os
import subprocess
import sys
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earshot.notation import beats_to_time, build_score, split_hands  # noqa: E402
from earshot.pipeline import WORK, piano_steps  # noqa: E402
from earshot.pipeline import notes_from_transkun  # noqa: E402

REPO = "https://raw.githubusercontent.com/jkleinne/PianoSheets/master/"
REFS = WORK / "piano_refs"
MUSESCORE = os.environ.get("MUSESCORE", r"C:\Program Files\MuseScore 3\bin\MuseScore3.exe")
AUDIVERIS = os.environ.get("AUDIVERIS", r"C:\Program Files\Audiveris\Audiveris.exe")

# (name, YouTube id of the recording, path of the sheet in the PianoSheets repo)
SONGS = [
    ("River Flows In You", "92IlKBhKbWM", "Yiruma/Yiruma - River Flows In You.ove"),
    ("Kiss The Rain", "I0et_hDtfxY", "Yiruma/Yiruma - Kiss The Rain.ove"),
    ("Love Me", "9h0DSR-_NWA", "Yiruma/Yiruma - Love Me.ove"),
    # Vkgoeswild's rock covers: solo piano, the sheets are her own arrangements
    ("Bohemian Rhapsody", "rptV6K7nqu0", "Vika Yermalova (Vkgoeswild)/Bohemian Raphsody.pdf"),
    ("Comfortably Numb", "sq1TTCi9RVA", "Vika Yermalova (Vkgoeswild)/Comfortably Numb.pdf"),
    ("Echoes", "FI0fyOaD94Y", "Vika Yermalova (Vkgoeswild)/Echoes.pdf"),
]
# Kiss The Rain's recording only matches ~60% of its sheet even before Earshot
# (likely a different performance); read its scores with that in mind.


# ---- the answer key ----------------------------------------------------------

def reference_xml(sheet: str) -> Path:
    """Download one sheet and convert it to MusicXML (once; cached)."""
    REFS.mkdir(parents=True, exist_ok=True)
    src = REFS / Path(sheet).name
    if not src.exists():
        urllib.request.urlretrieve(REPO + urllib.parse.quote(sheet), src)
    if src.suffix.lower() == ".ove":
        out = src.with_suffix(".musicxml")
        if not out.exists():
            subprocess.run([MUSESCORE, "-o", str(out), str(src)], check=True,
                           capture_output=True, timeout=300)
        return out
    out = REFS / (src.stem + ".mxl")
    if not out.exists():
        subprocess.run([AUDIVERIS, "-batch", "-export", "-output", str(REFS), "--", str(src)],
                       check=True, capture_output=True, timeout=1800)
    return out


@dataclass
class RefNote:
    pitch: int
    q: float        # onset, in quarter notes from the start
    in_bar: float   # onset, in quarter notes from the start of its bar
    staff: int      # 0 = treble (right hand), 1 = bass (left hand)


@dataclass
class Reference:
    notes: list[RefNote]
    sharps: int
    bar_quarters: float   # the first time signature's bar length, in quarters
    meter: str


def load_reference(xml: Path) -> Reference:
    import music21

    s = music21.converter.parse(str(xml))
    try:
        s = s.expandRepeats()
    except Exception as e:   # D.S./coda marks music21 can't follow: score as written
        print(f"  (repeats not expanded: {e})")
    s = s.stripTies()
    notes = []
    for staff, part in enumerate(s.parts[:2]):
        bars = list(part.getElementsByClass("Measure"))
        starts = [float(m.getOffsetInHierarchy(part)) for m in bars]
        for n in part.flatten().notes:
            if n.duration.isGrace:
                continue
            q = float(n.offset)
            i = max(bisect.bisect_right(starts, q + 1e-6) - 1, 0)
            for p in n.pitches:
                notes.append(RefNote(p.midi, q, q - starts[i], staff))
    ts = s.recurse().getElementsByClass("TimeSignature").first()
    ks = s.recurse().getElementsByClass("KeySignature").first()
    return Reference(sorted(notes, key=lambda n: (n.q, n.pitch)), ks.sharps if ks else 0,
                     float(ts.barDuration.quarterLength) if ts else 4.0,
                     ts.ratioString if ts else "4/4")


# ---- lining the sheet up with the recording ---------------------------------

def _features(onsets: np.ndarray, pitches: np.ndarray, step: float, length: int) -> np.ndarray:
    """Which keys are struck in each frame (exact key, plus its pitch class so
    an octave slip still counts a little), blurred over neighbouring frames so
    a slightly early or late note still lines up."""
    f = np.zeros((128 + 12, length))
    for a, p in zip(onsets, pitches):
        i = int(round(a / step))
        if i < length:
            f[p, i] += 1.0
            f[128 + p % 12, i] += 0.5
    f = f + 0.5 * np.roll(f, 1, axis=1) + 0.5 * np.roll(f, -1, axis=1)
    return f / (np.linalg.norm(f, axis=0, keepdims=True) + 1e-9)


def align(ref: Reference, heard: list) -> callable:
    """A function from the sheet's quarter-note positions to seconds in the
    recording, found by dynamic time warping and then smoothed on the notes
    that clearly match."""
    import librosa

    q_step, t_step = 0.125, 0.04
    rq = np.array([n.q for n in ref.notes])
    A = _features(rq, np.array([n.pitch for n in ref.notes]), q_step, int(rq.max() / q_step) + 2)
    ht = np.array([n.start for n in heard])
    B = _features(ht, np.array([n.pitch for n in heard]), t_step, int(ht.max() / t_step) + 2)
    # cosine distance; a silent frame against anything costs 1
    _, path = librosa.sequence.dtw(C=1.0 - A.T @ B)
    path = path[::-1]
    qs, ts = path[:, 0] * q_step, path[:, 1] * t_step
    uq = np.unique(qs)
    tmed = np.array([np.median(ts[qs == q]) for q in uq])
    rough = lambda q: np.interp(q, uq, tmed)   # noqa: E731

    # refine: match notes loosely, follow the matches' own timing, and repeat
    # more tightly (the performer's rubato is finer than the warping's frames)
    fn = rough
    for tol, k in ((0.35, 12), (0.2, 6), (0.12, 3)):
        pairs = match(ref.notes, heard, fn, tol)
        if len(pairs) < 20:
            break
        q = np.array([ref.notes[i].q for i, _ in pairs])
        t = np.array([heard[j].start for _, j in pairs])
        order = np.argsort(q, kind="stable")
        q, t = q[order], t[order]
        # running median of the offset over ~2k+1 matched notes
        off = t - fn(q)
        tm = np.array([np.median(off[max(0, i - k):i + k + 1]) for i in range(len(q))])
        fn = (lambda prev, q, tm: lambda x: prev(x) + np.interp(x, q, tm))(fn, q, tm)
    return fn


def match(ref_notes: list[RefNote], played: list, to_time, tol: float) -> list[tuple[int, int]]:
    """One-to-one pairs (sheet note, played note) with the same key, closest first."""
    by_pitch: dict[int, list[int]] = {}
    for j, n in enumerate(played):
        by_pitch.setdefault(n.pitch, []).append(j)
    cands = []
    for i, r in enumerate(ref_notes):
        t = float(to_time(r.q))
        for j in by_pitch.get(r.pitch, []):
            d = abs(played[j].start - t)
            if d <= tol:
                cands.append((d, i, j))
    used_i, used_j, pairs = set(), set(), []
    for _, i, j in sorted(cands):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            pairs.append((i, j))
    return pairs


# ---- scoring -------------------------------------------------------------

@dataclass
class Played:   # a written note, timed back to the recording
    pitch: int
    start: float
    pos: float     # in beats from the first bar line
    right: bool


def score_song(name: str, vid: str, sheet: str) -> dict | None:
    song_dir = WORK / vid
    wav = WORK / f"{vid}.wav"
    if not (song_dir / "beats.json").exists() or not wav.exists():
        print(f"{name}: skipped (run the piano pipeline on {vid} first)")
        return None
    ref = load_reference(reference_xml(sheet))
    steps = piano_steps(wav, song_dir, online=False)
    # what the note detector heard, before Earshot's clean-up: Transkun's
    # notes when MVSEP's piano track was used, else Earshot's own detector's
    tk = song_dir / "piano_transkun.mid"
    raw_midi = tk if steps.stem.name == "piano_mvsep.wav" and tk.exists() \
        else song_dir / f"{steps.stem.stem}_raw.mid"
    score, placed, (beats, first) = build_score(steps.notes, steps.beats, name, steps.pedals,
                                                chords=steps.chords, downbeats=steps.downbeats)
    right, _ = split_hands(placed)
    right_ids = {id(p) for p in right}
    per_bar = score.parts[0].recurse().getElementsByClass("TimeSignature")[0].numerator
    sharps = score.parts[0].recurse().getElementsByClass("KeySignature")[0].sharps
    written = [Played(p.pitch, beats_to_time(p.start + first, beats), p.start, id(p) in right_ids)
               for p in placed]

    raw = notes_from_transkun(raw_midi)   # (just reads the MIDI file's notes)
    to_time = align(ref, steps.notes)
    out = {"song": name, "detector": "Transkun" if raw_midi == tk else "Earshot's own",
           "read_from_pdf": sheet.lower().endswith(".pdf")}
    for label, played, tol in (("heard", raw, 0.1), ("kept", steps.notes, 0.1),
                               ("written", written, 0.15)):
        pairs = match(ref.notes, played, to_time, tol)
        out[label] = (len(pairs) / len(ref.notes), 1 - len(pairs) / max(len(played), 1))
    pairs = sorted(match(ref.notes, written, to_time, 0.15), key=lambda ij: ref.notes[ij[0]].q)

    # Earshot beats per sheet quarter note (a beat may be an eighth or a half)
    gaps = [(written[j2].pos - written[j1].pos, ref.notes[i2].q - ref.notes[i1].q)
            for (i1, j1), (i2, j2) in zip(pairs, pairs[1:]) if ref.notes[i2].q - ref.notes[i1].q >= 0.5]
    ratio = float(np.median([w / q for w, q in gaps])) if gaps else 1.0
    ratio = min((0.5, 1.0, 2.0), key=lambda r: abs(np.log(ratio / r)))
    out["ratio"] = ratio

    out["hands"] = np.mean([written[j].right == (ref.notes[i].staff == 0) for i, j in pairs])
    steps_ok = [abs((written[j2].pos - written[j1].pos) - ratio * (ref.notes[i2].q - ref.notes[i1].q)) < 0.02
                for (i1, j1), (i2, j2) in zip(pairs, pairs[1:])
                if ref.notes[i2].q > ref.notes[i1].q and ref.notes[i2].q - ref.notes[i1].q <= 4]
    out["rhythm"] = float(np.mean(steps_ok)) if steps_ok else 0.0
    # where in the bar: Earshot's spot against the sheet's, in Earshot's beats
    shifts = Counter(round((written[j].pos - ratio * ref.notes[i].in_bar) % per_bar, 2) % per_bar
                     for i, j in pairs)
    out["bars"] = shifts.get(0.0, 0) / max(len(pairs), 1)
    common, n = shifts.most_common(1)[0] if shifts else (0.0, 0)
    out["bar_shift"] = (common, n / max(len(pairs), 1))
    out["meter"] = (f"{per_bar}/4", ref.meter, ratio * ref.bar_quarters)
    out["key"] = (sharps, ref.sharps)
    return out


def report(r: dict) -> None:
    pct = lambda x: f"{x:.0%}"   # noqa: E731
    print(f"\n{r['song']} (notes heard by {r['detector']} detector)")
    for k in ("heard", "kept", "written"):
        print(f"  {k:8s} {pct(r[k][0])} of the sheet's notes, {pct(r[k][1])} extra")
    meter, ref_meter, bar_beats = r["meter"]
    print(f"  hands    {pct(r['hands'])} on the right staff")
    print(f"  rhythm   {pct(r['rhythm'])} of note-to-note gaps written right "
          f"(an Earshot beat = {1 / r['ratio']:g} of the sheet's quarter notes)")
    shift, share = r["bar_shift"]
    print(f"  bars     {pct(r['bars'])} of notes at the sheet's spot in the bar"
          + (f" (most common: {shift:g} beats off, {pct(share)})" if shift else ""))
    print(f"  meter    Earshot {meter}, sheet {ref_meter} (= {bar_beats:g} Earshot beats a bar)")
    print(f"  key      Earshot {r['key'][0]:+d} sharps, sheet {r['key'][1]:+d}")
    if r["read_from_pdf"]:
        print("  (sheet read from a PDF: its note lengths are often misread, so trust\n"
              "   notes and hands more than rhythm and bars)")


def main(names: list[str]) -> None:
    results = []
    for name, vid, sheet in SONGS:
        if names and name not in names:
            continue
        r = score_song(name, vid, sheet)
        if r:
            report(r)
            results.append(r)
    if len(results) > 1:
        print("\nAverages: written "
              f"{np.mean([r['written'][0] for r in results]):.0%} found / "
              f"{np.mean([r['written'][1] for r in results]):.0%} extra, hands "
              f"{np.mean([r['hands'] for r in results]):.0%}, rhythm "
              f"{np.mean([r['rhythm'] for r in results]):.0%}, bars "
              f"{np.mean([r['bars'] for r in results]):.0%}")


if __name__ == "__main__":
    main(sys.argv[1:])
