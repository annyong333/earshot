"""Turn timed notes plus a beat grid into a readable piano score.

Steps:
1. Drop "ghost" notes (very quiet and very short), which are usually leftovers
   of other instruments that the separation step didn't fully remove.
2. Clean up the beat grid (merge beats that are too close, fill gaps).
3. Choose the time signature: the bar length whose bar lines best line up with
   strong, low chord attacks.
4. Snap every note to the nearest sixteenth or triplet position within its beat.
5. Split notes between the hands and write a two-staff score with music21.
6. Print the chord names above the right hand, as in a songbook.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from music21 import (chord, clef, expressions, harmony, key, layout, meter, metadata,
                     note, stream,
                     tempo, tie)

from earshot.chords import Chord
from earshot.piano import Note, Pedal

# Positions inside a beat we allow notes to land on (in beats).
STRAIGHT = [0, 1 / 4, 1 / 2, 3 / 4, 1]
TRIPLET = [0, 1 / 3, 2 / 3, 1]
EIGHTHS = [0, 1 / 2, 1]
# A beat is written in plain eighth notes unless sixteenths fit clearly better
# (by more than this many beats per note, about 1/12 of a beat). Players
# rarely place notes exactly, and a score full of sixteenths is hard to read.
EIGHTH_SLACK = 0.08
# A gap shorter than this (in beats) before the next note is filled by holding
# the note on, instead of writing a tiny rest.
FILL_GAP = 0.5


def drop_ghost_notes(notes: list[Note], min_velocity: int = 35,
                     min_length: float = 0.12) -> list[Note]:
    """Remove notes that are extremely short, quiet and short, or quiet and very
    low (very low quiet notes are usually bass guitar leaking into the piano)."""
    keep = []
    for n in notes:
        length = n.end - n.start
        if length < 0.04:
            continue
        if n.velocity < min_velocity and length < min_length:
            continue
        if n.velocity < 40 and n.pitch < 48:
            continue
        keep.append(n)
    return keep


def clean_beats(beats: np.ndarray) -> np.ndarray:
    """Merge beats that are far too close together and fill in missing beats."""
    if len(beats) < 3:
        return beats
    gap = float(np.median(np.diff(beats)))
    out = [beats[0]]
    for b in beats[1:]:
        while b - out[-1] > 1.6 * gap:  # missing beat(s): fill at the usual spacing
            out.append(out[-1] + gap)
        if b - out[-1] >= 0.6 * gap:  # skip beats that crowd the previous one
            out.append(b)
    return np.asarray(out)


def beat_accents(notes: list[Note], beats: np.ndarray) -> np.ndarray:
    """How strongly each beat is "hit": loud attacks, weighted toward low notes."""
    acc = np.zeros(len(beats))
    gap = float(np.median(np.diff(beats)))
    for n in notes:
        i = int(np.argmin(np.abs(beats - n.start)))
        if abs(beats[i] - n.start) < 0.2 * gap:
            low = 2.0 if n.pitch < 55 else 1.0
            acc[i] += low * n.velocity / 127
    return acc


def tracker_meter(beats: np.ndarray, downbeats: np.ndarray | None,
                  most: float = 0.5) -> int | None:
    """2 if most of the beat tracker's own bars are two or four beats long (and
    at least twice as many as are three or six), 3 the other way round, None
    if its bars are too uneven to say. (Its bars can wander by a beat here and
    there; Love Me's were 2 or 4 beats long 53% of the time, 3 or 6 19%.)"""
    if downbeats is None or len(downbeats) < 8:
        return None
    per = Counter(np.diff(np.searchsorted(beats, downbeats)).tolist())
    total = sum(per.values())
    twos, threes = (per[2] + per[4]) / total, (per[3] + per[6]) / total
    if twos >= most and twos >= 2 * threes:
        return 2
    if threes >= most and threes >= 2 * twos:
        return 3
    return None


def choose_meter(notes: list[Note], beats: np.ndarray,
                 chords: list[Chord] | None = None,
                 downbeats: np.ndarray | None = None) -> tuple[int, int]:
    """Return (beats per bar, index of the first downbeat).

    Loud low attacks show where the strong beats are, but in 4/4 beats 1 and 3
    often hit equally hard. Chords settle it: a chord that lasts a whole bar
    starts on beat 1, so the bar start that more of the chord time hangs from
    wins between the two.

    Whether bars are in twos or threes is taken from the beat tracker's bars
    when they're steady: in slow arpeggiated piano the accents alone made
    Yiruma's Love Me 6/4 (it's 4/4), while the tracker's bars were steadily
    two beats long."""
    acc = beat_accents(notes, beats)

    def best_phase(per_bar):
        # Contrast between bar starts and other beats. Longer bars get a tiny
        # bonus, so a 6-beat pattern isn't written as two 3-beat bars.
        return max(((acc[p::per_bar].mean() - np.delete(acc, np.s_[p::per_bar]).mean())
                    / (acc.mean() + 1e-9) + 0.02 * per_bar, p) for p in range(per_bar))

    # First: do the strong beats come every 2 or every 3? That is a clear
    # call. Whether bars are 2 or 4 beats long (or 3 or 6) is not, since in a
    # ballad beats 1 and 3 hit about equally hard; when 2, 4 and 6 were all
    # compared at once, small changes flipped Grapefruit Moon between 2/4,
    # 4/4 and 6/4. So twos are written as 4/4 (2/4 songs are rare and read
    # fine that way), and threes as 3/4 or 6/4, whichever fits better.
    two, three = best_phase(2), best_phase(3)
    told = tracker_meter(beats, downbeats)
    if (three[0] > two[0] if told is None else told == 3):
        six = best_phase(6)
        per_bar, phase = (6, six[1]) if six[0] > three[0] else (3, three[1])
    else:
        per_bar = 4
        p = two[1]
        phase = p if acc[p::4].mean() >= acc[p + 2::4].mean() else p + 2
    if chords and per_bar == 4:
        weight = np.zeros(4)
        for c in chords:
            a, b = time_to_beats(c.start, beats), time_to_beats(c.end, beats)
            weight[int(round(a)) % 4] += min(b - a, 4.0)
        other = (phase + 2) % 4
        if weight[other] > 1.2 * weight[phase]:
            phase = other
    return per_bar, phase


def time_to_beats(t: float, beats: np.ndarray) -> float:
    """Convert seconds to a (fractional) beat number using the beat grid."""
    if t <= beats[0]:
        return (t - beats[0]) / (beats[1] - beats[0])
    if t >= beats[-1]:
        return len(beats) - 1 + (t - beats[-1]) / (beats[-1] - beats[-2])
    i = int(np.searchsorted(beats, t)) - 1
    return i + (t - beats[i]) / (beats[i + 1] - beats[i])


def _snap_to(pos: float, grid: list[float]) -> float:
    whole = np.floor(pos)
    frac = pos - whole
    return float(whole + min(grid, key=lambda g: abs(g - frac)))


SIXTEENTH_SONG = 0.2   # share of beats in sixteenths that marks a sixteenth-note song
EIGHTH_MOST_MOVE = 0.15  # in such a song, eighths may not move a note further (in beats)


def choose_beat_grids(positions: list[float], eighth_most_move: float = 1.0
                      ) -> dict[int, list[float]]:
    """Pick one grid (eighths, sixteenths or triplets) for each beat, so rhythms
    within a beat are never a confusing mix. Triplets must fit clearly better to
    be chosen, and sixteenths must fit clearly better than plain eighths.
    `eighth_most_move`: eighths are only used if no note moves further than
    this (in beats); a note on a sixteenth would move 0.25."""
    by_beat: dict[int, list[float]] = {}
    for pos in positions:
        by_beat.setdefault(int(np.floor(pos)), []).append(pos)
    grids = {}
    for b, ps in by_beat.items():
        err_s = sum(abs(_snap_to(p, STRAIGHT) - p) for p in ps)
        err_t = sum(abs(_snap_to(p, TRIPLET) - p) for p in ps)
        err_e = sum(abs(_snap_to(p, EIGHTHS) - p) for p in ps)
        worst_e = max(abs(_snap_to(p, EIGHTHS) - p) for p in ps)
        if err_t < 0.6 * err_s or (_merges(ps, STRAIGHT) and not _merges(ps, TRIPLET)):
            grids[b] = TRIPLET
        elif (err_e <= err_s + EIGHTH_SLACK * len(ps) and not _merges(ps, EIGHTHS)
              and worst_e <= eighth_most_move):
            grids[b] = EIGHTHS
        else:
            grids[b] = STRAIGHT
    return grids


def _merges(ps: list[float], grid: list[float], apart: float = 0.3) -> bool:
    """Would this grid put two clearly separate notes on the same spot? (Plain
    eighths wrote Grapefruit Moon's quick A and Ab together on one half-beat.)"""
    slots: dict[float, list[float]] = {}
    for p in ps:
        slots.setdefault(_snap_to(p, grid), []).append(p)
    return any(max(v) - min(v) > apart for v in slots.values())


def snap(pos: float, grids: dict[int, list[float]]) -> float:
    return _snap_to(pos, grids.get(int(np.floor(pos)), STRAIGHT))


@dataclass
class Placed:
    pitch: int
    start: float   # in beats from the first downbeat
    end: float
    velocity: int


def place_notes(notes: list[Note], beats: np.ndarray, first_downbeat: int
                ) -> list[Placed]:
    starts = [time_to_beats(n.start, beats) for n in notes]
    grids = choose_beat_grids(starts)
    # Rounding the odd sixteenth to an eighth keeps mostly-eighth music easy to
    # read (Grapefruit Moon's published arrangement writes those as eighths).
    # But when the music already runs in sixteenths (Oh My Mother: a steady
    # stream of notes a sixteenth apart), rounding them moves notes a whole
    # sixteenth from where they were played, so there it isn't allowed.
    if grids and np.mean([g is STRAIGHT for g in grids.values()]) >= SIXTEENTH_SONG:
        grids = choose_beat_grids(starts, EIGHTH_MOST_MOVE)
    placed = []
    for n, raw in zip(notes, starts):
        s = snap(raw, grids) - first_downbeat
        e = snap(time_to_beats(n.end, beats), grids) - first_downbeat
        if e - s < 0.25:
            e = s + 0.25
        if s < 0:
            continue  # pickup notes before the first bar: skipped for now
        placed.append(Placed(n.pitch, s, e, n.velocity))
    return placed


def split_hands(placed: list[Placed], window: float = 2.0, reach: int = 16
                ) -> tuple[list[Placed], list[Placed]]:
    """Give the left hand the bass note and whatever sits within comfortable reach
    above it (about a tenth), judged every couple of beats; the right hand gets
    the rest. Very low notes always go left, high notes always go right."""
    right, left = [], []
    by_window: dict[int, list[Placed]] = {}
    for p in placed:
        by_window.setdefault(int(p.start // window), []).append(p)
    for group in by_window.values():
        bass = min(p.pitch for p in group)
        for p in group:
            if p.pitch < 48 or (p.pitch <= bass + reach and p.pitch < 60):
                left.append(p)
            else:
                right.append(p)
    return right, left


def _hand_stream(placed: list[Placed], total_beats: float) -> stream.Part:
    """One line per hand: notes starting together become a chord; each chord lasts
    until the next chord starts (or until its notes end, followed by a rest)."""
    part = stream.Part()
    onsets = sorted({p.start for p in placed})
    for i, t in enumerate(onsets):
        group = [p for p in placed if p.start == t]
        nxt = onsets[i + 1] if i + 1 < len(onsets) else total_beats
        end = max(p.end for p in group)
        if nxt - end <= FILL_GAP:   # hold on rather than write a tiny rest
            end = nxt
        dur = min(end, nxt) - t
        if dur <= 0:
            continue
        pitches = sorted({p.pitch for p in group})
        pieces = _split_at_beats(Fraction(t).limit_denominator(12),
                                 Fraction(t + dur).limit_denominator(12))
        for j, (a, b) in enumerate(pieces):
            el = note.Note(pitches[0]) if len(pitches) == 1 else chord.Chord(pitches)
            el.quarterLength = b - a
            if len(pieces) > 1:
                kind = "start" if j == 0 else "stop" if j == len(pieces) - 1 else "continue"
                el.tie = tie.Tie(kind)
            part.insert(a, el)
    return part


def _split_at_beats(a: Fraction, b: Fraction) -> list[tuple[Fraction, Fraction]]:
    """If a note starts or ends on a triplet position, cut it at the beat lines
    (to be tied back together), so each piece is a simple, readable value instead
    of an odd value like 11/12 of a beat."""
    if a.denominator in (1, 2, 4) and b.denominator in (1, 2, 4):
        return [(a, b)]
    cuts = [a] + [Fraction(x) for x in range(int(a) + 1, int(np.ceil(b)))] + [b]
    return [(x, y) for x, y in zip(cuts, cuts[1:]) if y > x]


MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)  # natural minor
TONIC_NAMES = ["C", "C#", "D", "E-", "E", "F", "F#", "G", "A-", "A", "B-", "B"]


def detect_key(notes: list[Note]) -> key.Key:
    """Pick the key a musician would: first, the keys whose scale covers the most
    sounding time; among near-ties, the one whose home note the bass rests on most."""
    total = np.zeros(12)
    bass = np.zeros(12)
    for n in notes:
        length = n.end - n.start
        total[n.pitch % 12] += length
        if n.pitch < 55:
            bass[n.pitch % 12] += length
    candidates = []
    for tonic in range(12):
        for mode, scale in (("major", MAJOR_SCALE), ("minor", MINOR_SCALE)):
            fit = sum(total[(tonic + i) % 12] for i in scale) / total.sum()
            candidates.append((fit, tonic, mode))
    best_fit = max(c[0] for c in candidates)
    close = [c for c in candidates if c[0] >= best_fit - 0.02]
    # Among near-ties, prefer the tonic the bass dwells on (plus its third,
    # which separates a major key from its relative minor).
    def bass_weight(c):
        _, tonic, mode = c
        third = 4 if mode == "major" else 3
        return bass[tonic] + 0.5 * total[(tonic + third) % 12]
    _, tonic, mode = max(close, key=bass_weight)
    name = TONIC_NAMES[tonic]
    return key.Key(name if mode == "major" else name.lower(), mode)


def beats_to_time(pos: float, beats: np.ndarray) -> float:
    """Inverse of time_to_beats: a (fractional) beat number back to seconds."""
    i = int(np.clip(np.floor(pos), 0, len(beats) - 2))
    return float(beats[i] + (pos - i) * (beats[i + 1] - beats[i]))


def write_performance_midi(placed: list[Placed], grid: tuple[np.ndarray, int],
                           out: Path, pedals: list[Pedal] | None = None) -> Path:
    """MIDI of the written (snapped) notes, timed to the performance's beats,
    plus the sustain pedal exactly as it was played."""
    import pretty_midi

    beats, first = grid
    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0, name="Piano")
    for p in placed:
        start = beats_to_time(p.start + first, beats)
        end = beats_to_time(p.end + first, beats)
        piano.notes.append(pretty_midi.Note(p.velocity, p.pitch, start, max(end, start + 0.05)))
    # A key can't be held while it is struck again. If two notes on one key
    # overlap, the first one's release would silence the second, so the
    # first lets go just as the second is struck.
    # The same key written twice at once (in both staves) is played once.
    piano.notes.sort(key=lambda n: (n.pitch, n.start, -n.end))
    kept: list = []
    for n in piano.notes:
        a = kept[-1] if kept else None
        if a and a.pitch == n.pitch and n.start - a.start < 0.03:
            continue
        if a and a.pitch == n.pitch and n.start < a.end:
            a.end = max(n.start - 0.01, a.start + 0.02)
        kept.append(n)
    piano.notes = sorted(kept, key=lambda n: n.start)
    for ped in pedals or []:
        piano.control_changes.append(pretty_midi.ControlChange(64, 127, ped.start))
        piano.control_changes.append(pretty_midi.ControlChange(64, 0, ped.end))
    pm.instruments.append(piano)
    pm.write(str(out))
    return out


def add_pedal_marks(part: stream.Part, pedals: list[Pedal], beats: np.ndarray,
                    first: int) -> None:
    """Write "Ped." where the pedal goes down and "*" where it comes up, under
    the bass staff, snapped to the nearest eighth note. When the pedal is
    changed all the time (more than once every two bars), one instruction at the
    start reads far better than a mark under every chord."""
    used = [p for p in pedals if time_to_beats(p.start, beats) >= first]
    bars = (time_to_beats(used[-1].end, beats) - first) / 4 if used else 0
    if bars and len(used) > bars / 2:
        down = max(0.0, round(time_to_beats(used[0].start, beats) * 2) / 2 - first)
        mark = expressions.TextExpression("With pedal, changing with the chords")
        mark.placement = "below"
        mark.style.fontStyle = "italic"
        part.insert(down, mark)
        return
    for ped in pedals:
        down = round(time_to_beats(ped.start, beats) * 2) / 2 - first
        up = round(time_to_beats(ped.end, beats) * 2) / 2 - first
        if down < 0 or up <= down:
            continue
        for pos, text in ((down, "Ped."), (up, "*")):
            mark = expressions.TextExpression(text)
            mark.placement = "below"
            mark.style.fontStyle = "italic"
            part.insert(pos, mark)


def chord_symbols(chords: list[Chord], beats: np.ndarray, first: int
                  ) -> list[tuple[float, harmony.ChordSymbol]]:
    """Chord names placed on the nearest half beat, one per change."""
    out: list[tuple[float, harmony.ChordSymbol]] = []
    last = None
    for c in chords:
        pos = round(time_to_beats(c.start, beats) * 2) / 2 - first
        name = c.name()
        if pos < 0 or name == last or (out and pos <= out[-1][0]):
            continue
        sym = harmony.ChordSymbol(name.replace("b", "-"))
        out.append((pos, sym))
        last = name
    return out


def drop_empty_voices(score: stream.Score) -> None:
    """music21 sometimes splits a bar into two voices, the real notes plus a
    second voice that is one whole-bar rest (it happens with chord names in the
    bar). That prints stray rests over the music, and Verovio, reading the
    first voice as "voice 0", plays the two one after the other, so every bar
    lasted twice as long in its timing. Remove rest-only voices, then fold a
    lone remaining voice back into the bar."""
    for part in score.parts:
        for m in part.getElementsByClass(stream.Measure):
            voices = list(m.voices)
            if len(voices) < 2:
                continue
            rests_only = [v for v in voices if all(isinstance(e, note.Rest) for e in v.notesAndRests)]
            if len(rests_only) == len(voices):   # an empty bar: keep one rest
                rests_only = rests_only[1:]
            for v in rests_only:
                m.remove(v)
            m.flattenUnnecessaryVoices(inPlace=True)
            for i, v in enumerate(m.voices):   # MusicXML voices count from 1
                v.id = str(i + 1)


def build_score(notes: list[Note], beats: np.ndarray, title: str,
                pedals: list[Pedal] | None = None, bpm: float | None = None,
                chords: list[Chord] | None = None, downbeats: np.ndarray | None = None
                ) -> tuple[stream.Score, list[Placed], tuple[np.ndarray, int]]:
    """Returns the score, the snapped notes, and (beat grid, first downbeat index).
    `downbeats`: the beat tracker's bar lines (seconds), to tell twos from threes."""
    notes = drop_ghost_notes(notes)
    beats = clean_beats(beats)
    per_bar, first = choose_meter(notes, beats, chords, downbeats)
    placed = place_notes(notes, beats, first)
    total = float(np.ceil(max(p.end for p in placed) / per_bar) * per_bar)
    right, left = split_hands(placed)

    score = stream.Score()
    score.metadata = metadata.Metadata(title=title, composer="Transcribed by Earshot")
    if bpm is None:
        bpm = 60 / float(np.median(np.diff(beats)))
    for hand, clef_obj in ((right, clef.TrebleClef()), (left, clef.BassClef())):
        part = _hand_stream(hand, total)
        part.insert(0, clef_obj)
        part.insert(0, meter.TimeSignature(f"{per_bar}/4"))
        if clef_obj.sign == "F" and pedals:
            add_pedal_marks(part, pedals, beats, first)
        if clef_obj.sign == "G" and chords:
            for pos, sym in chord_symbols(chords, beats, first):
                part.insert(pos, sym)
        score.insert(0, part)
    # Key signature from the pitches, shared by both staves.
    k = detect_key(notes)
    for i, part in enumerate(score.parts):
        part.insert(0, key.KeySignature(k.sharps))
        if i == 0:
            part.insert(0, tempo.MetronomeMark(number=round(bpm)))
    score.insert(0, layout.StaffGroup(list(score.parts), symbol="brace"))
    # Notes made from MIDI numbers carry an explicit "natural" sign; clear it so
    # only real accidentals (relative to the key signature) get printed.
    for p in score.pitches:
        if p.accidental is not None and p.accidental.name == "natural":
            p.accidental = None
    score = score.makeNotation()
    drop_empty_voices(score)
    print(f"Score: {per_bar}/4, key {k}, ~{round(bpm)} BPM, "
          f"{len(right)} right-hand and {len(left)} left-hand notes")
    return score, placed, (beats, first)
