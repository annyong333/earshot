"""Choose where on the guitar neck each note is played.

Most notes can be played in several places (the same E sounds on five
strings). We pick positions a real hand would use:
- a chord never puts two notes on one string, and fits under the fingers;
- the hand stays in one area instead of jumping around (plucking an open
  string does not move it);
- lower positions are slightly preferred;
- a note that is still ringing is not cut off by reusing its string.
This is solved for the whole song at once (dynamic programming), for every
capo position, and the capo that gives the easiest playing wins.
"""
from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass

import numpy as np

from earshot.piano import Note

STANDARD = [40, 45, 50, 55, 59, 64]  # open strings, low E (6th) to high E (1st)
# Tunings Earshot can recognise: open-string pitches from the 6th (lowest)
# string to the 1st. An "open" tuning sounds a chord with no fingers down;
# some songwriters (Mark Kozelek, Joni Mitchell, Nick Drake...) use them.
# Open G and open D were tried too, but they share most strings with
# standard tuning, so how easy the fingering is cannot tell them apart from
# it (Stairway to Heaven "fitted" open G better). Open C differs on five
# strings and separates cleanly: Carissa (Sun Kil Moon) fits it clearly,
# every other test song clearly does not. DADGAD only separated once the
# note detector could hear its low D string tuned down (Young Love, in
# DADGAD a half step down, plays it constantly).
TUNINGS = {
    "standard": [40, 45, 50, 55, 59, 64],   # E A D G B E
    "open C":   [36, 43, 48, 52, 55, 60],   # C G C E G C
    "DADGAD":   [38, 45, 50, 55, 57, 62],   # D A D G A D
}
# Extra cost per note for each non-standard tuning, on top of any
# tuning-down cost, so it has to fit clearly better to be chosen.
# Open C: halfway between Carissa's advantage (0.062) and the closest wrong
# song's (Naraka, -0.067). DADGAD shares four strings with standard, so it
# gets more: Young Love wins by 0.47 with 0.03, Stairway to Heaven (the
# closest wrong song) loses by only 0.024.
OPEN_TUNING_PENALTY = {"open C": 0.03, "DADGAD": 0.08}
NOTE_NAMES = ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"]


def string_letters(tuning: str, shift: int = 0) -> list[str]:
    """The note each open string sounds, 6th (lowest) string first."""
    return [NOTE_NAMES[(p + shift) % 12] for p in TUNINGS[tuning]]
MAX_FRET = 17
MAX_SPAN = 4        # frets between lowest and highest fretted note in a chord
CHORD_GAP = 0.035   # notes starting this close together form one chord
MAX_CANDIDATES = 40


@dataclass
class TabNote:
    start: float
    end: float
    pitch: int
    string: int   # 1 = high E ... 6 = low E, as guitarists number them
    fret: int     # counted from the capo (0 = open or capo)
    finger: int   # 0 = open string, 1-4 = index..little finger
    velocity: int
    bend: float = 0.0
    vibrato: bool = False
    technique: str = ""   # "h" hammer-on, "p" pull-off, "/" or "\\" slide, "" picked


@dataclass
class Fretting:
    notes: list[TabNote]
    capo: int
    tuning_shift: int   # 0 = as named, -1 = everything a half step down, ...
    cost: float
    tuning: str = "standard"   # a key of TUNINGS


def group_events(notes: list[Note]) -> list[list[Note]]:
    events: list[list[Note]] = []
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        if events and n.start - events[-1][0].start < CHORD_GAP:
            if all(m.pitch != n.pitch for m in events[-1]):
                events[-1].append(n)
        else:
            events.append([n])
    # a guitar has six strings: keep the six loudest notes of a crowded chord
    return [sorted(sorted(e, key=lambda n: -n.velocity)[:6], key=lambda n: n.pitch)
            for e in events]


def _shape_cost(frets: list[int]) -> float | None:
    fretted = [f for f in frets if f > 0]
    if not fretted:
        return 0.0
    span = max(fretted) - min(fretted)
    if span > MAX_SPAN:
        return None
    return WEIGHTS["height"] * sum(fretted) / len(fretted) \
        + (WEIGHTS["wide_stretch"] if span == MAX_SPAN else 0.0) \
        + WEIGHTS["many_fingers"] * max(0, len(fretted) - 4)


# How much each kind of awkwardness costs. Chosen by scoring against
# published tabs of Fast Car and Little Wing (tools/bench_fretting.py): the best
# Little Wing result that does not make Fast Car any worse.
WEIGHTS = {
    "height": 0.04,        # per fret of hand height: low positions are a bit easier
    "move": 0.2,           # per fret the hand moves between notes
    "ring": 1.0,           # cutting off a string that is still ringing
    "wide_stretch": 0.6,   # a chord spanning the full four frets
    "many_fingers": 0.15,  # each fretted note beyond four in one chord
    "open": 0.0,           # each open string played
}


# Lead playing (single-note melodies and solos) sits in a "box" up the neck
# rather than in open position. Where a passage sounds like lead playing, the
# costs blend towards these: open strings cost extra and height costs less.
LEAD_WEIGHTS = {"open": 0.6, "height": 0.0}
# How lead-like a passage is comes from how many notes ring at once: about
# 1.5-2 in solos and single-note lines, 2.5-3.5 in strummed or fingerpicked parts.
LEAD_RINGING = (1.8, 2.4)   # fully lead at or below the first, not at all above the second
LEAD_WINDOW = 3.0           # seconds either side used to judge a passage


def lead_amounts(events: list[list[Note]], style: str = "auto") -> list[float]:
    """For each event, 0 (open-position / chord playing) to 1 (lead playing).

    style "open" or "lead" forces the answer for the whole song."""
    if style == "open":
        return [0.0] * len(events)
    if style == "lead":
        return [1.0] * len(events)
    notes = sorted((n for e in events for n in e), key=lambda n: n.start)
    if not notes:
        return []
    starts = np.array([n.start for n in notes])
    ends = np.array([n.end for n in notes])
    ringing = np.empty(len(notes))
    for k, t in enumerate(starts):
        lo, hi = np.searchsorted(starts, t - 10.0), np.searchsorted(starts, t, side="right")
        ringing[k] = np.sum(ends[lo:hi] > t + 0.02)
    out = []
    low, high = LEAD_RINGING
    for e in events:
        t = e[0].start
        a, b = np.searchsorted(starts, t - LEAD_WINDOW), np.searchsorted(starts, t + LEAD_WINDOW)
        level = float(np.mean(ringing[a:b])) if b > a else high
        out.append(float(np.clip((high - level) / (high - low), 0.0, 1.0)))
    return out


UNPLAYABLE = 10.0    # cost of leaving out a note that cannot be reached at all
OVERTONE_SKIP = 1.5  # cost of leaving out a note that may only be an overtone


def _maybe_overtone(n: Note, event: list[Note]) -> bool:
    """A string also rings an octave, an octave and a fifth, and two octaves
    above itself, and the detector sometimes reports that as a note."""
    return any(n.pitch - m.pitch in (12, 19, 24) and m.velocity >= n.velocity
               for m in event)


# In an open tuning the strings ring a big chord on their own, and the
# detector often hears a string's octave (or octave and a fifth) as a separate,
# quieter note. Keeping those dragged Carissa's tab up to frets 9-14 when the
# real part is open strings and frets 0-2. So when tabbing an open tuning, an
# overtone-like note well quieter than the note below it is dropped for free.
QUIET_OVERTONE = 0.7   # at most this loud, relative to the lower note
# Extra costs on top of WEIGHTS when tabbing an open tuning: a small bonus for
# each open string, and a steeper cost for playing high up the neck.
OPEN_RULES = {"open": -0.1, "height": 0.11}


def _quiet_overtone(n: Note, event: list[Note]) -> bool:
    return any(n.pitch - m.pitch in (12, 19, 24) and n.velocity < QUIET_OVERTONE * m.velocity
               for m in event)


def candidates(event: list[Note], open_strings: list[int], open_tuning: bool = False):
    """All playable ways to finger one chord, cheapest first.

    Returns a list of (cost, [(string idx, fret, note)]). A note that might be
    an overtone of a lower note may be left out, but only for a small fee, so
    it is kept unless keeping it forces an awkward stretch or position jump.
    """
    options = []
    for n in event:
        opts = [(s, n.pitch - o, n) for s, o in enumerate(open_strings)
                if 0 <= n.pitch - o <= MAX_FRET]
        if n.bend or n.vibrato:  # a bent or shaken note needs a finger on it
            opts = [o for o in opts if o[1] > 0] or opts
        if not opts:
            opts = [None]
            skip = UNPLAYABLE
        elif _maybe_overtone(n, event):
            opts.append(None)
            skip = 0.0 if open_tuning and _quiet_overtone(n, event) else OVERTONE_SKIP
        else:
            skip = None
        options.append((opts, skip))
    out = []
    for combo in itertools.product(*(o for o, _ in options)):
        played = [c for c in combo if c is not None]
        strings = [c[0] for c in played]
        if len(set(strings)) != len(strings):
            continue
        cost = _shape_cost([c[1] for c in played])
        if cost is None:
            continue
        cost += sum(skip for c, (_, skip) in zip(combo, options) if c is None)
        out.append((cost, played))
    if not out:  # nothing fits together: play just the lowest note
        lowest = next((o[0] for o, _ in options if o[0] is not None), None)
        out.append((UNPLAYABLE * len(event), [lowest] if lowest else []))
    out.sort(key=lambda c: c[0])
    # Keep the best few fingerings at every hand position, not just the
    # cheapest overall (which would always be the ones lowest on the neck),
    # so the whole-song choice can still pick a higher position.
    kept, per_position = [], Counter()
    for cost, played in out:
        pos = _position(played)
        key = -1 if pos is None else int(round(pos))
        if per_position[key] < PER_POSITION:
            kept.append((cost, played))
            per_position[key] += 1
    return kept[:MAX_CANDIDATES]


OPEN_POSITION = 1.5  # where the hand starts if a song begins on open strings
PER_POSITION = 4


def _position(combo) -> float | None:
    """Rough fret the hand is at for this shape (None: only open strings)."""
    fretted = [c[1] for c in combo if c[1] > 0]
    return sum(fretted) / len(fretted) if fretted else None


def fret_song(notes: list[Note], capo: int, tuning_shift: int = 0,
              style: str = "auto", tuning: str = "standard",
              open_rules: bool = False) -> Fretting:
    """Choose a string and fret for every note.

    style: "auto" decides passage by passage between open-position and lead
    playing; "open" or "lead" uses one style for the whole song.

    open_rules (for the final tab of an open-tuning song): drop quiet
    overtones, and let the hand move for free while only open strings sound,
    as players of open-tuning riffs do. Without it, a passage up the neck
    kept the hand "parked" there through the open strings that followed, so
    the next low note was played at fret 10 instead of fret 1."""
    open_strings = [o + tuning_shift + capo for o in TUNINGS[tuning]]
    events = group_events(notes)
    layers = [(ev, candidates(ev, open_strings, open_rules)) for ev in events]
    leads = lead_amounts(events, style)

    # Viterbi: best total cost ending in each candidate of each event
    INF = float("inf")
    # Each state also remembers where the hand is. Playing only open strings
    # leaves the hand where it was (a player at the 7th fret can still pluck
    # an open string), so the position is carried over from the best
    # previous state.
    prev_cost: list[float] = []
    prev_hand: list[float] = []
    back: list[list[int]] = []
    prev_layer = None
    for (ev, cands), lead in zip(layers, leads):
        costs, ptrs, hands = [], [], []
        for c_cost, combo in cands:
            pos = _position(combo)
            opens = sum(1 for c in combo if c[1] == 0)
            c_cost += ((1 - lead) * WEIGHTS["open"] + lead * LEAD_WEIGHTS["open"]) * opens
            if pos is not None:   # swap part of the height cost for the lead one
                c_cost += lead * (LEAD_WEIGHTS["height"] - WEIGHTS["height"]) * pos
            if open_rules:  # open-tuning parts live on the open strings, low on the neck
                c_cost += OPEN_RULES["open"] * opens + OPEN_RULES["height"] * (pos or 0.0)
            if prev_layer is None:
                costs.append(c_cost)
                ptrs.append(-1)
                hands.append(OPEN_POSITION if pos is None else pos)
                continue
            p_ev, p_cands = prev_layer
            best, arg = INF, 0
            for pi, (_, p_combo) in enumerate(p_cands):
                t = prev_cost[pi]
                if pos is not None and prev_hand[pi] is not None:
                    t += WEIGHTS["move"] * abs(pos - prev_hand[pi])
                # cutting off a note that is still ringing
                ringing = {s: f for s, f, n in p_combo if n.end > ev[0].start + 0.05}
                for s, f, _ in combo:
                    if s in ringing and ringing[s] != f:
                        t += WEIGHTS["ring"]
                if t < best:
                    best, arg = t, pi
            costs.append(best + c_cost)
            ptrs.append(arg)
            if pos is not None:
                hands.append(pos)
            else:  # None: the hand is free to be anywhere by the next note
                hands.append(None if open_rules else prev_hand[arg])
        prev_cost, prev_hand, prev_layer = costs, hands, (ev, cands)
        back.append(ptrs)

    # walk back the best path
    choice = [0] * len(layers)
    choice[-1] = min(range(len(prev_cost)), key=prev_cost.__getitem__) if layers else 0
    for li in range(len(layers) - 1, 0, -1):
        choice[li - 1] = back[li][choice[li]]
    total = prev_cost[choice[-1]] if layers else 0.0

    tab: list[TabNote] = []
    for (ev, cands), ci in zip(layers, choice):
        for s, f, n in cands[ci][1]:
            # an open string cannot be bent or given vibrato
            tab.append(TabNote(n.start, n.end, n.pitch, 6 - s, f, 0, n.velocity,
                               n.bend if f else 0.0, n.vibrato and f > 0))
    assign_fingers(tab)
    return Fretting(tab, capo, tuning_shift, total, tuning)


def assign_fingers(tab: list[TabNote], window: float = 1.0) -> None:
    """One finger per fret, as guitar teachers describe it.

    - Open position (everything nearby at fret 4 or lower): fret 1 is the
      index finger, fret 2 the middle, and so on.
    - Higher up: the index finger sits at the lowest fret used nearby.
    - Within one chord, two strings only share a finger when it is the index
      finger laying flat across them (a barre); otherwise the note on the
      thinner string moves to the next finger.
    """
    for n in tab:
        if n.fret == 0:
            n.finger = 0
            continue
        near = [m.fret for m in tab if m.fret > 0 and abs(m.start - n.start) <= window
                and abs(m.fret - n.fret) <= 3]
        if max(near) <= 4:
            n.finger = n.fret
        else:
            base = max(min(near), n.fret - 3)
            n.finger = n.fret - base + 1

    chords: list[list[TabNote]] = []
    for n in sorted(tab, key=lambda n: n.start):
        if chords and n.start - chords[-1][0].start < CHORD_GAP:
            chords[-1].append(n)
        else:
            chords.append([n])
    for chord in chords:
        used: dict[int, int] = {}   # finger -> fret it is pressing
        for n in sorted((n for n in chord if n.fret > 0), key=lambda n: (n.fret, -n.string)):
            while n.finger in used and not (n.finger == 1 and used[1] == n.fret) \
                    and n.finger < 4:
                n.finger += 1
            used.setdefault(n.finger, n.fret)


# Tuning a half step down (Hendrix, Stevie Ray Vaughan, Nirvana...) is common;
# a whole step down is rarer, so it has to fit clearly better to be chosen.
# (0.06 let Stairway on MVSEP's guitar track tip to a whole step down; anything
# from 0.07 to 0.10 got all nine test songs right on both guitar tracks.)
TUNING_PENALTY = {0: 0.0, -1: 0.02, -2: 0.08}   # per note


def best_fretting(notes: list[Note], max_capo: int = 7,
                  capo_penalty: float = 0.02, style: str = "auto") -> tuple[Fretting, dict[tuple[int, int], float]]:
    """Try every tuning (standard, open C or DADGAD; as is, a half step down or a
    whole step down) and every capo position, and keep the combination that
    is easiest to play.

    The penalties are per note, per capo fret or tuning step, so a capo or a
    lower tuning has to genuinely help (e.g. turn awkward barre chords into
    open chords, or make the lowest notes reachable) to be chosen.
    """
    results = {}
    best = None
    for tuning in TUNINGS:
        extra = OPEN_TUNING_PENALTY.get(tuning, 0.0)
        # an open tuning is chosen so the open strings fit the song: no capo
        capos = range(max_capo + 1) if tuning == "standard" else [0]
        for shift, tune_cost in TUNING_PENALTY.items():
            for capo in capos:
                f = fret_song(notes, capo, shift, style, tuning)
                score = f.cost + (capo_penalty * capo + tune_cost + extra) * len(notes)
                results[(tuning, shift, capo)] = score
                if best is None or score < best[0]:
                    best = (score, f)
    f = best[1]
    # The tuning is chosen with the same rules for every tuning (above, and
    # checked by the test suite); only then is an open-tuning tab redone
    # with the open-tuning rules, so they can't tip the choice itself.
    if f.tuning != "standard":
        f = fret_song(notes, f.capo, f.tuning_shift, style, f.tuning, open_rules=True)
    return f, results


def mark_legato(tab: list[TabNote], attacks: np.ndarray, max_gap: float = 0.08,
                max_interval: float = 0.6, pick_window: float = 0.05,
                majority: float = 0.6) -> None:
    """Find notes played by the fretting hand alone.

    A note counts as legato when the same string was already sounding just
    before it, the fret changes, and the audio shows no fresh pick attack:
    - up to 4 frets higher: hammer-on ("h");
    - up to 4 frets lower: pull-off ("p"), only when the same move does
      this most of the times it is played;
    - a bigger move: slide ("/" up, "\\" down).

    Songs repeat their riffs, so the same move (same string, same frets) is
    marked the same way everywhere: if most of its appearances look legato,
    all of them are marked. This covers the times a bass note plucked at the
    same moment hides the missing pick attack.
    """
    attacks = np.asarray(attacks)
    last: dict[int, TabNote] = {}
    moves: dict[tuple[int, int, int], list[TabNote]] = {}
    looks_legato: set[int] = set()
    for n in sorted(tab, key=lambda n: n.start):
        prev = last.get(n.string)
        last[n.string] = n
        if prev is None or prev.fret == n.fret:
            continue
        if prev.end < n.start - max_gap or n.start - prev.start > max_interval:
            continue
        if n.bend and prev.fret < n.fret:
            n.bend = 0.0   # the pitch rise was the move up from the previous fret
        moves.setdefault((n.string, prev.fret, n.fret), []).append(n)
        if len(attacks) and np.min(np.abs(attacks - n.start)) <= pick_window:
            continue   # it was picked
        looks_legato.add(id(n))
        if n.fret > prev.fret or prev.fret - n.fret > 4:
            n.technique = _legato_mark(n.fret - prev.fret)
        # A single pull-off is not marked: in fingerpicking, a soft pluck
        # after a higher note on the same string looks just like one. Only
        # a move that keeps looking like a pull-off is marked (below).

    for (string, a, b), group in moves.items():
        marked = sum(1 for n in group if id(n) in looks_legato)
        if len(group) >= 3 and marked / len(group) >= majority:
            for n in group:
                n.technique = _legato_mark(b - a)


def _legato_mark(step: int) -> str:
    if abs(step) <= 4:
        return "h" if step > 0 else "p"
    return "/" if step > 0 else "\\"
