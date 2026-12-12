"""Choose where on the guitar neck each note is played.

Most notes can be played in several places (the same E sounds on five
strings). We pick positions a real hand would use:
- a chord never puts two notes on one string, and fits under the fingers;
- the hand stays in one area instead of jumping around;
- open strings and low positions are preferred;
- a note that is still ringing is not cut off by reusing its string.
This is solved for the whole song at once (dynamic programming), for every
capo position, and the capo that gives the easiest playing wins.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

from earshot.piano import Note

STANDARD = [40, 45, 50, 55, 59, 64]  # open strings, low E (6th) to high E (1st)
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


@dataclass
class Fretting:
    notes: list[TabNote]
    capo: int
    tuning_shift: int   # 0 = standard, -1 = everything a half step down, ...
    cost: float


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
    return 0.08 * sum(fretted) / len(fretted) + (0.6 if span == MAX_SPAN else 0.0) \
        + 0.15 * max(0, len(fretted) - 4)


def candidates(event: list[Note], open_strings: list[int]):
    """All playable ways to finger one chord: list of (cost, [(string idx, fret)])."""
    options = []
    for n in event:
        opts = [(s, n.pitch - o) for s, o in enumerate(open_strings)
                if 0 <= n.pitch - o <= MAX_FRET]
        options.append(opts)
    out = []
    playable = [o for o in options if o]
    dropped = len(options) - len(playable)
    for combo in itertools.product(*playable):
        strings = [s for s, _ in combo]
        if len(set(strings)) != len(strings):
            continue
        cost = _shape_cost([f for _, f in combo])
        if cost is not None:
            out.append((cost + 10.0 * dropped, list(combo)))
    if not out and playable:  # nothing fits together: play the notes one by one
        out.append((10.0 * len(options), [min(o, key=lambda sf: sf[1]) for o in playable[:1]]))
    out.sort(key=lambda c: c[0])
    return out[:MAX_CANDIDATES], [n for n, o in zip(event, options) if o]


def _position(combo) -> float | None:
    fretted = [f for _, f in combo if f > 0]
    return sum(fretted) / len(fretted) if fretted else None


def fret_song(notes: list[Note], capo: int, tuning_shift: int = 0) -> Fretting:
    open_strings = [o + tuning_shift + capo for o in STANDARD]
    events = group_events(notes)
    layers = []
    for ev in events:
        cands, kept = candidates(ev, open_strings)
        if not cands:
            cands = [(10.0 * len(ev), [])]
            kept = []
        layers.append((ev, kept, cands))

    # Viterbi: best total cost ending in each candidate of each event
    INF = float("inf")
    prev_cost: list[float] = []
    back: list[list[int]] = []
    prev_layer = None
    for li, (ev, kept, cands) in enumerate(layers):
        costs, ptrs = [], []
        for c_cost, combo in cands:
            if prev_layer is None:
                costs.append(c_cost)
                ptrs.append(-1)
                continue
            p_ev, p_kept, p_cands = prev_layer
            best, arg = INF, 0
            pos = _position(combo)
            for pi, (_, p_combo) in enumerate(p_cands):
                t = prev_cost[pi]
                p_pos = _position(p_combo)
                if pos is not None and p_pos is not None:
                    t += 0.35 * abs(pos - p_pos)
                # cutting off a note that is still ringing
                ringing = {s: f for (s, f), n in zip(p_combo, p_kept)
                           if n.end > ev[0].start + 0.05}
                for s, f in combo:
                    if s in ringing and ringing[s] != f:
                        t += 0.5
                if t < best:
                    best, arg = t, pi
            costs.append(best + c_cost)
            ptrs.append(arg)
        prev_cost, prev_layer = costs, (ev, kept, cands)
        back.append(ptrs)

    # walk back the best path
    choice = [0] * len(layers)
    choice[-1] = min(range(len(prev_cost)), key=prev_cost.__getitem__) if layers else 0
    for li in range(len(layers) - 1, 0, -1):
        choice[li - 1] = back[li][choice[li]]
    total = prev_cost[choice[-1]] if layers else 0.0

    tab: list[TabNote] = []
    for (ev, kept, cands), ci in zip(layers, choice):
        for (s, f), n in zip(cands[ci][1], kept):
            tab.append(TabNote(n.start, n.end, n.pitch, 6 - s, f, 0, n.velocity))
    assign_fingers(tab)
    return Fretting(tab, capo, tuning_shift, total)


def assign_fingers(tab: list[TabNote], window: float = 1.0) -> None:
    """Index finger sits at the lowest fret used nearby; each fret above it
    gets the next finger (one finger per fret)."""
    for n in tab:
        if n.fret == 0:
            n.finger = 0
            continue
        near = [m.fret for m in tab if m.fret > 0 and abs(m.start - n.start) <= window
                and abs(m.fret - n.fret) <= 3]
        base = max(min(near), n.fret - 3)
        n.finger = n.fret - base + 1


def guess_tuning_shift(notes: list[Note]) -> int:
    """Notes below the open low E mean the guitar is tuned down."""
    solid = [n.pitch for n in notes if n.end - n.start > 0.15 and n.velocity > 40]
    if not solid:
        return 0
    low = sorted(solid)[max(0, len(solid) // 200)]  # ignore the odd stray note
    return -min(2, max(0, STANDARD[0] - low))


def best_fretting(notes: list[Note], max_capo: int = 7,
                  capo_penalty: float = 0.02) -> tuple[Fretting, dict[int, float]]:
    """Try every capo position and keep the one that is easiest to play.

    The penalty is per note, per capo fret, so a capo has to genuinely help
    (e.g. turn awkward barre chords into open chords) to be chosen.
    """
    shift = guess_tuning_shift(notes)
    results = {}
    best = None
    for capo in range(max_capo + 1):
        f = fret_song(notes, capo, shift)
        score = f.cost + capo_penalty * capo * len(notes)
        results[capo] = score
        if best is None or score < best[0]:
            best = (score, f)
    return best[1], results
