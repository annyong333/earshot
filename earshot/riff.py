"""Clean up a repeating guitar part by letting its repeats vote.

Fingerpicked songs often repeat one picking pattern (an arpeggio over each
chord) dozens of times. The note detector gets every repeat a bit wrong in
its own way: extra notes from ringing strings and overtones, a missed quiet
low note. But the mistakes differ from repeat to repeat while the real notes
don't. So:

1. Find the steady pulse the notes are picked on, and snap each note to it.
2. Cut the pulses into groups (one pass of the picking pattern), starting
   each group where a bass note is picked.
3. For each group, find the groups that look most like it, and keep only the
   notes most of them agree on, filling in agreed notes this one missed.

Songs that don't repeat like this are left alone (see `repeat_cleanup`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import librosa
import numpy as np

from earshot.piano import Note

GROUP_SIZES = (4, 6, 8, 12, 16)   # pulses per pass of the pattern
NEIGHBOURS = 20     # look-alike groups that vote on each group
CLOSE = 0.2         # ...counted only if they share this much of its notes
RELATIVE = 0.6      # ...and at least this share of its best look-alike's match
                    # (Fast Car: keeps verse and chorus passes from voting on each other)
MIN_VOTERS = 6      # a group with fewer close look-alikes is left alone
AGREE = 0.5         # share of the voters that must have a note to keep it
BASS_DEPTH = 0.5    # how much more a lower bass note counts when placing group starts
JUMP_COST = 3.0     # how strongly group starts keep a steady rhythm
# Only songs that clearly repeat get this treatment: notes one pattern apart
# must match this well (share of pitches in common; Carissa 0.18, Fast Car
# 0.44, while Stairway to Heaven and Nothing Else Matters are under 0.08)...
MIN_REPEAT = 0.15
# ...and clearly better than at other distances (Carissa about 2, Fast Car 6;
# Blackbird and Dust in the Wind, whose picking varies more, under 1.6)
MIN_CONTRAST = 1.8
MIN_FULL_GROUPS = 0.9
# ...and the notes must actually be played on the pulse: the typical distance
# from a note to its nearest pulse, as a share of a pulse (Carissa 0.11, Fast
# Car 0.09; Young Love, played freely, 0.19, close to the 0.25 that notes with
# no relation to the pulse would give)
MAX_OFF_PULSE = 0.14


@dataclass
class RiffReport:
    pulse: float        # seconds between picked notes
    size: int           # pulses per group
    groups: int
    repeat: float       # how alike notes one pattern apart are (0..1)
    cleaned: int        # groups that had enough look-alikes to be cleaned
    before: int         # notes in
    after: int          # notes out
    starts: list[float]  # each group's start time (used as bar lines)
    grid: list[float]    # every pulse (used as beats)


def pulses(wav) -> np.ndarray:
    """Times of the pulse the guitar is picked on. The beat tracker sometimes
    locks onto every other picked note, so its beats are split in half when
    most notes fall in between them."""
    y, sr = librosa.load(str(wav), sr=22050, mono=True)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256)
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=256,
                                       tightness=400, units="time")
    return np.asarray(beats, float)


def _split_if_needed(beats: np.ndarray, notes: list[Note]) -> np.ndarray:
    if len(beats) < 4:
        return beats
    starts = np.array([n.start for n in notes])
    i = np.clip(np.searchsorted(beats, starts) - 1, 0, len(beats) - 2)
    frac = (starts - beats[i]) / (beats[i + 1] - beats[i])
    middle = np.mean((frac > 0.3) & (frac < 0.7))
    if middle < 0.2:
        return beats
    halves = (beats[:-1] + beats[1:]) / 2
    return np.sort(np.concatenate([beats, halves]))


def _off_pulse(notes: list[Note], grid: np.ndarray) -> float:
    starts = np.array([n.start for n in notes])
    i = np.clip(np.searchsorted(grid, starts), 1, len(grid) - 1)
    pulse = float(np.median(np.diff(grid)))
    return float(np.median(np.minimum(starts - grid[i - 1], grid[i] - starts)) / pulse)


def _snap(notes: list[Note], grid: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(grid, [n.start for n in notes])
    idx = np.clip(idx, 1, len(grid) - 1)
    left = grid[idx - 1]
    right = grid[idx]
    starts = np.array([n.start for n in notes])
    return np.where(starts - left < right - starts, idx - 1, idx)


def _group_starts(notes: list[Note], slots: np.ndarray, n_slots: int, size: int) -> list[int]:
    """Pick group starts so they land on bass notes but keep a steady rhythm
    (a dynamic-programming pass over 'how far into a group' each pulse is)."""
    pitches = np.array([n.pitch for n in notes])
    bass_line = np.percentile(pitches, 15) + 2
    evidence = np.zeros(n_slots)
    for n, s in zip(notes, slots):
        if n.pitch <= bass_line:   # the lower, the stronger: the lowest string is
            # often heard faintly, but it, not the next string up, starts the pattern
            evidence[s] = max(evidence[s], n.velocity / 100 * (1 + BASS_DEPTH * (bass_line - n.pitch))
                              / (1 + BASS_DEPTH * (bass_line - pitches.min())))
    INF = 1e18
    cost = np.full(size, INF)
    cost[0] = -evidence[0]
    back = np.zeros((n_slots, size), int)
    for t in range(1, n_slots):
        new = np.empty(size)
        for q in range(size):
            best, arg = cost[(q - 1) % size], (q - 1) % size
            if q == 0:   # a group may also end early
                for r in range(size - 1):
                    if cost[r] + JUMP_COST < best:
                        best, arg = cost[r] + JUMP_COST, r
            new[q] = best - (evidence[t] if q == 0 else 0.0)
            back[t, q] = arg
        cost = new
    q = int(np.argmin(cost))
    where = np.zeros(n_slots, int)
    for t in range(n_slots - 1, -1, -1):
        where[t] = q
        q = back[t, q]
    return [t for t in range(n_slots) if where[t] == 0]


def _groups(slots: np.ndarray, starts: list[int], n_slots: int):
    """For each note: (group number, position in the group), or -1."""
    group = np.full(n_slots, -1)
    pos = np.zeros(n_slots, int)
    for g, s in enumerate(starts):
        e = starts[g + 1] if g + 1 < len(starts) else min(s + (starts[1] - starts[0] if len(starts) > 1 else 1), n_slots)
        group[s:e] = g
        pos[s:e] = np.arange(e - s)
    return group[slots], pos[slots]


def _similarity(sets: list[set]) -> np.ndarray:
    n = len(sets)
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = sets[i], sets[j]
            S[i, j] = S[j, i] = len(a & b) / max(len(a | b), 1)
    np.fill_diagonal(S, -1.0)
    return S


def _pattern_length(notes: list[Note], slots: np.ndarray, n_slots: int) -> tuple[int, float, float]:
    """How many pulses the pattern lasts: the distance at which the pitches
    picked match best. Returns (pulses, how well they match, contrast with
    other distances)."""
    sets = [set() for _ in range(n_slots)]
    for n, s in zip(notes, slots):
        sets[s].add(n.pitch)
    match = {}
    for lag in range(2, max(GROUP_SIZES) + 1):
        pairs = [len(sets[t] & sets[t + lag]) / len(sets[t] | sets[t + lag])
                 for t in range(n_slots - lag) if sets[t] or sets[t + lag]]
        match[lag] = float(np.mean(pairs)) if pairs else 0.0
    best = max(match[g] for g in GROUP_SIZES)
    # the shortest length that matches nearly as well (12 vs 6: one pattern, twice)
    size = min(g for g in GROUP_SIZES if match[g] >= 0.7 * best)
    return size, match[size], match[size] / max(float(np.median(list(match.values()))), 1e-9)


def _plan(notes: list[Note], grid: np.ndarray, size: int):
    slots = _snap(notes, grid)
    starts = _group_starts(notes, slots, len(grid), size)
    if len(starts) < MIN_VOTERS + 2:
        return None
    group, pos = _groups(slots, starts, len(grid))
    sets = [set() for _ in starts]
    for n, g, p in zip(notes, group, pos):
        if g >= 0:
            sets[g].add((int(p), n.pitch))
    S = _similarity(sets)
    order = np.argsort(-S, axis=1)[:, :NEIGHBOURS]
    near = [[int(h) for h in row if S[g, h] >= max(CLOSE, RELATIVE * S[g, row[0]])]
            for g, row in enumerate(order)]
    full = float(np.mean(np.diff(starts) == size))
    return dict(slots=slots, starts=starts, group=group, pos=pos, sets=sets,
                near=near, full=full, size=size)


def _bar_line(grid: np.ndarray, s: int) -> float:
    """Where to draw the bar line before pulse s: halfway back to the previous
    pulse, since the detector often places a note a little ahead of its pulse
    (otherwise the bar's first bass note would show at the end of the bar before)."""
    return float((grid[s - 1] + grid[s]) / 2) if s > 0 else float(grid[0])


def _drop_still_ringing(notes: list[Note], window: float = 1.0) -> list[Note]:
    """A ringing string is sometimes heard again a pulse or two later; drop a
    note when the same pitch started shortly before and is still sounding."""
    keep: list[Note] = []
    last: dict[int, Note] = {}
    for n in sorted(notes, key=lambda n: (n.start, n.pitch)):
        prev = last.get(n.pitch)
        if prev and n.start - prev.start <= window and prev.end > n.start:
            continue
        keep.append(n)
        last[n.pitch] = n
    return keep


def repeat_cleanup(notes: list[Note], wav) -> tuple[list[Note], RiffReport | None]:
    """Let the repeats of a picking pattern vote on its notes.

    Returns the cleaned notes and a report, or the notes unchanged and None
    when the part doesn't repeat clearly enough."""
    if len(notes) < 200:
        return notes, None
    grid = _split_if_needed(pulses(wav), notes)
    if len(grid) < 50 or _off_pulse(notes, grid) > MAX_OFF_PULSE:
        return notes, None
    size, repeat, contrast = _pattern_length(notes, _snap(notes, grid), len(grid))
    if repeat < MIN_REPEAT or contrast < MIN_CONTRAST:
        return notes, None
    plan = _plan(notes, grid, size)
    if plan is None or plan["full"] < MIN_FULL_GROUPS:
        return notes, None

    pulse = float(np.median(np.diff(grid)))
    starts, group, pos, sets, near = (plan[k] for k in ("starts", "group", "pos", "sets", "near"))
    # where real notes sit relative to their pulse, to place filled-in ones
    lead = float(np.median([n.start - grid[s] for n, s in zip(notes, plan["slots"])]))
    by_key: dict[tuple[int, int, int], list[Note]] = {}
    for n, g, p in zip(notes, group, pos):
        if g >= 0:
            by_key.setdefault((int(g), int(p), n.pitch), []).append(n)

    out: list[Note] = []
    cleaned = 0
    for g, s in enumerate(starts):
        if len(near[g]) < MIN_VOTERS:   # nothing much like it: keep it as heard
            out += [n for key, mine in by_key.items() if key[0] == g for n in mine]
            continue
        cleaned += 1
        votes = Counter(key for h in near[g] for key in sets[h])
        agreed = {key for key, v in votes.items() if v >= AGREE * len(near[g])}
        for p, pitch in agreed:
            mine = by_key.get((g, p, pitch))
            if mine:   # keep this group's own note (the loudest, if doubled)
                out.append(max(mine, key=lambda n: n.velocity))
                continue
            others = [n for h in near[g] for n in by_key.get((h, p, pitch), [])]
            if not others or s + p >= len(grid):
                continue
            start = float(grid[s + p] + lead)
            out.append(Note(pitch=pitch, start=start,
                            end=start + float(np.median([n.end - n.start for n in others])),
                            velocity=int(np.median([n.velocity for n in others]))))
    # notes outside any group (before the first, after the last) stay as they were
    out += [n for n, g in zip(notes, group) if g < 0]
    out = _drop_still_ringing(out)
    report = RiffReport(pulse, size, len(starts), repeat, cleaned, len(notes), len(out),
                        [_bar_line(grid, s) for s in starts], grid.tolist())
    return out, report
