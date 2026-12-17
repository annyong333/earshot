"""Score a guitar transcription against a published tab.

A tab is a list of phrases (each six-line block), and a recording plays those
phrases in some order, repeating some, with bits the tab leaves out. So the
score lines the transcription up with the tab phrase by phrase: it walks
through the transcription's notes, at each point either continuing the tab
phrase it is in, starting any phrase afresh, or calling notes extra, and picks
the walk that matches the most notes. From that walk it reports

- right notes: share of the transcription's notes that the tab has there;
- found:       share of the tab's notes (in the phrases the walk went
               through) that the transcription has.

Only pitches and their order count, not exact timing: tabs space notes
roughly, and a recording speeds up and slows down.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from earshot.piano import Note

CHORD_GAP = 0.05     # notes starting this close together are one event
LEAVE_EARLY = 1.0    # cost of leaving a phrase before its end
MISS = 0.5           # cost of each extra or missing note (a matched note scores 1)


@dataclass
class TabScore:
    right: float      # share of transcribed notes the tab agrees with
    found: float      # share of the tab's notes the transcription has
    matched: int
    notes: int        # transcribed notes
    tab_notes: int    # tab notes in the phrases gone through
    phrases: int      # phrases gone through
    missed: Counter = field(default_factory=Counter)   # tab pitches not heard
    extra: Counter = field(default_factory=Counter)    # heard pitches the tab doesn't have
    walk: list = field(default_factory=list)   # (heard event, tab event or None) in order


_LABEL = re.compile(r"^\s*(?:\[tab\])?\s*(?:[A-Ga-g][b#]?)?\s*\|?")


def _is_string_line(line: str) -> bool:
    return line.count("-") >= 8 and not re.search(r"[A-Za-z]{4,}", re.sub(r"\([^)]*\)", "", line))


def parse_tab(text: str, open_strings: list[int]) -> list[list[set[int]]]:
    """The tab's phrases, each a list of events (sets of sounding MIDI pitches).
    `open_strings` are the open strings' sounding pitches, lowest first (so
    a capo or a tuned-down guitar is already included)."""
    lines = [l for l in text.replace("[/tab]", "").splitlines() if l.strip()]
    phrases = []
    i = 0
    while i <= len(lines) - 6:
        block = lines[i:i + 6]
        if not all(_is_string_line(b) for b in block):
            i += 1
            continue
        spans = []   # (start column, end column, pitch)
        for row, line in enumerate(block):
            line = re.sub(r"\([^)]*\)", lambda m: "-" * len(m.group()), line)
            m = _LABEL.match(line)
            body = line[m.end():]
            for num in re.finditer(r"\d+", body):
                spans.append((num.start(), num.end(), open_strings[5 - row] + int(num.group())))
        events: list[tuple[int, int, set[int]]] = []
        for start, end, pitch in sorted(spans):
            if events and start < events[-1][1]:   # lines up with a wider number
                events[-1][2].add(pitch)
                events[-1] = (events[-1][0], max(events[-1][1], end), events[-1][2])
            else:
                events.append((start, end, {pitch}))
        if events:
            phrases.append([e[2] for e in events])
        i += 6
    return phrases


def note_events(notes: list[Note]) -> list[set[int]]:
    events: list[tuple[float, set[int]]] = []
    for n in sorted(notes, key=lambda n: n.start):
        if events and n.start - events[-1][0] <= CHORD_GAP:
            events[-1][1].add(n.pitch)
        else:
            events.append((n.start, {n.pitch}))
    return [e[1] for e in events]


def score(notes: list[Note], phrases: list[list[set[int]]]) -> TabScore:
    got = note_events(notes)
    tab = [e for p in phrases for e in p]               # every tab event, one state each
    phrase_of = np.array([k for k, p in enumerate(phrases) for _ in p])
    first = np.array([j == 0 for p in phrases for j in range(len(p))])
    last = np.array([j == len(p) - 1 for p in phrases for j in range(len(p))])
    tab_size = np.array([len(e) for e in tab], float)
    S, T = len(tab), len(got)
    # state -1 is "between phrases": its notes count as extra
    NEG = -1e18
    V = np.full(S, NEG)
    J = 0.0
    back = np.zeros((T, S), np.int32)     # previous state, or -1 for between phrases
    jback = np.zeros(T, np.int32)
    same_prev = np.r_[False, phrase_of[1:] == phrase_of[:-1]]
    same_prev2 = np.r_[False, False, (phrase_of[2:] == phrase_of[:-2])]
    for t, ev in enumerate(got):
        match = np.array([len(ev & e) - MISS * (len(ev - e) + len(e - ev)) for e in tab])
        # where a phrase can be entered from: between phrases, or the end
        # (or, at a cost, the middle) of any phrase
        enter_from = max(J, V[last].max(initial=NEG), V.max(initial=NEG) - LEAVE_EARLY)
        enter_state = -1 if J >= enter_from - 1e-12 else int(
            np.argmax(np.where(last, V, V - LEAVE_EARLY)))
        cand = np.full((4, S), NEG)
        cand[0, 1:] = np.where(same_prev[1:], V[:-1], NEG)                     # next event
        cand[1, 2:] = np.where(same_prev2[2:], V[:-2] - MISS * tab_size[1:-1], NEG)  # skip one
        cand[2] = np.where(first, enter_from, NEG)                              # start a phrase
        second = np.r_[False, first[:-1] & same_prev[1:]]
        cand[3, 1:] = np.where(second[1:], enter_from - MISS * tab_size[:-1], NEG)  # start, first missed
        how = np.argmax(cand, axis=0)
        best = cand[how, np.arange(S)] + match
        stay = V - MISS * len(ev)                                               # extra notes
        prev = np.where(how == 0, np.arange(S) - 1, np.where(how == 1, np.arange(S) - 2, enter_state))
        use_stay = stay > best
        back[t] = np.where(use_stay, np.arange(S), prev)
        new_V = np.where(use_stay, stay, best)
        new_J = enter_from - MISS * len(ev)
        jback[t] = enter_state
        V, J = new_V, new_J
    # walk back
    end_state = -1 if J >= V.max(initial=NEG) - LEAVE_EARLY else int(np.argmax(np.where(last, V, V - LEAVE_EARLY)))
    path = []
    s = end_state
    for t in range(T - 1, -1, -1):
        path.append(s)
        s = int(jback[t]) if s == -1 else int(back[t, s])
    path.reverse()
    matched = tab_notes = phrases_used = 0
    missed: Counter = Counter()
    extra: Counter = Counter()
    walk = []
    prev = -1
    for t, s in enumerate(path):
        walk.append((got[t], None if s < 0 or s == prev else tab[s]))
        if s < 0 or s == prev:          # extra notes
            extra.update(got[t])
            prev = s
            continue
        matched += len(got[t] & tab[s])
        extra.update(got[t] - tab[s])
        missed.update(tab[s] - got[t])
        if prev < 0 or first[s] or phrase_of[prev] != phrase_of[s] or s < prev:
            phrases_used += 1
            skipped = [s - 1] if not first[s] and s > 0 else []
        else:
            skipped = list(range(prev + 1, s))
        tab_notes += int(tab_size[s]) + sum(int(tab_size[k]) for k in skipped)
        for k in skipped:
            missed.update(tab[k])
        prev = s
    total = sum(len(e) for e in got)
    return TabScore(matched / max(total, 1), matched / max(tab_notes, 1), matched, total,
                    tab_notes, phrases_used, missed, extra, walk)
