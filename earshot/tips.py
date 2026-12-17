"""Write a short, plain-English playing tip for each chord in the lesson,
based on what the hands actually do in the tab."""
from __future__ import annotations

from collections import Counter

from earshot.chords import Chord
from earshot.fretting import TabNote

STANDARD_NAMES = {1: "high E", 2: "B", 3: "G", 4: "D", 5: "A", 6: "low E"}
FINGER_NAMES = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def chord_tip(chord: Chord, shape: str, notes: list[TabNote],
              strings: dict[int, str] | None = None) -> tuple[str, str]:
    """(heading, tip) for one chord span.

    strings: names for strings 1-6 in an unusual tuning. Standard chord
    shapes do not apply there, so the heading names the chord instead."""
    STRING_NAMES = strings or STANDARD_NAMES
    kind = "shape" if strings is None else "chord"
    fretted = Counter((n.finger, n.string, n.fret) for n in notes if n.fret > 0)
    fretted_strings = {n.string for n in notes if n.fret > 0}
    # only strings that ring open the whole time; a string that is also
    # fretted is described by its move instead
    opens = sorted({n.string for n in notes if n.fret == 0} - fretted_strings, reverse=True)
    parts = []
    frets = [fr for _, _, fr in fretted]
    if frets and max(frets) - min(frets) > 4:
        # a moving line, not one chord shape: say where the hand plays
        low, high = min(frets), max(frets)
        parts.append(f"A moving line between fret {low} and fret {high}; "
                     f"start with your 1st finger around fret {low}.")
    elif fretted:
        placed = sorted(fretted, key=lambda k: -k[1])[:4]  # low strings first
        text = _join([f"{FINGER_NAMES.get(f, str(f))} finger on the {STRING_NAMES[s]} at fret {fr}"
                      for f, s, fr in placed])
        parts.append(text[0].upper() + text[1:] + ".")
    if opens:
        names = [STRING_NAMES[s] for s in opens]
        parts.append(f"Let the open {_join(names)} string{'s' if len(names) > 1 else ''} ring.")
    moves = []
    for n in notes:
        if n.technique == "h":
            moves.append(f"On the {STRING_NAMES[n.string]}, pluck it, then hammer on to fret {n.fret}")
        elif n.technique == "p":
            moves.append(f"On the {STRING_NAMES[n.string]}, pull off to "
                         f"{'the open string' if n.fret == 0 else f'fret {n.fret}'}")
        elif n.technique in ("/", "\\"):
            moves.append(f"Slide {'up' if n.technique == '/' else 'down'} to fret {n.fret} on the {STRING_NAMES[n.string]}")
        if n.bend:   # n.bend is in semitones; guitarists count steps (2 semitones)
            size = {0.5: "a quarter step", 1: "a half step", 2: "a whole step"}.get(
                n.bend, f"{n.bend / 2:g} steps")
            moves.append(f"Bend fret {n.fret} on the {STRING_NAMES[n.string]} up {size}")
        if n.vibrato:
            moves.append(f"Add vibrato to fret {n.fret} on the {STRING_NAMES[n.string]}")
    for m in list(dict.fromkeys(moves))[:2]:
        parts.append(m + ".")
    heading = f"Lead line over {shape}" if frets and max(frets) - min(frets) > 4 else f"{shape} {kind}"
    if any(n.technique in ("h", "p") for n in notes):
        heading += " with hammer-ons" if any(n.technique == "h" for n in notes) else " with pull-offs"
    elif any(n.technique in ("/", "\\") for n in notes):
        heading += " with a slide"
    return heading, " ".join(parts) or f"Play the {shape} {kind}."


def lesson_tips(chords: list[Chord], tab: list[TabNote], shape_shift: int,
                strings: list[str] | None = None) -> list[tuple[str, str]]:
    """strings: names of strings 1-6 when the guitar is not in standard tuning."""
    names = None
    if strings:   # open tunings repeat letters, so the inner strings get a number too
        order = {2: "2nd", 3: "3rd", 4: "4th", 5: "5th"}
        names = {k: f"{strings[k - 1]} ({order[k]})" for k in order}
        names[1], names[6] = f"high {strings[0]}", f"low {strings[5]}"
    out = []
    for c in chords:
        inside = [n for n in tab if c.start - 0.03 <= n.start < c.end]
        out.append(chord_tip(c, c.name(shape_shift), inside, names))
    return out
