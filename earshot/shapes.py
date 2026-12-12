"""Standard fingerings for common open-chord shapes.

When the notes under a chord match the shape a guitarist would hold, the
lesson shows the fingers a teacher would use for that shape, rather than a
guess made note by note.
"""
from __future__ import annotations

from earshot.chords import Chord
from earshot.fretting import TabNote

# shape name: {string: (fret, finger)}, strings numbered 1 (high E) to 6 (low E)
SHAPES: dict[str, dict[int, tuple[int, int]]] = {
    "C":     {5: (3, 3), 4: (2, 2), 2: (1, 1)},
    "Cmaj7": {5: (3, 3), 4: (2, 2)},
    "C7":    {5: (3, 3), 4: (2, 2), 3: (3, 4), 2: (1, 1)},
    "D":     {3: (2, 1), 2: (3, 3), 1: (2, 2)},
    "Dsus4": {3: (2, 1), 2: (3, 3), 1: (3, 4)},
    "Dsus2": {3: (2, 1), 2: (3, 3)},
    "D7":    {3: (2, 2), 2: (1, 1), 1: (2, 3)},
    "Dm":    {3: (2, 2), 2: (3, 3), 1: (1, 1)},
    "E":     {5: (2, 2), 4: (2, 3), 3: (1, 1)},
    "E7":    {5: (2, 2), 3: (1, 1)},
    "Em":    {5: (2, 2), 4: (2, 3)},
    "Em7":   {5: (2, 1), 4: (2, 2), 2: (3, 3)},
    "Esus4": {5: (2, 2), 4: (2, 3), 3: (2, 4)},
    "F":     {6: (1, 1), 5: (3, 3), 4: (3, 4), 3: (2, 2), 2: (1, 1), 1: (1, 1)},
    "Fmaj7": {4: (3, 3), 3: (2, 2), 2: (1, 1)},
    "G":     {6: (3, 2), 5: (2, 1), 2: (3, 3), 1: (3, 4)},
    "G7":    {6: (3, 3), 5: (2, 2), 1: (1, 1)},
    "A":     {4: (2, 1), 3: (2, 2), 2: (2, 3)},
    "A7":    {4: (2, 2), 2: (2, 3)},
    "Am":    {4: (2, 2), 3: (2, 3), 2: (1, 1)},
    "Am7":   {4: (2, 2), 2: (1, 1)},
    "Asus2": {4: (2, 1), 3: (2, 2)},
    "Asus4": {4: (2, 1), 3: (2, 2), 2: (3, 3)},
}


def apply_shape_fingers(tab: list[TabNote], chords: list[Chord], shape_shift: int) -> int:
    """Use the standard fingers for notes that sit in the chord's usual shape.
    Returns how many notes were changed."""
    changed = 0
    for c in chords:
        shape = SHAPES.get(c.name(shape_shift, with_bass=False))
        if not shape:
            continue
        for n in tab:
            if c.start - 0.03 <= n.start < c.end and n.fret > 0:
                pos = shape.get(n.string)
                if pos and pos[0] == n.fret and n.finger != pos[1]:
                    n.finger = pos[1]
                    changed += 1
    return changed
