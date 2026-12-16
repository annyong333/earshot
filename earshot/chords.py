"""Name the chords, one guess per beat, then smooth them into a chord chart."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from earshot.piano import Note

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
QUALITIES = {          # suffix: intervals above the root
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    # augmented (C-E-G#): a passing chord, e.g. the bass stepping C# -> C under
    # a C# minor chord on the way to F# minor (Alligator Song), which otherwise
    # read as C major though no G is played
    "aug": (0, 4, 8),
}
# simple triads are far more common, so the fancier ones must clearly fit better
PRIOR = {"": 0.06, "m": 0.06, "7": 0.0, "maj7": 0.0, "m7": 0.0, "sus2": -0.05, "sus4": -0.05, "aug": 0.0}
# Chords with another note in the bass ("slash chords", e.g. D/F#): the bass
# can be the chord's third or fifth, or a major chord can sit a step below
# its bass (F/G, a common way to lead into G). Each costs a little extra, so a
# passing bass note doesn't turn every chord into one. The fifth in the bass
# (C/G) is left out: it is rare on paper and mostly turned up passing notes.
THIRD, STEP = -0.08, -0.15
SLASH_BASS = {"": {4: THIRD, 2: STEP}, "m": {3: THIRD},
              "7": {4: THIRD}, "maj7": {4: THIRD}, "m7": {3: THIRD}}


@dataclass
class Chord:
    start: float
    end: float
    root: int      # pitch class 0-11 (sounding)
    quality: str
    bass: int | None = None   # pitch class of a bass note other than the root

    def name(self, transpose: int = 0, with_bass: bool = True) -> str:
        out = NAMES[(self.root - transpose) % 12] + self.quality
        if with_bass and self.bass is not None and self.bass != self.root:
            out += "/" + NAMES[(self.bass - transpose) % 12]
        return out

    def same(self, other: "Chord") -> bool:
        return (self.root, self.quality, self.bass) == (other.root, other.quality, other.bass)


def _templates():
    out = []
    for root in range(12):
        for q, ivs in QUALITIES.items():
            t = np.zeros(12)
            for i in ivs:
                t[(root + i) % 12] = 1.0
            t[root] = 1.3
            out.append((root, q, None, 0.0, t / np.linalg.norm(t)))
            for step, cost in SLASH_BASS.get(q, {}).items():
                b = (root + step) % 12
                ts = t.copy()
                ts[b] = max(ts[b], 1.0)
                out.append((root, q, b, cost, ts / np.linalg.norm(ts)))
    return out


LOW_BOOST = 1.0      # extra weight for notes below middle C (set by tuning)


def beat_chroma(notes: list[Note], edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """12-note loudness summary and bass-note summary for each beat span."""
    n = len(edges) - 1
    chroma, bass = np.zeros((n, 12)), np.zeros((n, 12))
    starts = np.array([x.start for x in notes])
    ends = np.array([x.end for x in notes])
    for i in range(n):
        a, b = edges[i], edges[i + 1]
        idx = np.nonzero((starts < b) & (ends > a))[0]
        if not len(idx):
            continue
        low = min(notes[j].pitch for j in idx)
        for j in idx:
            x = notes[j]
            w = (min(b, x.end) - max(a, x.start)) * x.velocity / 127
            chroma[i, x.pitch % 12] += w * (LOW_BOOST if x.pitch < 60 else 1.0)
            if x.pitch <= low + 2:
                bass[i, x.pitch % 12] += w
    return chroma, bass


def bass_stem_chroma(bass_wav: Path, edges: np.ndarray) -> np.ndarray:
    """Which note the bass track plays on each beat (12 values per beat,
    the loudest scaled to 1). Open strings ringing on the guitar can hide a
    chord change, but the bass note almost always shows the chord's root."""
    import librosa

    y, sr = librosa.load(str(bass_wav), sr=22050, mono=True)
    hop = 512
    cqt = np.abs(librosa.cqt(y, sr=sr, fmin=librosa.note_to_hz("E1"), n_bins=36,
                             bins_per_octave=12, hop_length=hop))
    # a beat can sit a hair before 0 s (exile's first beat was at -0.004 s,
    # after lining the beats up with the piano) or past the end of the track:
    # an empty slice there made NaNs that turned the whole song into one chord
    frames = np.clip(librosa.time_to_frames(edges, sr=sr, hop_length=hop), 0, cqt.shape[1] - 1)
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    out = np.zeros((len(edges) - 1, 12))
    level = np.zeros(len(edges) - 1)
    for i, (a, b) in enumerate(zip(frames[:-1], frames[1:])):
        spec = cqt[:, a:max(b, a + 1)].mean(1)
        for k, v in enumerate(spec):
            out[i, (4 + k) % 12] += v       # bin 0 is E
        out[i] /= out[i].max() + 1e-9
        level[i] = rms[a:max(b, a + 1)].mean()
    # How much to trust each beat: 0 when the bass is silent (a song's intro
    # often has none), rising to 1 once it plays near its usual loudness.
    db = 20 * np.log10(level / (np.percentile(level, 90) + 1e-12) + 1e-12)
    presence = np.clip((db + 30) / 15, 0, 1)
    return np.nan_to_num(out * presence[:, None])


def detect_chords(notes: list[Note], beats: np.ndarray, bass_wav: Path | None = None,
                  change_penalty: float = 0.12, bass_weight: float = 1.5,
                  low_note_weight: float = 0.25, slash_needs_full_chord: bool = True,
                  wrong_bass_cost: float = 0.0, off_grid: float = 3.0,
                  lone_note: bool = True) -> list[Chord]:
    edges = np.append(beats, beats[-1] + np.median(np.diff(beats)))
    chroma, bass = beat_chroma(notes, edges)
    stem_bass = bass_stem_chroma(bass_wav, edges) if bass_wav else None
    temps = _templates()
    # the clearly-loudest bass note on each beat, or -1 when none stands out
    def loudest(rows, margin):
        out = np.full(len(rows), -1)
        for i, r in enumerate(rows):
            top = np.sort(r)[::-1]
            if top[0] > 0 and top[1] <= margin * top[0]:
                out[i] = int(r.argmax())
        return out
    bass_top = loudest(bass, 0.5)
    stem_top = loudest(stem_bass, 0.6) if stem_bass is not None else np.full(len(bass), -1)
    n, k = len(chroma), len(temps)
    score = np.full((n, k), -1.0)
    for i in range(n):
        c = chroma[i]
        if c.sum() == 0:
            continue
        present = c / c.max() >= 0.2   # notes clearly played in this beat
        c = c / np.linalg.norm(c)
        bnorm = bass[i] / (bass[i].sum() + 1e-9)
        for j, (root, q, sb, cost, t) in enumerate(temps):
            # "sus" means the third is left out; if it is played, it is not sus
            if q.startswith("sus") and (present[(root + 3) % 12] or present[(root + 4) % 12]):
                continue
            # augmented needs its root and third: B and G alone is G/B, not B+. The
            # root may come from the bass track (Alligator Song: the bass guitar
            # plays C under the piano's E and G#)
            # (the raised fifth is often struck once and left ringing, so it
            # needn't be played on every beat)
            if q == "aug" and not (present[(root + 4) % 12] and (
                    present[root] or bass_top[i] == root or stem_top[i] == root)):
                continue
            # a slash chord needs that bass note to be plainly the loudest low note
            if sb is not None and not (bass_top[i] == sb or (stem_top[i] == sb)):
                continue
            # ...and the chord above it played in full: F-A-C over G is F/G, but
            # just D and A over an A bass is an A chord (Passenger Seat), not D/A
            if sb is not None and slash_needs_full_chord and not all(
                    present[(root + iv) % 12] for iv in QUALITIES[q][:3]):
                continue
            low = root if sb is None else sb
            score[i, j] = c @ t + low_note_weight * bnorm[low] + PRIOR[q] + cost
            # a clear bass note that isn't this chord's bass: Bm7 over an A in the
            # bass is far less likely than an A chord (Passenger Seat)
            if bass_top[i] >= 0 and bass_top[i] != low:
                score[i, j] -= wrong_bass_cost
            if stem_bass is not None:
                score[i, j] += bass_weight * (stem_bass[i, low] - stem_bass[i].mean())
        if lone_note and present.sum() == 1:
            # One note (or its octaves) says little about the chord. A lone bass
            # note is as often the fifth of the chord around it as its root
            # (exile: B-flat alone on beat 1 of every E-flat minor bar was read
            # as a B-flat chord). Chords with it as their fifth score as well as
            # the best chord with it as root, and the neighbouring beats decide.
            pc = int(present.argmax())
            as_root = [j for j, t in enumerate(temps) if t[0] == pc and t[2] is None and score[i, j] > -1]
            if as_root:
                best = score[i, as_root].max()
                for j, (root, q, sb, _, _) in enumerate(temps):
                    if sb is None and 7 in QUALITIES[q] and (root + 7) % 12 == pc and score[i, j] > -1:
                        score[i, j] = max(score[i, j], best)

    # Songs change chord on a steady rhythm (every bar, or every half bar),
    # but reading beat by beat, a lone bass note or a melody note can look
    # like a chord of its own (exile: a B-flat on beat 1 of every E-flat minor
    # bar read as "B-flat", an A-flat in the tune as "sus4"). So: a first
    # reading finds where changes usually fall, and a second one charges
    # `off_grid` times more for a change anywhere else.
    path = _best_path(score, np.full(n, change_penalty))
    grid = _change_grid(path)
    if grid is not None and off_grid != 1:
        period, phase = grid
        on = (np.arange(n) - phase) % period == 0
        path = _best_path(score, np.where(on, change_penalty, change_penalty * off_grid))

    chords: list[Chord] = []
    for i, j in enumerate(path):
        if chroma[i].sum() == 0:
            continue
        root, q, sb, _, _ = temps[j]
        here = Chord(float(edges[i]), float(edges[i + 1]), root, q, sb)
        if chords and chords[-1].same(here) and abs(chords[-1].end - edges[i]) < 1e-6:
            chords[-1].end = here.end
        else:
            chords.append(here)
    return chords


def _best_path(score: np.ndarray, penalty: np.ndarray) -> list[int]:
    """Viterbi: the chord for each beat that best fits the notes, with
    `penalty[i]` charged for changing chord at beat i."""
    n, k = score.shape
    total = score[0].copy()
    back = np.zeros((n, k), dtype=int)
    for i in range(1, n):
        best_prev = total.argmax()
        switch = total[best_prev] - penalty[i]
        back[i] = np.where(switch > total, best_prev, np.arange(k))
        total = np.maximum(total, switch) + score[i]
    path = [int(total.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    path.reverse()
    return path


def _change_grid(path: list[int], share: float = 0.6) -> tuple[int, int] | None:
    """(period, phase) in beats of the song's chord rhythm: the longest period
    (4, 3, then 2 beats) at which at least `share` of the chord changes fall
    on the same beat of the cycle; None when changes follow no steady rhythm."""
    changes = np.array([i for i in range(1, len(path)) if path[i] != path[i - 1]])
    if len(changes) < 8:
        return None
    for period in (4, 3, 2):
        counts = np.bincount(changes % period, minlength=period)
        if counts.max() >= share * len(changes):
            return period, int(counts.argmax())
    return None


def tidy_chords(chords: list[Chord], beat: float) -> list[Chord]:
    """Clean up the chord chart so it reads the way a songbook would.

    - A short sus chord right next to the plain chord with the same root is
      usually that chord with an open string ringing over it, so it is folded
      in (e.g. D Dsus4 D becomes one D).
    - A chord lasting under one beat is absorbed by its longer neighbour.
    """
    out = [Chord(c.start, c.end, c.root, c.quality, c.bass) for c in chords]

    def neighbours(i):
        return [j for j in (i - 1, i + 1) if 0 <= j < len(out)
                and (abs(out[j].end - out[i].start) < 1e-6 or abs(out[i].end - out[j].start) < 1e-6)]

    changed = True
    while changed:
        changed = False
        for i, c in enumerate(out):
            dur = c.end - c.start
            if c.quality.startswith("sus") and dur < 2.5 * beat:
                same = [j for j in neighbours(i) if out[j].root == c.root
                        and not out[j].quality.startswith("sus")]
                if same:
                    c.quality, c.bass = out[same[0]].quality, out[same[0]].bass
                    changed = True
            elif dur < 0.75 * beat:
                nb = neighbours(i)
                if nb:
                    j = max(nb, key=lambda j: out[j].end - out[j].start)
                    c.root, c.quality, c.bass = out[j].root, out[j].quality, out[j].bass
                    changed = True
        merged: list[Chord] = []
        for c in out:
            if merged and merged[-1].same(c) and abs(merged[-1].end - c.start) < 1e-6:
                merged[-1].end = c.end
            else:
                merged.append(c)
        changed = changed and len(merged) < len(out)
        out = merged
    return out
