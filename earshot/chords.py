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
}
# simple triads are far more common, so the fancier ones must clearly fit better
PRIOR = {"": 0.06, "m": 0.06, "7": 0.0, "maj7": 0.0, "m7": 0.0, "sus2": -0.05, "sus4": -0.05}


@dataclass
class Chord:
    start: float
    end: float
    root: int      # pitch class 0-11 (sounding)
    quality: str

    def name(self, transpose: int = 0) -> str:
        return NAMES[(self.root - transpose) % 12] + self.quality


def _templates():
    out = []
    for root in range(12):
        for q, ivs in QUALITIES.items():
            t = np.zeros(12)
            for i in ivs:
                t[(root + i) % 12] = 1.0
            t[root] = 1.3
            out.append((root, q, t / np.linalg.norm(t)))
    return out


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
            chroma[i, x.pitch % 12] += w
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
    frames = librosa.time_to_frames(edges, sr=sr, hop_length=hop)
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
    return out * presence[:, None]


def detect_chords(notes: list[Note], beats: np.ndarray, bass_wav: Path | None = None,
                  change_penalty: float = 0.12, bass_weight: float = 1.5) -> list[Chord]:
    edges = np.append(beats, beats[-1] + np.median(np.diff(beats)))
    chroma, bass = beat_chroma(notes, edges)
    stem_bass = bass_stem_chroma(bass_wav, edges) if bass_wav else None
    temps = _templates()
    n, k = len(chroma), len(temps)
    score = np.full((n, k), -1.0)
    for i in range(n):
        c = chroma[i]
        if c.sum() == 0:
            continue
        present = c / c.max() >= 0.2   # notes clearly played in this beat
        c = c / np.linalg.norm(c)
        bnorm = bass[i] / (bass[i].sum() + 1e-9)
        for j, (root, q, t) in enumerate(temps):
            # "sus" means the third is left out; if it is played, it is not sus
            if q.startswith("sus") and (present[(root + 3) % 12] or present[(root + 4) % 12]):
                continue
            score[i, j] = c @ t + 0.25 * bnorm[root] + PRIOR[q]
            if stem_bass is not None:
                score[i, j] += bass_weight * (stem_bass[i, root] - stem_bass[i].mean())

    # Viterbi: reward fit, charge a small fee for each chord change
    total = score[0].copy()
    back = np.zeros((n, k), dtype=int)
    for i in range(1, n):
        best_prev = total.argmax()
        stay = total
        switch = total[best_prev] - change_penalty
        take_switch = switch > stay
        back[i] = np.where(take_switch, best_prev, np.arange(k))
        total = np.maximum(stay, switch) + score[i]
    path = [int(total.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    path.reverse()

    chords: list[Chord] = []
    for i, j in enumerate(path):
        if chroma[i].sum() == 0:
            continue
        root, q, _ = temps[j]
        if chords and chords[-1].root == root and chords[-1].quality == q \
                and abs(chords[-1].end - edges[i]) < 1e-6:
            chords[-1].end = float(edges[i + 1])
        else:
            chords.append(Chord(float(edges[i]), float(edges[i + 1]), root, q))
    return chords


def tidy_chords(chords: list[Chord], beat: float) -> list[Chord]:
    """Clean up the chord chart so it reads the way a songbook would.

    - A short sus chord right next to the plain chord with the same root is
      usually that chord with an open string ringing over it, so it is folded
      in (e.g. D Dsus4 D becomes one D).
    - A chord lasting under one beat is absorbed by its longer neighbour.
    """
    out = [Chord(c.start, c.end, c.root, c.quality) for c in chords]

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
                    c.quality = out[same[0]].quality
                    changed = True
            elif dur < 0.75 * beat:
                nb = neighbours(i)
                if nb:
                    j = max(nb, key=lambda j: out[j].end - out[j].start)
                    c.root, c.quality = out[j].root, out[j].quality
                    changed = True
        merged: list[Chord] = []
        for c in out:
            if merged and merged[-1].root == c.root and merged[-1].quality == c.quality \
                    and abs(merged[-1].end - c.start) < 1e-6:
                merged[-1].end = c.end
            else:
                merged.append(c)
        changed = changed and len(merged) < len(out)
        out = merged
    return out
