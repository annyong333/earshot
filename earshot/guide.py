"""Song guide: the big picture of a song, the way a piano tutorial explains it.

Instead of every note, the guide describes:
- the key and mode,
- the chords bar by bar, as names and as numbers (Roman numerals), so the
  pattern shows ("i - VI - III - VII"),
- the main progression (the chord pattern the song keeps coming back to),
- the song map: sections built from repeated chord patterns, named Intro /
  Verse / Chorus / Bridge / Outro using where the singing is,
- (later) the left-hand pattern and the recurring flourishes.

This module is the analysis; it returns plain data (`analyze`) that the guide
page and the written explanation are made from.

    python -m earshot.guide <song folder>      print the analysis of a finished song
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from earshot.chords import Chord
from earshot.notation import beats_to_time

NOTE_NAMES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
NUMERALS = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]
MINORISH = {"m", "m7"}


def simple_name(c: Chord) -> str:
    """The chord as a plain major or minor triad ("Gm", "Bb"): the shape that
    matters for spotting a repeated progression; sus and 7th colours vary."""
    return NOTE_NAMES[c.root] + ("m" if c.quality in MINORISH else "")


def roman(c: Chord, tonic: int) -> str:
    """The chord as a number in the key: upper case major, lower case minor."""
    num = NUMERALS[(c.root - tonic) % 12]
    if c.quality in MINORISH:
        num = num.lower()
    extra = {"7": "7", "maj7": "maj7", "m7": "7", "sus2": "sus2", "sus4": "sus4"}.get(c.quality, "")
    return num + extra


def chord_label(c: Chord) -> str:
    """Display name with flats where a pianist would read them."""
    out = NOTE_NAMES[c.root] + c.quality
    if c.bass is not None and c.bass != c.root:
        out += "/" + NOTE_NAMES[c.bass]
    return out


@dataclass
class Bar:
    number: int                 # 1-based, as on the sheet music
    start: float                # seconds in the recording
    end: float
    chords: list[tuple[float, Chord]] = field(default_factory=list)   # (beat in bar, chord)

    def signature(self) -> tuple[str, ...]:
        names = [simple_name(c) for _, c in self.chords]
        return tuple(n for i, n in enumerate(names) if i == 0 or n != names[i - 1]) or ("-",)


def bars_with_chords(chords: list[Chord], beats: np.ndarray, first: int, per_bar: int) -> list[Bar]:
    """Each bar and the chords that sound in it (a chord counts if it lasts at
    least one beat inside the bar, or starts the bar)."""
    n_bars = int((len(beats) - 1 - first) // per_bar)
    bars = []
    for b in range(n_bars):
        s_beat = first + b * per_bar
        start, end = beats_to_time(s_beat, beats), beats_to_time(s_beat + per_bar, beats)
        beat_len = (end - start) / per_bar
        inside = []
        for c in chords:
            overlap = min(c.end, end) - max(c.start, start)
            if overlap >= 0.9 * beat_len or (c.start <= start + 0.1 * beat_len < c.end and overlap > 0):
                inside.append((round(max(c.start - start, 0) / beat_len, 2), c))
        merged: list[tuple[float, Chord]] = []
        for pos, c in sorted(inside, key=lambda x: x[0]):
            if merged and merged[-1][1].same(c):
                continue
            merged.append((pos, c))
        bars.append(Bar(b + 1, start, end, merged))
    return bars


def main_progression(bars: list[Bar], lengths=(4, 8, 2)) -> tuple[int, tuple]:
    """The chord pattern (a run of bars) the song repeats most, as
    (length in bars, tuple of bar signatures). Longer patterns win ties, and a
    4-bar pattern is preferred over its doubled 8-bar version."""
    sigs = [b.signature() for b in bars]
    best = (0.0, 4, ())
    for length in lengths:
        counts = Counter(tuple(sigs[i:i + length]) for i in range(len(sigs) - length + 1))
        for pattern, count in counts.items():
            if count < 2 or all(p == ("-",) for p in pattern):
                continue
            # a pattern that is just one bar repeated isn't a progression
            if len(set(pattern)) == 1 and length > 1:
                continue
            score = count * length * (1.15 if length == 4 else 1.0)
            if score > best[0]:
                best = (score, length, pattern)
    return best[1], best[2]


def _similar(a: list[tuple], b: list[tuple]) -> float:
    return sum(x == y for x, y in zip(a, b)) / max(len(a), 1)


def song_map(bars: list[Bar], block: int, singing: np.ndarray) -> list[dict]:
    """Sections from repeated chord blocks.

    The song is cut into blocks of `block` bars (the main progression's
    length). Blocks with mostly the same chords get the same letter (A, B,
    ...); runs of the same letter form a section. `singing` is how much voice
    each bar has (0-1). Names follow how songs are usually built: the opening
    without singing is the Intro, the first sung part the Verse, the sung part
    that returns most (other than the verse) the Chorus, a part heard once in
    the second half the Bridge, the closing without singing the Outro."""
    sigs = [b.signature() for b in bars]
    blocks = [list(range(i, min(i + block, len(bars)))) for i in range(0, len(bars), block)]
    letters: list[str] = []
    reps: list[list[tuple]] = []
    for blk in blocks:
        s = [sigs[i] for i in blk]
        for j, r in enumerate(reps):
            if _similar(s, r) >= 0.75:
                letters.append(chr(65 + j))
                break
        else:
            reps.append(s)
            letters.append(chr(65 + len(reps) - 1))
    # runs of the same letter -> sections
    sections = []
    for i, (blk, letter) in enumerate(zip(blocks, letters)):
        sung = float(np.mean(singing[blk[0]:blk[-1] + 1])) if len(singing) else 0.0
        if sections and sections[-1]["letter"] == letter:
            s = sections[-1]
            s["bars"][1] = blk[-1] + 1
            s["sung"].append(sung)
        else:
            sections.append({"letter": letter, "bars": [blk[0] + 1, blk[-1] + 1], "sung": [sung]})
    for s in sections:
        s["sung"] = float(np.mean(s["sung"]))
        s["start"], s["end"] = bars[s["bars"][0] - 1].start, bars[s["bars"][1] - 1].end
        s["progression"] = [list(sigs[i]) for i in range(s["bars"][0] - 1, min(s["bars"][0] - 1 + block, len(bars)))]

    sung = [s for s in sections if s["sung"] >= 0.3]
    names: dict[str, str] = {}
    if sung:
        verse = sung[0]["letter"]
        names[verse] = "Verse"
        counts = Counter(s["letter"] for s in sung if s["letter"] != verse)
        if counts:
            chorus, n = counts.most_common(1)[0]
            if n >= 2 or len(counts) == 1:
                names[chorus] = "Chorus"
    half = bars[len(bars) // 2].start if bars else 0
    letter_count = Counter(s["letter"] for s in sections)
    first_sung = next((i for i, s in enumerate(sections) if s["sung"] >= 0.3), len(sections))
    last_sung = max((i for i, s in enumerate(sections) if s["sung"] >= 0.3), default=-1)
    for i, s in enumerate(sections):
        if i < first_sung:
            s["name"] = "Intro"
        elif i > last_sung:
            s["name"] = "Outro"
        elif s["letter"] in names:
            s["name"] = names[s["letter"]]
        elif letter_count[s["letter"]] == 1 and s["start"] >= half:
            s["name"] = "Bridge" if s["sung"] >= 0.3 else "Instrumental break"
        else:
            s["name"] = "Interlude" if s["sung"] < 0.3 else f"Section {s['letter']}"
    return sections


def bar_features(wav: Path, bars: list[Bar]) -> np.ndarray:
    """Per bar: the average harmony (12-note chroma), split into the bar's two
    halves so the chord movement within a bar counts too. From the recording
    (minus vocals), not from detected chord names: one wrongly named chord
    shouldn't make two repeats of the same verse look different."""
    import librosa
    import soundfile as sf

    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    hop = 2048
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    t = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop)
    feats = []
    for b in bars:
        mid = (b.start + b.end) / 2
        halves = []
        for a, z in ((b.start, mid), (mid, b.end)):
            sel = (t >= a) & (t < z)
            v = chroma[:, sel].mean(axis=1) if sel.any() else np.zeros(12)
            halves.append(v / (np.linalg.norm(v) + 1e-9))
        feats.append(np.concatenate(halves))
    return np.array(feats)


def song_map_by_sound(bars: list[Bar], feats: np.ndarray, singing: np.ndarray,
                      phrase: int = 4, same: float = 0.85) -> list[dict]:
    """Sections from how the bars sound.

    1. Bar-to-bar similarity of harmony. 2. Section breaks only at phrase
    starts (every `phrase` bars), where the music before and after differ
    most (a "novelty" peak), keeping sections at least 2 phrases long unless
    the singing starts or stops. 3. Sections whose bars match one another
    (average similarity >= `same`, compared bar by bar from the start) share a
    letter. Names as in `song_map`."""
    n = len(bars)
    if n == 0:
        return []
    S = feats @ feats.T / 2                      # each half normalised: 0..1
    # novelty at each phrase start: similarity within the 2 phrases either side
    # vs across them (checkerboard)
    starts = list(range(phrase, n, phrase))
    novelty = {}
    for p in starts:
        a, b = max(p - 2 * phrase, 0), min(p + 2 * phrase, n)
        within = (S[a:p, a:p].mean() + S[p:b, p:b].mean()) / 2
        across = S[a:p, p:b].mean()
        sing_change = abs(singing[a:p].mean() - singing[p:b].mean())
        novelty[p] = (within - across) + 0.5 * sing_change
    vals = np.array(list(novelty.values()))
    cut = float(np.median(vals)) if len(vals) else 0
    breaks = [0]
    for p in starts:
        before = novelty.get(p - phrase, -1); after = novelty.get(p + phrase, -1)
        peak = novelty[p] >= before and novelty[p] >= after and novelty[p] > cut
        sing_flip = (singing[max(p - phrase, 0):p].mean() < 0.3) != (singing[p:p + phrase].mean() < 0.3)
        if (peak and p - breaks[-1] >= 2 * phrase) or (sing_flip and p - breaks[-1] >= phrase):
            breaks.append(p)
    breaks.append(n)
    sections = []
    for a, z in zip(breaks, breaks[1:]):
        sections.append({"bars": [a + 1, z], "sung": float(singing[a:z].mean())})
    # letters: compare sections bar by bar from their starts
    reps: list[tuple[int, int]] = []
    for s in sections:
        a, z = s["bars"][0] - 1, s["bars"][1]
        for j, (ra, rz) in enumerate(reps):
            k = min(z - a, rz - ra)
            if k >= phrase and np.mean([S[a + i, ra + i] for i in range(k)]) >= same:
                s["letter"] = chr(65 + j)
                break
        else:
            reps.append((a, z))
            s["letter"] = chr(65 + len(reps) - 1)
    sigs = [b.signature() for b in bars]
    for s in sections:
        a = s["bars"][0] - 1
        s["start"], s["end"] = bars[a].start, bars[s["bars"][1] - 1].end
        s["progression"] = [list(sigs[i]) for i in range(a, min(a + phrase, s["bars"][1]))]
    _name_sections(sections, bars)
    return sections


def song_map_by_phrases(bars: list[Bar], feats: np.ndarray, singing: np.ndarray,
                        phrase: int = 8, same: float = 0.8) -> list[dict]:
    """Sections as 8-bar phrases (the usual building block of a song), lined
    up with where the singing starts; matching phrases share a letter, and
    neighbouring phrases with the same letter join into one section."""
    n = len(bars)
    if n == 0:
        return []
    S = feats @ feats.T / 2
    sung_bar = np.where(singing >= 0.3)[0]
    first = int(sung_bar[0]) if len(sung_bar) else 0
    # the intro is whatever comes before the singing; phrases start there
    edges = [0] if first == 0 else [0, first]
    while edges[-1] + phrase < n:
        edges.append(edges[-1] + phrase)
    edges.append(n)
    if edges[-1] - edges[-2] < phrase // 2 and len(edges) > 2:   # tiny leftover joins the last phrase
        edges.pop(-2)
    pieces = [(a, z) for a, z in zip(edges, edges[1:]) if z > a]
    reps: list[tuple[int, int]] = []
    letters = []
    for a, z in pieces:
        for j, (ra, rz) in enumerate(reps):
            k = min(z - a, rz - ra)
            if k >= 4 and np.mean([S[a + i, ra + i] for i in range(k)]) >= same:
                letters.append(chr(65 + j)); break
        else:
            reps.append((a, z)); letters.append(chr(65 + len(reps) - 1))
    sections: list[dict] = []
    sigs = [b.signature() for b in bars]
    for (a, z), letter in zip(pieces, letters):
        sung = float(singing[a:z].mean())
        prev = sections[-1] if sections else None
        if prev and prev["letter"] == letter and (prev["sung"] >= 0.3) == (sung >= 0.3):
            prev["bars"][1] = z
            prev["end"] = bars[z - 1].end
            continue
        sections.append({"letter": letter, "bars": [a + 1, z], "sung": sung,
                         "start": bars[a].start, "end": bars[z - 1].end,
                         "progression": [list(sigs[i]) for i in range(a, min(a + 4, z))]})
    _name_sections(sections, bars)
    return sections


def _name_sections(sections: list[dict], bars: list[Bar]) -> None:
    sung = [s for s in sections if s["sung"] >= 0.3]
    names: dict[str, str] = {}
    if sung:
        verse = sung[0]["letter"]
        names[verse] = "Verse"
        counts = Counter(s["letter"] for s in sung if s["letter"] != verse)
        if counts:
            chorus, k = counts.most_common(1)[0]
            if k >= 2:
                names[chorus] = "Chorus"
    half = bars[len(bars) // 2].start if bars else 0
    letter_count = Counter(s["letter"] for s in sections)
    first_sung = next((i for i, s in enumerate(sections) if s["sung"] >= 0.3), len(sections))
    last_sung = max((i for i, s in enumerate(sections) if s["sung"] >= 0.3), default=-1)
    for i, s in enumerate(sections):
        if i < first_sung:
            s["name"] = "Intro"
        elif i > last_sung:
            s["name"] = "Outro"
        elif s["letter"] in names:
            s["name"] = names[s["letter"]]
        elif s["sung"] < 0.3:
            s["name"] = "Instrumental"
        elif letter_count[s["letter"]] == 1 and s["start"] >= half:
            s["name"] = "Bridge"
        else:
            s["name"] = f"Part {s['letter']}"


def singing_per_bar(vocals_wav: Path, bars: list[Bar]) -> np.ndarray:
    """0-1 per bar: how much of the bar has the singer clearly audible."""
    import soundfile as sf

    if not vocals_wav.exists() or not bars:
        return np.zeros(len(bars))
    y, sr = sf.read(str(vocals_wav), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    hop = sr // 10
    frames = y[: len(y) // hop * hop].reshape(-1, hop)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    loud = db > np.percentile(db, 90) - 25
    out = []
    for b in bars:
        seg = loud[int(b.start * 10):int(b.end * 10)]
        out.append(float(seg.mean()) if len(seg) else 0.0)
    return np.array(out)


def analyze(chords: list[Chord], beats: np.ndarray, first: int, per_bar: int,
            tonic: int, mode: str, vocals_wav: Path, music_wav: Path) -> dict:
    """`music_wav`: the song without vocals (for the song map)."""
    bars = bars_with_chords(chords, beats, first, per_bar)
    length, pattern = main_progression(bars)
    singing = singing_per_bar(vocals_wav, bars)
    sections = song_map_by_phrases(bars, bar_features(music_wav, bars), singing)
    # chord vocabulary: how long each chord sounds in total
    use = Counter()
    for c in chords:
        use[chord_label(c)] += c.end - c.start
    by_label = {chord_label(c): c for c in chords}
    return {
        "key": {"tonic": NOTE_NAMES[tonic], "mode": mode},
        "beats_per_bar": per_bar,
        "tempo_bpm": round(60 / float(np.median(np.diff(beats)))),
        "main_progression": {"bars": length, "chords": [list(p) for p in pattern],
                             "numerals": [[roman(_chord_from_simple(n), tonic) for n in p] for p in pattern]},
        "chords_used": [{"name": n, "numeral": roman(by_label[n], tonic), "seconds": round(t, 1)}
                        for n, t in use.most_common()],
        "sections": [{k: v for k, v in s.items() if k != "letter"} | {"pattern": s["letter"]} for s in sections],
        "bars": [{"bar": b.number, "start": round(b.start, 2),
                  "chords": [[pos, chord_label(c), roman(c, tonic)] for pos, c in b.chords]} for b in bars],
    }


def _chord_from_simple(name: str) -> Chord:
    minor = name.endswith("m")
    root = NOTE_NAMES.index(name[:-1] if minor else name) if name != "-" else 0
    return Chord(0, 0, root, "m" if minor else "")
