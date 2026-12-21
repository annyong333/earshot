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

FLATS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES = list(FLATS)   # set for each song's key by `spell_for_key`


def spell_for_key(tonic: int, mode: str) -> None:
    """Sharps in sharp keys (D major: F#/A#, not Gb/Bb), flats in flat keys."""
    from music21 import key as m21key

    sharps = m21key.Key(SHARPS[tonic], mode).sharps
    NOTE_NAMES[:] = SHARPS if sharps > 0 else FLATS
    if sharps == 0:   # C major / A minor: the usual mixed spelling
        NOTE_NAMES[:] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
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
    extra = {"7": "7", "maj7": "maj7", "m7": "7", "sus2": "sus2", "sus4": "sus4", "aug": "+"}.get(c.quality, "")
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
        # a sus chord next to the plain chord on the same root just decorates it (Bsus4 -> Bm)
        cs = [c for _, c in self.chords]
        cs = [c for k, c in enumerate(cs) if not (c.quality.startswith("sus") and any(
              o.root == c.root and not o.quality.startswith("sus") for o in cs[max(k - 1, 0):k + 2]))]
        names = [simple_name(c) for c in cs]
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
    """The chord pattern the song keeps coming back to, as (length in bars,
    tuple of bar signatures). Repeats may differ in one bar (a misheard chord
    shouldn't hide the pattern); the result takes the most common chord at
    each position. The first length that comes back at least 3 times wins
    (a 4-bar pattern is the natural teaching unit)."""
    sigs = [b.signature() for b in bars]
    fallback = (lengths[0], ())
    for length in lengths:
        windows = [tuple(sigs[i:i + length]) for i in range(len(sigs) - length + 1)]
        allowed = 1 if length >= 3 else 0
        best = None
        for i, w in enumerate(windows):
            if len({c for bar in w for c in bar if c != "-"}) < 2:
                continue
            # starts of non-overlapping windows that match this one (up to `allowed` bars differ)
            hits, last = [], -length
            for j, v in enumerate(windows):
                if j >= last + length and sum(x != y for x, y in zip(w, v)) <= allowed:
                    hits.append(j); last = j
            if best is None or len(hits) > len(best[1]):
                best = (i, hits)
        if not best or len(best[1]) < 2:
            continue
        consensus = tuple(Counter(windows[j][k] for j in best[1]).most_common(1)[0][0] for k in range(length))
        if len(best[1]) >= 3:
            return length, consensus
        if not fallback[1]:
            fallback = (length, consensus)
    return fallback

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


def texture_per_bar(placed: list, n_bars: int, per_bar: int) -> np.ndarray:
    """How the piano is played in each bar: [note starts per beat, notes per
    start]. Passenger Seat's B section rolls single notes (about 3 starts a
    beat, 1 note each); its C section plays block chords (about 1.5 starts a
    beat, 3 notes each). Same chords, very different part."""
    out = np.zeros((n_bars, 2))
    for b in range(n_bars):
        ns = [p for p in placed if b * per_bar <= p.start < (b + 1) * per_bar]
        starts = len({round(p.start * 12) for p in ns})
        out[b] = (starts / per_bar, len(ns) / starts if starts else 0.0)
    return out


def _texture_gap(a: np.ndarray, b: np.ndarray) -> float:
    """0 (played the same way) .. 1 (very differently), for two stretches of bars."""
    x, y = a.mean(axis=0), b.mean(axis=0)
    return float(np.mean([abs(p - q) / max(p, q, 1e-9) for p, q in zip(x, y)]))


def repeat_length(feats: np.ndarray, per_bar: int) -> int | None:
    """How many bars until the music repeats: the bar distance at which the
    song best matches itself, among lengths a song section usually has
    (16 to 64 beats). Passenger Seat's sections are 48 beats (16 bars of
    3/4); assuming 32 cut them in the middle."""
    n = len(feats)
    if n < 8:
        return None
    S = feats @ feats.T / 2
    best = None
    for lag in range(2, n // 2 + 1):
        beats = lag * per_bar
        if not 16 <= beats <= 64:
            continue
        sim = float(np.mean([S[i, i + lag] for i in range(n - lag)]))
        # a slight preference for the usual 32 beats, so near-ties don't pick odd lengths
        sim += 0.01 if beats == 32 else 0.0
        if best is None or sim > best[0]:
            best = (sim, lag)
    return best[1] if best else None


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
                        phrase: int = 8, same: float = 0.8, music_wav: Path | None = None,
                        phrases_out: list | None = None, texture: np.ndarray | None = None) -> list[dict]:
    """Sections as 8-bar phrases (the usual building block of a song), lined
    up with where the singing starts; matching phrases share a letter, and
    neighbouring phrases with the same letter join into one section."""
    n = len(bars)
    if phrases_out is None:
        phrases_out = []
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
            if k >= max(2, phrase // 2) and np.mean([S[a + i, ra + i] for i in range(k)]) >= same:
                letters.append(chr(65 + j)); break
        else:
            reps.append((a, z)); letters.append(chr(65 + len(reps) - 1))
    sigs = [b.signature() for b in bars]
    loud = _loudness_per_bar(music_wav, bars) if music_wav else np.zeros(n)
    phrases_out.clear()
    for i, ((a, z), letter) in enumerate(zip(pieces, letters)):
        # harmony match, minus how differently the piano is played (block chords vs a rolling pattern)
        sims = [(j, float(np.mean([S[a + k, pa + k] for k in range(min(z - a, pz - pa))]))
                 - (0.3 * _texture_gap(texture[a:z], texture[pa:pz]) if texture is not None else 0.0))
                for j, (pa, pz) in enumerate(pieces[:i]) if min(z - a, pz - pa) > 0]
        tex = texture[a:z].mean(axis=0) if texture is not None else (0.0, 0.0)
        phrases_out.append({"phrase": i, "bars": [a + 1, z], "start": round(bars[a].start, 1),
                            "end": round(bars[z - 1].end, 1),
                            "sung": round(float(singing[a:z].mean()), 2),
                            "loudness_db": round(float(loud[a:z].mean()), 1),
                            "chords": [list(sigs[k]) for k in range(a, z)],
                            "playing": {"note_starts_per_beat": round(float(tex[0]), 1),
                                        "notes_per_start": round(float(tex[1]), 1)},
                            "most_like_earlier": [{"phrase": j, "similarity": round(v, 2)}
                                                  for j, v in sorted(sims, key=lambda x: -x[1])[:3]]})
    sections: list[dict] = []
    for (a, z), letter in zip(pieces, letters):
        sung = float(singing[a:z].mean())
        prev = sections[-1] if sections else None
        if prev and prev["letter"] == letter and (prev["sung"] >= 0.3) == (sung >= 0.3):
            prev["bars"][1] = z
            prev["end"] = bars[z - 1].end
            continue
        sections.append({"letter": letter, "bars": [a + 1, z], "sung": sung,
                         "start": bars[a].start, "end": bars[z - 1].end,
                         "progression": [list(sigs[i]) for i in range(a, min(a + max(4, phrase // 2), z))]})
    _name_sections(sections, bars)
    return sections


def _loudness_per_bar(wav: Path, bars: list[Bar]) -> np.ndarray:
    import soundfile as sf

    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    out = []
    for b in bars:
        seg = y[int(b.start * sr):int(b.end * sr)]
        out.append(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) if len(seg) else -99.0)
    return np.array(out)


def sections_from_names(phrases: list[dict], groups: list[dict]) -> list[dict] | None:
    """Sections from Claude's grouping of the phrases ([{"name", "phrases": [i, ...]}]).
    None if the grouping doesn't cover every phrase exactly once."""
    name_of: dict[int, str] = {}
    for g in groups:
        for i in g.get("phrases", []):
            if not isinstance(i, int) or i in name_of:
                return None
            name_of[i] = str(g.get("name", "Part"))
    if sorted(name_of) != list(range(len(phrases))):
        return None
    letters: dict[str, str] = {}
    out: list[dict] = []
    for p in phrases:
        name = name_of[p["phrase"]]
        letters.setdefault(name, chr(65 + len(letters)))
        if out and out[-1]["name"] == name:
            out[-1]["bars"][1] = p["bars"][1]
            out[-1]["end_phrase"] = p["phrase"]
            out[-1]["end"] = p["end"]
            continue
        if out:
            out[-1]["end"] = p["start"]
        out.append({"name": name, "pattern": letters[name], "bars": list(p["bars"]), "start": p["start"], "end": p["end"],
                    "sung": p["sung"], "progression": p["chords"][:4], "end_phrase": p["phrase"]})
    return out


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


def progression_steps(bars: list[Bar], pattern: tuple, beats_per_bar: int) -> list[tuple[Chord, float]]:
    """The main progression's real chords, with how many beats each lasts,
    taken from its first appearance in the song."""
    sigs = [b.signature() for b in bars]
    L = len(pattern)
    at = next((i for i in range(len(sigs) - L + 1) if tuple(sigs[i:i + L]) == tuple(pattern)), None)
    if at is None:   # the closest stretch (a repeat may differ in a bar)
        diffs = [sum(x != y for x, y in zip(sigs[i:i + L], pattern)) for i in range(len(sigs) - L + 1)]
        if not diffs:
            return []
        at = int(np.argmin(diffs))
    steps: list[tuple[Chord, float]] = []
    for b in bars[at:at + L]:
        marks = [pos for pos, _ in b.chords] + [beats_per_bar]
        for (pos, c), nxt in zip(b.chords, marks[1:]):
            length = max(nxt - pos, 0.5)
            if steps and steps[-1][0].same(c):
                steps[-1] = (steps[-1][0], steps[-1][1] + length)
            else:
                steps.append((c, length))
    # round to half beats so the practice version is steady
    return [(c, max(0.5, round(n * 2) / 2)) for c, n in steps]


def analyze(chords: list[Chord], placed: list, beats: np.ndarray, first: int, per_bar: int,
            tonic: int, mode: str, vocals_wav: Path, music_wav: Path,
            notes: list | None = None, bass_wav: Path | None = None) -> dict:
    """`placed`: the lesson's written notes; `music_wav`: the song without vocals;
    `notes` (in seconds) and `bass_wav` give the bass note under each chord."""
    from earshot.notation import split_hands

    spell_for_key(tonic, mode)
    bars = bars_with_chords(chords, beats, first, per_bar)
    # phrases are about 32 beats (8 bars of 4/4, 4 bars of 6/4) and a
    # progression about 16 (4 bars of 4/4, 2 or 3 of 6/4)
    feats = bar_features(music_wav, bars)
    phrase = repeat_length(feats, per_bar) or max(2, round(32 / per_bar))
    # the progression is the phrase if that's short (up to 32 beats), else half of it
    unit = phrase if phrase * per_bar <= 32 else max(1, phrase // 2)
    length, pattern = main_progression(bars, lengths=(unit, unit * 2, max(1, unit // 2)))
    # start the loop on the home chord, the way it's taught (D D A Bm, not Bm D D A)
    home = NOTE_NAMES[tonic] + ("m" if mode == "minor" else "")
    starts = [k for k, bar in enumerate(pattern) if bar and bar[0] == home]
    if starts and starts[0]:
        pattern = pattern[starts[0]:] + pattern[:starts[0]]
    steps = progression_steps(bars, pattern, per_bar)
    right, left = split_hands(placed)
    lh = left_hand_pattern(left, chords, beats, first, per_bar)
    singing = singing_per_bar(vocals_wav, bars)
    phrases: list[dict] = []
    sections = song_map_by_phrases(bars, feats, singing, phrase=phrase, music_wav=music_wav,
                                   phrases_out=phrases, texture=texture_per_bar(placed, len(bars), per_bar))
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
        "phrases": phrases,
        "left_hand": lh,
        "flourishes": flourishes(chords, right, beats, first, per_bar, tonic),
        "practice_progression": [{"chord": chord_label(c), "numeral": roman(c, tonic), "beats": n} for c, n in steps],
        "voicings": voicings([c for c, _ in steps]),
        "bars": [{"bar": b.number, "start": round(b.start, 2),
                  "chords": [[pos, chord_label(c), roman(c, tonic)] for pos, c in b.chords]} for b in bars],
        "timeline": chord_timeline(chords, tonic, notes, bass_wav),
        "beat_times": [round(float(b), 3) for b in beats],
    }


def bass_notes(spans: list[Chord], notes: list | None, bass_wav: Path | None) -> list[dict | None]:
    """The bass note heard under each chord: from the bass track when a bass
    instrument is playing then, otherwise the piano's lowest note (most songs
    Earshot sees have no bass guitar). {"note": "C", "from": "bass"|"piano"}."""
    out: list[dict | None] = [None] * len(spans)
    if bass_wav is not None and Path(bass_wav).exists() and spans:
        from earshot.chords import bass_stem_chroma
        edges = np.array([c.start for c in spans] + [spans[-1].end])
        heard = bass_stem_chroma(Path(bass_wav), edges)   # 0 where the bass is silent
        for i, row in enumerate(heard):
            if row.max() >= 0.5:
                out[i] = {"note": NOTE_NAMES[int(row.argmax())], "from": "bass"}
    for i, c in enumerate(spans):
        if out[i] is not None or not notes:
            continue
        low = [n for n in notes if n.pitch < 60 and n.start < c.end - 0.05 and n.end > c.start + 0.05]
        if low:
            # the lowest note, counting how long it sounds within the chord
            weight: dict[int, float] = {}
            for n in low:
                weight[n.pitch] = weight.get(n.pitch, 0) + min(n.end, c.end) - max(n.start, c.start)
            floor = min(weight)
            pick = min((p for p, w in weight.items() if p <= floor + 4 and w >= 0.3 * max(weight.values())),
                       default=floor)
            out[i] = {"note": NOTE_NAMES[pick % 12], "from": "piano"}
    return out


def chord_timeline(chords: list[Chord], tonic: int, notes: list | None = None,
                   bass_wav: Path | None = None) -> list[dict]:
    """Every chord change in the song, in order, with where the hands go and
    the bass note heard, for the play-along. The fancier right hand moves to
    the nearest shape of each next chord, as in the practice progression."""
    merged: list[Chord] = []
    for c in sorted(chords, key=lambda c: c.start):
        if merged and chord_label(merged[-1]) == chord_label(c) and c.start - merged[-1].end < 0.5:
            merged[-1] = Chord(merged[-1].start, c.end, c.root, c.quality, c.bass)
        else:
            merged.append(Chord(c.start, c.end, c.root, c.quality, c.bass))
    return [{"start": round(c.start, 2), "end": round(c.end, 2), "chord": chord_label(c),
             "numeral": roman(c, tonic), "simple": v["simple"], "fancier": v["fancier"], "bass": b}
            for c, v, b in zip(merged, voicings(merged), bass_notes(merged, notes, bass_wav))]


def _chord_from_simple(name: str) -> Chord:
    minor = name.endswith("m")
    n = name[:-1] if minor else name
    root = (SHARPS.index(n) if n in SHARPS else FLATS.index(n)) if name != "-" else 0
    return Chord(0, 0, root, "m" if minor else "")


# ---------- how the hands play ----------

from earshot.chords import QUALITIES  # noqa: E402

DEGREE = {0: "root", 1: "b2", 2: "2nd", 3: "3rd", 4: "3rd", 5: "4th", 6: "b5",
          7: "5th", 8: "#5", 9: "6th", 10: "7th", 11: "7th"}


def _chord_at(chords: list[Chord], t: float) -> Chord | None:
    for c in chords:
        if c.start <= t + 0.05 < c.end:
            return c
    return None


def left_hand_pattern(left: list, chords: list[Chord], beats: np.ndarray, first: int,
                      per_bar: int) -> dict | None:
    """What the left hand usually does in a bar: the rhythm (which sixteenths
    it plays on) and which chord notes (root, 5th, ...), from the lesson's
    own left-hand notes. Returns the most common shape and how often it's used."""
    by_bar: dict[int, list] = {}
    for p in left:
        by_bar.setdefault(int(p.start // per_bar), []).append(p)
    shapes = Counter()
    examples: dict[tuple, tuple] = {}
    for b, notes in by_bar.items():
        notes.sort(key=lambda p: (p.start, p.pitch))
        onsets = sorted({round((p.start - b * per_bar) * 4) for p in notes})
        if len(onsets) < 2:
            continue
        seq = []
        for p in notes:
            c = _chord_at(chords, beats_to_time(p.start + first, beats))
            if c is not None:
                seq.append((round((p.start - b * per_bar) * 4), DEGREE[(p.pitch - c.root) % 12]))
        # one degree per onset (the lowest note there)
        first_at: dict[int, str] = {}
        for pos, deg in seq:
            first_at.setdefault(pos, deg)
        shape = tuple(first_at.items())
        shapes[shape] += 1
        examples.setdefault(shape, (b + 1, notes))
    if not shapes:
        return None
    shape, count = shapes.most_common(1)[0]
    rhythm = Counter(tuple(pos for pos, _ in s) for s in shapes.elements())
    common_rhythm, rcount = rhythm.most_common(1)[0]
    onsets_per_beat = len(common_rhythm) / per_bar
    style = ("flowing sixteenth-note broken chords" if onsets_per_beat >= 3 else
             "broken chords (arpeggios)" if onsets_per_beat >= 1.5 else
             "a note or chord on each beat" if onsets_per_beat >= 0.9 else "long held notes or chords")
    bar, notes = examples[shape]
    per_bar_onsets = [len({round((p.start - b * per_bar) * 4) for p in ns}) for b, ns in by_bar.items()]
    typical = float(np.median(per_bar_onsets))
    style = ("flowing sixteenth-note broken chords" if typical >= 3 * per_bar else
             "broken chords (arpeggios)" if typical >= 1.5 * per_bar else
             "a note or chord on most beats" if typical >= 0.9 * per_bar else "long held notes or chords")
    degree_use = Counter(d for s_ in shapes.elements() for _, d in s_)
    tot = sum(degree_use.values()) or 1
    return {"style": style, "notes_per_bar_typical": typical,
            "favourite_chord_notes": {d: round(n / tot, 2) for d, n in degree_use.most_common(4)},
            "example": {"bar": bar, "slots_16th": [pos for pos, _ in shape], "degrees": [d for _, d in shape]},
            "how_consistent": round(rcount / max(len(by_bar), 1), 2),
            "slots_16th": [pos for pos, _ in shape], "degrees": [d for _, d in shape]}


def flourishes(chords: list[Chord], right: list, beats: np.ndarray, first: int,
               per_bar: int, tonic: int) -> list[dict]:
    """Recurring touches worth pointing out: suspended chords that resolve,
    quick runs in the right hand, and colour chords (7ths, chords over another
    bass note)."""
    out = []
    bar_of = lambda t: int((_beat_of(t, beats) - first) // per_bar) + 1
    # 1. sus chords resolving to the plain chord on the same root
    sus = Counter(); sus_bar = {}
    for a, b in zip(chords, chords[1:]):
        if a.quality in ("sus2", "sus4") and b.root == a.root and b.quality in ("", "m"):
            k = f"{chord_label(a)} -> {chord_label(b)}"
            sus[k] += 1; sus_bar.setdefault(k, bar_of(a.start))
    if sus:
        out.append({"kind": "suspension", "what": "a suspended chord (sus2/sus4) that settles onto the plain chord",
                    "examples": [{"move": k, "times": n, "first_bar": sus_bar[k]} for k, n in sus.most_common(4)]})
    # 2. right-hand runs: 4+ single notes in a row, close together, stepwise one way
    rh = sorted(right, key=lambda p: (p.start, p.pitch))
    singles = [p for i, p in enumerate(rh) if not any(q is not p and abs(q.start - p.start) < 1e-6 for q in rh[max(i - 4, 0):i + 5])]
    runs, cur = [], [singles[0]] if singles else []
    for p in singles[1:]:
        prev = cur[-1]
        step = p.pitch - prev.pitch
        same_dir = len(cur) < 2 or np.sign(step) == np.sign(cur[-1].pitch - cur[-2].pitch)
        if 0 < p.start - prev.start <= 0.5 and 1 <= abs(step) <= 4 and same_dir:
            cur.append(p)
        else:
            if len(cur) >= 4:
                runs.append(cur)
            cur = [p]
    if len(cur) >= 4:
        runs.append(cur)
    if runs:
        down = sum(r[-1].pitch < r[0].pitch for r in runs)
        ex = max(runs, key=len)
        out.append({"kind": "run", "what": "quick stepwise runs in the right hand",
                    "times": len(runs), "going_down": down, "going_up": len(runs) - down,
                    "example": {"bar": int(ex[0].start // per_bar) + 1,
                                "notes": [NOTE_NAMES[p.pitch % 12] + str(p.pitch // 12 - 1) for p in ex]}})
    # 3. colour chords
    total = sum(c.end - c.start for c in chords) or 1
    colour = Counter()
    for c in chords:
        if c.quality in ("7", "maj7", "m7") or (c.bass is not None and c.bass != c.root):
            colour[chord_label(c)] += c.end - c.start
    if colour:
        out.append({"kind": "colour", "what": "colour chords: 7ths and chords over a different bass note",
                    "share_of_song": round(sum(colour.values()) / total, 2),
                    "most_used": [{"chord": k, "numeral": roman(next(c for c in chords if chord_label(c) == k), tonic),
                                   "seconds": round(v, 1)} for k, v in colour.most_common(5)]})
    return out


def _beat_of(t: float, beats: np.ndarray) -> float:
    i = int(np.clip(np.searchsorted(beats, t) - 1, 0, len(beats) - 2))
    return i + (t - beats[i]) / (beats[i + 1] - beats[i])


# ---------- ways to play each chord ----------

def chord_tones(c: Chord) -> list[int]:
    return [(c.root + i) % 12 for i in QUALITIES[c.quality]]


def voicings(seq: list[Chord]) -> list[dict]:
    """For each chord in order: a simple way (left hand the root, right hand
    the chord in root position around middle C) and a fancier way (left hand
    root and fifth an octave apart-ish, right hand the inversion closest to
    the previous chord, so the hand barely moves, keeping 7ths and sus notes)."""
    out, prev = [], None
    for c in seq:
        root_lh = 36 + (c.root - 36) % 12            # C2..B2
        if root_lh < 40:
            root_lh += 12                             # keep it E2..D#3
        triad = [(c.root + i) for i in QUALITIES[c.quality]][:4]
        base = 60 + (c.root - 60) % 12               # root in C4..B4
        simple_rh = [base + (t - c.root) for t in triad]
        # fancier: every inversion (and octave) of the chord tones, pick the nearest
        tones = chord_tones(c)
        best = None
        for low in range(55, 68):
            shape = []
            p = low
            for _ in tones:
                while (p % 12) not in tones or p in shape:
                    p += 1
                shape.append(p); p += 1
            if not set(x % 12 for x in shape) >= set(tones):
                continue
            ref = prev or simple_rh
            cost = sum(min(abs(x - y) for y in ref) for x in shape) + (0 if prev else abs(np.mean(shape) - 64))
            if best is None or cost < best[0]:
                best = (cost, shape)
        fancy_rh = best[1] if best else simple_rh
        fancy_lh = [root_lh, root_lh + 7] if (root_lh + 7) % 12 in tones or c.quality in ("sus2", "sus4", "") else [root_lh]
        out.append({"chord": chord_label(c), "simple": {"left": [root_lh], "right": simple_rh},
                    "fancier": {"left": fancy_lh, "right": fancy_rh}})
        prev = fancy_rh
    return out


def progression_midi(steps: list[tuple[Chord, float]], voiced: list[dict], level: str, bpm: float,
                     lh: dict | None, out: Path, per_bar: int) -> Path:
    """A practice recording of the main progression: `steps` are (chord, beats).
    Simple: block chords, both hands together. Fancier: the right hand holds
    the smooth voicing while the left hand plays the song's own left-hand
    rhythm (root / 5th / octave)."""
    import pretty_midi

    beat = 60 / bpm
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    t = 0.0
    for (c, n_beats), v in zip(steps, voiced):
        dur = n_beats * beat
        hands = v[level]
        for p in hands["right"]:
            inst.notes.append(pretty_midi.Note(64, p, t, t + dur * 0.98))
        if level == "simple" or not lh:
            for p in hands["left"]:
                inst.notes.append(pretty_midi.Note(70, p, t, t + dur * 0.98))
        else:
            root = hands["left"][0]
            offset = {"root": 0, "5th": 7, "3rd": 4 if c.quality not in MINORISH else 3, "7th": 10,
                      "2nd": 2, "4th": 5, "6th": 9}
            slots, degs = lh["slots_16th"], lh["degrees"]
            bar_beats = per_bar
            for rep in range(int(np.ceil(n_beats / bar_beats))):
                for i, (s, d) in enumerate(zip(slots, degs)):
                    st = t + (rep * bar_beats + s / 4) * beat
                    nxt = slots[i + 1] / 4 if i + 1 < len(slots) else bar_beats
                    en = min(t + (rep * bar_beats + nxt) * beat, t + dur)
                    if st >= t + dur - 1e-6:
                        break
                    pitch = root + offset.get(d, 0) + (12 if i and d == "root" else 0)
                    inst.notes.append(pretty_midi.Note(66, pitch, st, max(en, st + 0.05)))
        t += dur
    pm.instruments.append(inst)
    pm.write(str(out))
    return out


# ---------- the written explanation ----------

GUIDE_PROMPT = """You are writing a piano tutorial for one song, like a friendly YouTube piano teacher
talking a student through it. Use ONLY the analysis below (from an automatic transcription of
the recording); never invent chords, sections or facts that aren't in it. If something in the
analysis looks uncertain (e.g. a left-hand pattern that only covers a small share of bars),
say so gently ("roughly", "often") rather than overstating it.

Write for two levels: "simple" (beginner: block chords, the basic shape) and "fancier" (a step up:
smoother voicings, the song's own left-hand feel, the colour chords). Use plain English, short
sentences, chord names with flats/sharps as given, and Roman numerals only as a helpful aside.

The song is cut into "phrases" (equal chunks of bars, numbered from 0). For each you get when it
starts, how much of it is sung (0-1), how loud the backing is (dB), its chords, how the piano is
played ("playing": note starts per beat, and notes per start: about 1 = single notes / a rolling
pattern, 3 or more = block chords; a clear change in this is a new part), and which earlier
phrases it is most like (similarity 1.0 = the same music; above about 0.95 is a repeat, below about
0.85 is clearly different). Group the phrases into song parts like a musician would: repeats of the
same music are the same part. Many songs (especially folk, indie and singer-songwriter songs) have
NO chorus: don't invent one. Only call a part "Chorus" if it's a sung part that returns and is
clearly the song's high point; otherwise use neutral names: "A section", "B section", "C section"
(in order of first appearance), with "Intro"/"Outro" for unsung phrases at the start/end. If the
intro or ending plays the same music as a sung section, say so in its description. Put every phrase in exactly one
group (a group can list phrases from different places in the song, e.g. every chorus).

Return ONLY a JSON object, no other text, with exactly these keys:
{{
 "overview": "2-4 sentences: key and mode, tempo and feel, what the song is built from",
 "progression": "2-4 sentences about the main progression: what it is, why it works, how it feels",
 "song_map": [{{"name": "Intro, A section, B section, C section, Verse, Chorus, Bridge, Instrumental or Outro", "phrases": [phrase numbers]}}, ...],
 "sections": {{"<each name used in song_map>": "1-2 sentences on what happens there and how it differs", ...}},
 "left_hand": {{"simple": "1-2 sentences", "fancier": "1-3 sentences"}},
 "flourishes": ["one sentence per flourish worth practising, most important first (max 4)"],
 "practice": {{"simple": ["3-5 short steps"], "fancier": ["3-5 short steps"]}}
}}

Song: {title}
Analysis (JSON):
{analysis}
"""


def _claude_exe() -> str | None:
    import shutil

    found = shutil.which("claude") or shutil.which("claude.exe")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "claude.exe"
    return str(local) if local.exists() else None


def write_explanation(analysis: dict, title: str, timeout: int = 300) -> dict | None:
    """Ask Claude (the Claude Code command line on this PC, signed in to the
    user's account; no API key) to write the tutorial text. None if it isn't
    available or the answer isn't usable; the page then uses plain text."""
    import json
    import re
    import subprocess

    exe = _claude_exe()
    if not exe:
        print("Claude Code not found; the guide uses plain text")
        return None
    brief = {k: analysis[k] for k in ("key", "beats_per_bar", "tempo_bpm", "main_progression",
                                      "chords_used", "left_hand", "flourishes", "practice_progression")}
    brief["chords_used"] = brief["chords_used"][:12]
    brief["phrases"] = [{k: v for k, v in p.items() if k != "end"} for p in analysis.get("phrases", [])]
    prompt = GUIDE_PROMPT.format(title=title, analysis=json.dumps(brief))
    try:
        run = subprocess.run([exe, "-p", "--output-format", "text"], input=prompt, capture_output=True,
                             text=True, encoding="utf-8", timeout=timeout,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        text = run.stdout.strip()
        m = re.search(r"\{.*\}", text, re.S)
        data = json.loads(m.group(0)) if m else None
        if not isinstance(data, dict) or "overview" not in data:
            raise ValueError("unexpected answer")
        print("Claude wrote the guide's explanation")
        return data
    except Exception as e:
        print(f"Claude couldn't write the explanation ({e}); the guide uses plain text")
        return None


def plain_explanation(a: dict) -> dict:
    """Fallback text made straight from the analysis."""
    key = f"{a['key']['tonic']} {a['key']['mode']}"
    prog = " - ".join(s["chord"] for s in a["practice_progression"]) or "the chords below"
    lh = a.get("left_hand") or {}
    return {
        "overview": f"This song is in {key}, at about {a['tempo_bpm']} beats per minute in {a['beats_per_bar']}/4.",
        "progression": f"The progression it keeps coming back to is {prog}.",
        "sections": {},
        "left_hand": {"simple": "Play the root of each chord with your left hand, held for the whole chord.",
                      "fancier": f"The left hand mostly plays {lh.get('style', 'the chord roots')}, favouring the "
                                 f"{', '.join(list(lh.get('favourite_chord_notes', {}))[:2]) or 'root'} of each chord."},
        "flourishes": [f["what"].capitalize() + "." for f in a.get("flourishes", [])],
        "practice": {"simple": ["Learn each chord shape on its own.", "Play the progression slowly with block chords.",
                                "Play along with the song."],
                     "fancier": ["Use the smoother voicings so your right hand barely moves.",
                                 "Add the left-hand pattern.", "Add the flourishes once the rest is steady."]},
    }


# ---------- the page ----------

def build_guide(analysis: dict, out_dir: Path, title: str, song_audio: str,
                explanation: dict | None = None, sheet: dict | None = None) -> Path:
    """Write guide.html plus its practice recordings (guide_simple.mp3 and
    guide_fancier.mp3) into out_dir. `song_audio` is the file name of the full
    song next to it (for jumping to a section). `sheet` is the original sheet
    music from earshot.source_sheet.original_sheet; its pages go inside the
    page itself, so the guide stays one file that works offline."""
    from earshot.audio import midi_to_wav_array, to_mp3

    a = analysis
    steps = [(_chord_from_label(s["chord"]), s["beats"]) for s in a["practice_progression"]]
    if steps:
        bpm = a["tempo_bpm"] * 0.85      # a bit slower, for practice
        for level in ("simple", "fancier"):
            mid = progression_midi(steps * 2, a["voicings"] * 2, level, bpm, a.get("left_hand"),
                                   out_dir / f"guide_{level}.mid", a["beats_per_bar"])
            to_mp3(midi_to_wav_array(mid), out_dir / f"guide_{level}.mp3")
    text = explanation or plain_explanation(a)
    named = sections_from_names(a.get("phrases", []), text.get("song_map") or []) if explanation else None
    if named:
        a = dict(a, sections=named)
    data = {"title": title, "analysis": a, "text": text, "song": song_audio}
    if sheet and sheet.get("pages"):
        from earshot.source_sheet import data_uris
        data["sheet"] = {"from": sheet["from"], "link": sheet["link"], "pages": data_uris(out_dir, sheet)}
    return write_guide_page(data, out_dir)


def write_guide_page(data: dict, out_dir: Path) -> Path:
    """guide.html from its data (also used to refresh a published guide's page
    without remaking the lesson: see tools/add_sheet.py)."""
    import html as html_lib
    import json

    title = data["title"]
    page = GUIDE_PAGE.replace("__TITLE__", html_lib.escape(title)).replace(
        "__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    out = out_dir / "guide.html"
    out.write_text(page, encoding="utf-8")
    return out


def _chord_from_label(label: str) -> Chord:
    """Back from a display name ("Bb/D", "Ebmaj7") to a Chord."""
    name, _, bass = label.partition("/")
    root_name = name[:2] if len(name) > 1 and name[1] in "b#" else name[:1]
    quality = name[len(root_name):]
    pc = lambda n: SHARPS.index(n) if n in SHARPS else FLATS.index(n)
    return Chord(0, 0, pc(root_name), quality, pc(bass) if bass else None)


GUIDE_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ - song guide</title>
<style>
  :root { --bg: #f6f6f7; --card: #fff; --text: #18181b; --muted: #5b5b66; --line: #e4e4e7;
          --rh: #f97316; --lh: #2563eb; --accent: #0f172a; }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body { margin: 0; background: var(--bg); color: var(--text); font: 16px/1.55 system-ui, -apple-system, sans-serif; }
  main { max-width: 760px; margin: 0 auto; padding: 20px 16px 140px; }
  h1 { font-size: 26px; margin: 4px 0 8px; line-height: 1.2; }
  h2 { font-size: 19px; margin: 0 0 8px; }
  .chips { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
  .chip { background: var(--card); border: 1px solid var(--line); border-radius: 999px; padding: 3px 12px; font-size: 14px; }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 16px; margin: 0 0 14px; }
  .muted { color: var(--muted); font-size: 14px; }
  a.chip { color: inherit; text-decoration: none; }
  .sheet img { display: block; width: 100%; height: auto; margin-top: 10px; background: #fff;
               border: 1px solid var(--line); border-radius: 8px; }
  .level { position: sticky; top: 0; z-index: 5; display: flex; gap: 6px; padding: 8px 0; background: var(--bg); }
  .level button { flex: 1; font: inherit; padding: 8px; border-radius: 10px; border: 1px solid var(--line);
                  background: var(--card); cursor: pointer; }
  .level button[aria-pressed=true] { background: var(--accent); color: #fff; border-color: var(--accent); }
  .prog { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 10px; margin: 10px 0; }
  .ch { border: 1px solid var(--line); border-radius: 12px; padding: 10px; text-align: center; }
  .ch b { font-size: 20px; display: block; }
  .ch svg { width: 100%; height: auto; margin-top: 6px; }
  .legend { font-size: 13px; color: var(--muted); }
  .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin: 0 4px 0 10px; vertical-align: -1px; }
  audio { width: 100%; margin-top: 8px; }
  .map { display: flex; height: 44px; border-radius: 10px; overflow: hidden; margin: 10px 0 6px; cursor: pointer; }
  .map div { display: flex; align-items: center; justify-content: center; font-size: 11px; color: #fff;
             overflow: hidden; white-space: nowrap; border-right: 1px solid rgba(255,255,255,.6); }
  .sec { display: grid; grid-template-columns: 12px 1fr; gap: 10px; padding: 10px 0; border-top: 1px solid var(--line); cursor: pointer; }
  .sec:hover { background: #fafafa; }
  .sec .dot { width: 12px; height: 12px; border-radius: 3px; margin-top: 6px; }
  .times { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }
  .t { font: inherit; font-size: 13px; border: 1px solid var(--line); background: var(--card); border-radius: 999px; padding: 2px 10px; cursor: pointer; }
  .sec .bars { font-family: ui-monospace, Consolas, monospace; font-size: 13px; color: var(--muted); }
  ol, ul { margin: 6px 0 0; padding-left: 22px; }
  li { margin: 4px 0; }
  .allch { display: flex; gap: 6px; flex-wrap: wrap; }
  .allch span { border: 1px solid var(--line); border-radius: 8px; padding: 2px 8px; font-size: 14px; }
  .allch small { color: var(--muted); }
  #player { position: fixed; left: 0; right: 0; bottom: 0; background: var(--card); border-top: 1px solid var(--line);
            padding: 8px 16px; box-shadow: 0 -2px 8px rgba(0,0,0,.06); }
  #player .row { max-width: 760px; margin: 0 auto; }
  #now { font-size: 13px; color: var(--muted); }
  /* play-along */
  #playCard.full { position: fixed; inset: 0; z-index: 20; margin: 0; border-radius: 0; overflow: auto;
                   display: flex; flex-direction: column; justify-content: center; padding: 16px max(16px, 4vw); }
  .pa-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .pa-top h2 { margin: 0; }
  .btn { font: inherit; font-size: 14px; padding: 6px 12px; border-radius: 10px; border: 1px solid var(--line);
         background: var(--card); color: var(--text); cursor: pointer; }
  .btn[aria-pressed=true], .btn.go { background: var(--accent); color: #fff; border-color: var(--accent); }
  .pa-now { display: flex; align-items: baseline; gap: 12px; margin: 10px 0 4px; min-height: 58px; }
  .pa-name { font-size: 48px; font-weight: 700; line-height: 1.1; }
  .pa-bass { font-size: 15px; color: var(--lh); font-weight: 600; }
  .pa-bassrow { position: absolute; bottom: 0; height: 16px; font-size: 11px; color: var(--lh); padding-left: 6px;
                white-space: nowrap; overflow: hidden; }
  .pa-sec { margin-left: auto; font-size: 14px; color: #fff; border-radius: 999px; padding: 2px 10px; }
  #paKeys svg { width: 100%; height: auto; max-height: 34vh; display: block; }
  .pa-next { display: flex; align-items: baseline; gap: 8px; margin-top: 10px; }
  .pa-next b { font-size: 22px; }
  .pa-bar { height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; margin-top: 6px; }
  .pa-bar i { display: block; height: 100%; width: 0; background: var(--rh); }
  .pa-strip { position: relative; height: 76px; overflow: hidden; margin: 14px 0 10px; border-radius: 10px;
              background: #f4f4f5; cursor: pointer; touch-action: pan-y; }
  #paTrack { position: absolute; top: 0; bottom: 0; left: 0; will-change: transform; }
  .pa-chord { position: absolute; top: 22px; bottom: 18px; border-left: 2px solid #fff; background: #e4e4e7;
              font-size: 15px; font-weight: 600; padding: 6px 6px; overflow: hidden; white-space: nowrap; }
  .pa-chord.on { background: var(--rh); color: #fff; }
  .pa-label { position: absolute; top: 2px; font-size: 11px; font-weight: 600; white-space: nowrap; padding-left: 4px;
              border-left: 2px solid; }
  .pa-line { position: absolute; top: 0; bottom: 0; left: 25%; width: 2px; background: var(--accent); }
  .pa-ctrl { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
  .pa-ctrl select { font: inherit; font-size: 14px; padding: 6px 8px; border-radius: 10px; border: 1px solid var(--line);
                    background: var(--card); color: var(--text); max-width: 100%; }
  .pa-speed { display: flex; gap: 4px; }
  #paTime { font-variant-numeric: tabular-nums; }
</style></head>
<body>
<main>
  <h1 id="title"></h1>
  <div class="chips" id="facts"></div>
  <div class="level" role="group" aria-label="Level">
    <button data-level="simple" aria-pressed="true">Simple</button>
    <button data-level="fancier" aria-pressed="false">Fancier</button>
  </div>

  <section class="card" id="playCard">
    <div class="pa-top"><h2>Play along</h2><button class="btn" id="paFull" type="button">Full screen</button></div>
    <div class="pa-now"><span class="pa-name" id="paName">–</span><span class="muted" id="paNum"></span>
      <span class="pa-bass" id="paBass"></span>
      <span class="pa-sec" id="paSec" hidden></span></div>
    <div id="paKeys"></div>
    <div class="legend"><i style="background:var(--lh)"></i>left hand<i style="background:var(--rh)"></i>right hand</div>
    <div class="pa-next"><span class="muted">Next</span> <b id="paNext"></b> <span class="muted" id="paIn"></span></div>
    <div class="pa-bar"><i id="paFill"></i></div>
    <div class="pa-strip" id="paStrip" title="Tap a chord to jump there"><div id="paTrack"></div><div class="pa-line"></div></div>
    <div class="pa-ctrl">
      <button class="btn go" id="paPlay" type="button">▶ Play</button>
      <span class="muted" id="paTime">0:00</span>
      <span class="pa-speed" role="group" aria-label="Speed">
        <button class="btn" type="button" data-speed="0.5">50%</button>
        <button class="btn" type="button" data-speed="0.75">75%</button>
        <button class="btn" type="button" data-speed="1" aria-pressed="true">100%</button>
      </span>
      <select id="paLoop" aria-label="Repeat a part"><option value="">Repeat a part…</option></select>
    </div>
  </section>

  <section class="card"><h2>The big picture</h2><p id="overview"></p></section>

  <section class="card">
    <h2>The main progression</h2>
    <p id="progression"></p>
    <div class="legend">Left hand<i style="background:var(--lh)"></i> Right hand<i style="background:var(--rh)"></i></div>
    <div class="prog" id="prog"></div>
    <div class="muted" id="progHint"></div>
    <audio id="progAudio" controls preload="none"></audio>
  </section>

  <section class="card">
    <h2>Song map</h2>
    <p class="muted">Tap a section to hear it in the song.</p>
    <div class="map" id="map"></div>
    <div id="sections"></div>
  </section>

  <section class="card"><h2>Left hand</h2><p id="lh"></p></section>
  <section class="card" id="flourishCard"><h2>Flourishes</h2><ul id="flourishes"></ul></section>
  <section class="card"><h2>How to practise</h2><ol id="practice"></ol></section>
  <section class="card sheet" id="sheetCard" hidden>
    <h2>The original sheet music</h2>
    <p class="muted" id="sheetFrom"></p>
    <div id="sheetPages"></div>
  </section>
  <section class="card"><h2>Every chord in the song</h2><p class="muted">Most-used first.</p><div class="allch" id="allch"></div></section>
  <p class="muted">Made automatically from the recording, so treat it as a starting point: trust your ears where they disagree.</p>
</main>
<div id="player"><div class="row"><div id="now">The song</div><audio id="song" controls preload="none"></audio></div></div>
<script>
const D = __DATA__;
const A = D.analysis, T = D.text;
const $ = id => document.getElementById(id);
const COLORS = ["#2563eb", "#f97316", "#16a34a", "#9333ea", "#dc2626", "#0891b2", "#ca8a04", "#db2777", "#4b5563"];
const colorOf = p => COLORS[(p.charCodeAt(0) - 65) % COLORS.length];
const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
let level = "simple";
try { level = localStorage.getItem("earshot-guide-level") || "simple"; } catch (e) {}

$("title").textContent = D.title;
for (const f of [`Key: ${A.key.tonic} ${A.key.mode}`, `${A.beats_per_bar}/4`, `About ${A.tempo_bpm} BPM`]) {
  const s = document.createElement("span"); s.className = "chip"; s.textContent = f; $("facts").append(s);
}
$("overview").textContent = T.overview || "";
if (D.sheet && D.sheet.pages && D.sheet.pages.length) {
  $("sheetCard").hidden = false;
  const src = document.createElement("a");
  src.href = D.sheet.link; src.target = "_blank"; src.rel = "noopener";
  src.textContent = { pdf: "a PDF", video: "a tutorial video", "song video": "this song's video" }[D.sheet.from] || "its source";
  $("sheetFrom").append("Written out by an arranger, from ", src,
    ". It's their arrangement, so it can differ from the recording and from Earshot's piano lesson.");
  D.sheet.pages.forEach((page, i) => {
    const img = document.createElement("img");
    img.src = page; img.alt = `Sheet music, page ${i + 1}`; img.loading = "lazy";
    $("sheetPages").append(img);
  });
  const jump = document.createElement("a");
  jump.className = "chip"; jump.href = "#sheetCard"; jump.textContent = "Original sheet music ↓";
  $("facts").append(jump);
}
$("progression").textContent = T.progression || "";

const ALL = A.voicings.flatMap(v => [...v.simple.left, ...v.simple.right, ...v.fancier.left, ...v.fancier.right]);
const LO = Math.floor(Math.min(...ALL, 48) / 12) * 12, HI = Math.ceil((Math.max(...ALL, 72) + 1) / 12) * 12 - 1;
function keyboard(left, right, lo = LO, hi = HI) {
  const BLACK = new Set([1, 3, 6, 8, 10]);
  const whites = []; for (let p = lo; p <= hi; p++) if (!BLACK.has(p % 12)) whites.push(p);
  const W = 7, H = 40, w = whites.length * W;
  let s = `<svg viewBox="0 0 ${w} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  const mark = p => left.includes(p) ? "var(--lh)" : right.includes(p) ? "var(--rh)" : null;
  whites.forEach((p, i) => s += `<rect x="${i * W}" y="0" width="${W}" height="${H}" fill="${mark(p) || "#fff"}" stroke="#a1a1aa" stroke-width=".5"/>`);
  for (let p = lo; p <= hi; p++) if (BLACK.has(p % 12)) {
    const i = whites.indexOf(p - 1);
    s += `<rect x="${(i + 1) * W - 2.2}" y="0" width="4.4" height="${H * .6}" fill="${mark(p) || "#27272a"}" stroke="#18181b" stroke-width=".4"/>`;
  }
  return s + "</svg>";
}

function render() {
  document.querySelectorAll(".level button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.level === level)));
  $("prog").innerHTML = "";
  A.practice_progression.forEach((st, i) => {
    const v = A.voicings[i][level];
    const d = document.createElement("div"); d.className = "ch";
    d.innerHTML = `<b></b><span class="muted"></span>${keyboard(v.left, v.right)}`;
    d.querySelector("b").textContent = st.chord;
    d.querySelector("span").textContent = `${st.numeral} · ${st.beats} beats`;
    $("prog").append(d);
  });
  $("progHint").textContent = level === "simple"
    ? "Simple: left hand plays the root, right hand the plain chord. Practice recording below (a little slower than the song)."
    : "Fancier: the right hand moves to the closest shape of each chord so it barely moves; the left hand plays the song's own pattern.";
  // file names written out in full: the website swaps each quoted name for its cloud link
  const src = { simple: "guide_simple.mp3", fancier: "guide_fancier.mp3" }[level];
  if ($("progAudio").dataset.level !== level) { $("progAudio").src = src; $("progAudio").dataset.level = level; }
  const lh = T.left_hand || {};
  $("lh").textContent = lh[level] || "";
  $("practice").innerHTML = "";
  for (const step of (T.practice || {})[level] || []) { const li = document.createElement("li"); li.textContent = step; $("practice").append(li); }
}

// song map
const song = $("song"); song.src = D.song;
const total = A.sections.length ? A.sections[A.sections.length - 1].end - A.sections[0].start : 1;
function playFrom(sec) { song.currentTime = sec.start; song.play(); $("now").textContent = `Playing: ${sec.name} (bars ${sec.bars[0]}–${sec.bars[1]})`; }
for (const sec of A.sections) {
  const b = document.createElement("div");
  b.style.flex = String(sec.end - sec.start); b.style.background = colorOf(sec.pattern);
  b.textContent = sec.name; b.title = `${sec.name} · ${fmt(sec.start)}`;
  b.onclick = () => playFrom(sec); $("map").append(b);
}
// one row per name (a part can come back many times): its chords, the explanation, and every place it's heard
const byName = new Map();
for (const sec of A.sections) { if (!byName.has(sec.name)) byName.set(sec.name, []); byName.get(sec.name).push(sec); }
for (const [name, secs] of byName) {
  const row = document.createElement("div"); row.className = "sec";
  row.innerHTML = `<span class="dot"></span><div><b></b> <span class="muted"></span><div class="bars"></div><div class="txt"></div><div class="times"></div></div>`;
  row.querySelector(".dot").style.background = colorOf(secs[0].pattern);
  row.querySelector("b").textContent = name;
  row.querySelector(".muted").textContent = secs.length > 1 ? `heard ${secs.length} times` : `bars ${secs[0].bars[0]}–${secs[0].bars[1]}`;
  row.querySelector(".bars").textContent = secs[0].progression.map(b => b.join(" ")).join("  |  ");
  row.querySelector(".txt").textContent = (T.sections || {})[name] || "";
  for (const sec of secs) {
    const t = document.createElement("button"); t.className = "t"; t.textContent = `▶ ${fmt(sec.start)}`;
    t.onclick = e => { e.stopPropagation(); playFrom(sec); }; row.querySelector(".times").append(t);
  }
  row.onclick = () => playFrom(secs[0]); $("sections").append(row);
}

// ---------- play-along ----------
const TL = A.timeline || [], BT = A.beat_times || [];
const PX = 70;                      // strip pixels per second of the song
const PA_NOTES = TL.flatMap(c => [...c.simple.left, ...c.simple.right, ...c.fancier.left, ...c.fancier.right]);
const PA_LO = Math.floor(Math.min(...PA_NOTES, 48) / 12) * 12, PA_HI = Math.ceil((Math.max(...PA_NOTES, 72) + 1) / 12) * 12 - 1;
const secAt = t => A.sections.find(s => t >= s.start && t < s.end);
function chordAt(t) {               // index of the chord sounding at t (-1 before the first)
  let lo = 0, hi = TL.length - 1, at = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (TL[m].start <= t) { at = m; lo = m + 1; } else hi = m - 1; }
  return at;
}
const beatsBetween = (a, b) => BT.filter(x => x > a + 0.05 && x <= b + 0.05).length;
if (!TL.length) $("playCard").hidden = true;
for (const sec of A.sections) {
  const l = document.createElement("div"); l.className = "pa-label";
  l.style.left = `${sec.start * PX}px`; l.style.borderColor = l.style.color = colorOf(sec.pattern);
  l.textContent = sec.name; $("paTrack").append(l);
}
const blocks = TL.map(c => {
  const b = document.createElement("div"); b.className = "pa-chord";
  b.style.left = `${c.start * PX}px`; b.style.width = `${Math.max(c.end - c.start, 0.1) * PX}px`;
  b.textContent = c.chord; $("paTrack").append(b);
  if (c.bass) {                     // the bass note heard under it
    const r = document.createElement("div"); r.className = "pa-bassrow";
    r.style.left = b.style.left; r.style.width = b.style.width; r.textContent = c.bass.note;
    r.title = c.bass.from === "bass" ? "bass guitar" : "lowest piano note"; $("paTrack").append(r);
  }
  return b;
});
$("paStrip").onclick = e => {       // tap the strip: jump to that moment
  const r = $("paStrip").getBoundingClientRect();
  song.currentTime = Math.max(0, song.currentTime + (e.clientX - r.left - r.width * 0.25) / PX);
};
$("paPlay").onclick = () => song.paused ? song.play() : song.pause();
song.addEventListener("play", () => $("paPlay").textContent = "❚❚ Pause");
song.addEventListener("pause", () => $("paPlay").textContent = "▶ Play");
document.querySelectorAll("[data-speed]").forEach(b => b.onclick = () => {
  song.playbackRate = +b.dataset.speed;
  if ("preservesPitch" in song) song.preservesPitch = true;
  document.querySelectorAll("[data-speed]").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
});
A.sections.forEach((sec, i) => {
  const o = document.createElement("option"); o.value = i; o.textContent = `Repeat ${sec.name} (${fmt(sec.start)})`;
  $("paLoop").append(o);
});
let loop = null;
$("paLoop").onchange = () => {
  loop = $("paLoop").value === "" ? null : A.sections[+$("paLoop").value];
  if (loop) { song.currentTime = loop.start; song.play(); }
};
$("paFull").onclick = () => {
  const full = $("playCard").classList.toggle("full");
  $("paFull").textContent = full ? "Close" : "Full screen";
  document.body.style.overflow = full ? "hidden" : "";
};
let shown = null;
function tick() {
  const t = song.currentTime || 0;
  if (loop && t >= loop.end - 0.05) song.currentTime = loop.start;
  const i = chordAt(t), cur = TL[i], nxt = TL[i + 1];
  const key = `${i}|${level}`;
  if (key !== shown) {              // redraw only when the chord (or level) changes
    shown = key;
    blocks.forEach((b, k) => b.classList.toggle("on", k === i));
    $("paName").textContent = cur ? cur.chord : "–";
    $("paNum").textContent = cur ? cur.numeral : "";
    $("paBass").textContent = cur && cur.bass
      ? `bass ${cur.bass.note}${cur.bass.from === "piano" ? " (piano)" : ""}` : "";
    const v = cur ? cur[level] : { left: [], right: [] };
    $("paKeys").innerHTML = keyboard(v.left, v.right, PA_LO, PA_HI);
    $("paNext").textContent = nxt ? nxt.chord : "end";
  }
  const sec = secAt(t);
  $("paSec").hidden = !sec;
  if (sec) { $("paSec").textContent = sec.name; $("paSec").style.background = colorOf(sec.pattern); }
  if (nxt) {
    const n = beatsBetween(t, nxt.start);
    $("paIn").textContent = n <= 0 ? "now" : `in ${n} beat${n > 1 ? "s" : ""}`;
    const from = cur ? cur.start : 0;
    $("paFill").style.width = `${Math.min(100, 100 * (t - from) / Math.max(nxt.start - from, 0.01))}%`;
  } else { $("paIn").textContent = ""; $("paFill").style.width = "0"; }
  $("paTrack").style.transform = `translateX(${$("paStrip").clientWidth * 0.25 - t * PX}px)`;
  $("paTime").textContent = `${fmt(t)} / ${fmt(song.duration || 0)}`;
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

// flourishes and the chord list
const fl = T.flourishes || [];
if (!fl.length) $("flourishCard").hidden = true;
for (const f of fl) { const li = document.createElement("li"); li.textContent = f; $("flourishes").append(li); }
for (const c of A.chords_used.slice(0, 16)) {
  const s = document.createElement("span"); s.innerHTML = "<b></b> <small></small>";
  s.querySelector("b").textContent = c.name; s.querySelector("small").textContent = c.numeral; $("allch").append(s);
}

document.querySelectorAll(".level button").forEach(b => b.onclick = () => {
  level = b.dataset.level; try { localStorage.setItem("earshot-guide-level", level); } catch (e) {} render();
});
render();
</script>
</body></html>
"""
