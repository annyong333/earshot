"""Fix a common transcription mistake: one long ringing note heard as many taps.

Under the sustain pedal, the piano model often chops a single held note into a
string of quick re-strikes of the same key. A real re-strike makes the sound at
that pitch jump up suddenly; a ringing note just decays. So for each suspected
repeat we measure the jump in loudness at the note's pitch (from a constant-Q
spectrogram, i.e. one bin per third of a semitone) and merge the repeat into the
previous note when there is no real jump.
"""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from earshot.piano import Note

HOP = 256
BINS_PER_SEMITONE = 3
LOWEST = 21  # A0


@lru_cache(maxsize=1)   # both cleanup steps below read the same spectrogram
def _pitch_db(wav_path: Path) -> tuple[np.ndarray, float]:
    import librosa

    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    cqt = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=librosa.midi_to_hz(LOWEST),
                             n_bins=88 * BINS_PER_SEMITONE,
                             bins_per_octave=12 * BINS_PER_SEMITONE))
    return librosa.amplitude_to_db(cqt, ref=np.max), sr / HOP


def _rise(db: np.ndarray, fps: float, pitch: int, t: float) -> float:
    """Loudness jump (dB) at `pitch` around time `t`: fundamental + 2nd harmonic."""
    base = BINS_PER_SEMITONE * (pitch - LOWEST)
    rows = [base, base + 1, base + 2]
    harmonic = BINS_PER_SEMITONE * (pitch + 12 - LOWEST) + 1
    if harmonic < db.shape[0]:
        rows.append(harmonic)
    f = int(t * fps)
    before = db[rows, max(f - int(0.10 * fps), 0):max(f - int(0.02 * fps), 1)].mean()
    after = db[rows, f:f + int(0.08 * fps)].max(axis=1).mean()
    return float(after - before)


def _level_below_loudest(db: np.ndarray, fps: float, pitch: int, t: float,
                         window: float = 0.15) -> float:
    """How many dB quieter `pitch` is than the loudest pitch, just after `t`,
    in the recording itself (each semitone's peak over `window` seconds)."""
    f = int(t * fps)
    seg = db[:, f:f + max(int(window * fps), 1)]
    if seg.shape[1] == 0:
        return -99.0
    by_semitone = seg.max(axis=1).reshape(88, BINS_PER_SEMITONE).max(axis=1)
    return float(by_semitone[pitch - LOWEST] - by_semitone.max())


LOW_PITCH = 48   # below C3 a piano note's fundamental is weak: it reads quiet even when played clearly


def drop_faint_notes(notes: list[Note], wav_path: Path, faint: float = 20.0) -> list[Note]:
    """Drop notes that are barely there in the recording.

    The piano model's own loudness estimate squeezes everything into a narrow
    range, so leftovers in the separated track (echoes of earlier notes, a
    little of the singer's voice) came through at nearly normal loudness and
    stood out as notes that don't fit (Passenger Seat 1:16-1:18: repeated E5s
    25 dB below what was actually playing). A note more than `faint` dB below
    the loudest pitch sounding then, measured in the recording, is dropped;
    notes below C3 are kept (see LOW_PITCH)."""
    db, fps = _pitch_db(wav_path)
    out = [n for n in notes
           if n.pitch < LOW_PITCH or -_level_below_loudest(db, fps, n.pitch, n.start) <= faint]
    print(f"Dropped {len(notes) - len(out)} notes too faint in the recording; {len(out)} remain")
    return out


def playback_velocity(velocity: int, pitch: int, t: float, wav_path: Path,
                      soften_from: float = 6.0, most: float = 14.0) -> int:
    """How hard to play a note in Earshot's audio so soft notes stay soft.

    A note more than `soften_from` dB below the loudest pitch sounding then in
    the recording is played softer by about the same amount (up to `most` dB;
    a synth's loudness goes roughly as 40 log10 velocity). Only the audio
    uses this: the score's own clean-up (which drops soft, short notes) keeps
    the model's loudness. `t` may be a little off (snapped to the beat), so
    the look starts slightly before it."""
    if pitch < LOW_PITCH:
        return velocity
    db, fps = _pitch_db(wav_path)
    below = -_level_below_loudest(db, fps, pitch, max(t - 0.05, 0), window=0.2)
    if below <= soften_from:
        return velocity
    return max(1, int(round(velocity * 10 ** (-(min(below, soften_from + most) - soften_from) / 40))))


def _onset_level(db: np.ndarray, fps: float, pitch: int, t: float) -> float:
    """Loudest level (dB) at `pitch` in the 0.1 s after `t`."""
    f = int(t * fps)
    rows = [BINS_PER_SEMITONE * (pitch - LOWEST) + k for k in range(BINS_PER_SEMITONE)]
    seg = db[rows, f:f + max(int(0.1 * fps), 1)]
    return float(seg.max()) if seg.size else -99.0


def drop_overtones(notes: list[Note], wav_path: Path, together: float = 0.06,
                   lowest: int = 72, weaker: float = 4.0) -> list[Note]:
    """Drop notes that are another note's overtones, not keys pressed.

    A piano string also sounds at 2, 3 and 4 times its pitch (an octave, an
    octave and a fifth, two octaves up), and the note detector sometimes
    reports those as notes, far too high (Grapefruit Moon bar 21: B4 with B5
    and F#6 on top). A note from C5 up (`lowest`) that starts with a lower note
    (within `together` s) sitting 12, 19 or 24 semitones below it is dropped
    when, in the recording, it is at least `weaker` dB weaker than that note.
    A real octave played on top sounds about as strong as the note below
    (Grapefruit Moon's octaves: -1 dB); an overtone doesn't (-6 to -12 dB)."""
    db, fps = _pitch_db(wav_path)
    out = []
    for n in notes:
        if n.pitch >= lowest:
            under = [m for m in notes if m is not n and abs(m.start - n.start) <= together
                     and n.pitch - m.pitch in (12, 19, 24)]
            mine = _onset_level(db, fps, n.pitch, n.start)
            if any(mine <= _onset_level(db, fps, m.pitch, m.start) - weaker for m in under):
                continue
        out.append(n)
    print(f"Dropped {len(notes) - len(out)} overtones heard as notes; {len(out)} remain")
    return out


def merge_false_repeats(notes: list[Note], wav_path: Path, small_rise: float = 3.0,
                        quick_rise: float = 6.0, quick_gap: float = 0.2) -> list[Note]:
    """Merge re-strikes that show no real jump in loudness into the previous note."""
    db, fps = _pitch_db(wav_path)
    out: list[Note] = []
    sounding: dict[int, Note] = {}  # pitch -> the note we're keeping
    for n in sorted(notes, key=lambda n: n.start):
        prev = sounding.get(n.pitch)
        if prev is not None and n.start - prev.end < 0.05:
            rise = _rise(db, fps, n.pitch, n.start)
            gap = n.start - prev.start
            if rise < small_rise or (rise < quick_rise and gap < quick_gap):
                prev.end = max(prev.end, n.end)  # keep ringing instead of re-striking
                continue
        kept = replace(n)
        out.append(kept)
        sounding[n.pitch] = kept
    print(f"Merged {len(notes) - len(out)} false re-strikes; {len(out)} notes remain")
    return out


def keep_real_attacks(notes: list[Note], wav_path: Path, max_offset: float = 0.06,
                      sensitivity: float = 0.1, relative_loudness: float = 0.6,
                      neighbourhood: float = 0.75, own_rise: float = 6.0,
                      typical_share: float = 0.9, clearly_heard: float = 12.0) -> list[Note]:
    """Keep only notes that a key press could have made.

    The piano model reports many notes that were never struck: echoes of real
    notes ringing under the pedal, and leftovers of other instruments. Two tests:
    1. The note must line up (within `max_offset` s) with an attack found in
       the audio itself, the sudden burst of sound a piano hammer makes, OR its
       own pitch must get suddenly louder by `own_rise` dB. The attack finder
       uses one sensitivity for the whole song, so it misses soft passages
       (Grapefruit Moon lost whole chords, 30 s of silence); an echo only
       fades, so the per-pitch jump brings those back without the echoes.
    2. It must not be far quieter than the loudest note struck around the same
       moment (within `neighbourhood` s), since echoes are much softer.
    Tuned on Passenger Seat 1:13-1:17, where 4 real chords became 61 notes.
    """
    import librosa

    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    env = librosa.onset.onset_strength(y=y.mean(axis=1), sr=sr, hop_length=HOP)
    attacks = librosa.onset.onset_detect(onset_envelope=env, sr=sr, hop_length=HOP,
                                         units="time", delta=sensitivity)
    starts = np.array([n.start for n in notes])
    vels = np.array([n.velocity for n in notes])
    db, fps = _pitch_db(wav_path)
    struck, loud = [], []
    for n in notes:
        on_attack = len(attacks) > 0 and np.min(np.abs(attacks - n.start)) <= max_offset
        rises = _rise(db, fps, n.pitch, n.start) >= own_rise
        struck.append(on_attack or rises)
        local_max = vels[np.abs(starts - n.start) <= neighbourhood].max()
        # The model's loudness for a note can be far too low: in Oh My Mother
        # real notes only 8 dB below the loudest pitch, with a clear attack,
        # were rated 33 against 56 and dropped (missing notes you could hear).
        # So a note that the recording itself shows is loud (within
        # `clearly_heard` dB of the loudest pitch) and freshly struck counts as
        # loud too. Echoes fail this: they only fade, so their pitch doesn't rise.
        heard = rises and _level_below_loudest(db, fps, n.pitch, n.start) >= -clearly_heard
        loud.append(n.velocity >= relative_loudness * local_max or heard)
    struck, loud = np.array(struck), np.array(loud)
    # 3. A note played about as hard as the song's typical note is real even
    #    when neither test 1 check sees it: in a fast run under the pedal the
    #    same key is often still ringing, so its own pitch barely rises
    #    (Grapefruit Moon's B-Bb-A-Ab triplets lost the A). Echoes are soft.
    typical = np.median(vels[struck & loud]) if (struck & loud).any() else 127
    keep = [n for n, s, l in zip(notes, struck, loud)
            if l and (s or n.velocity >= typical_share * typical)]
    print(f"Kept {len(keep)} of {len(notes)} notes that match a real key press")
    return keep
