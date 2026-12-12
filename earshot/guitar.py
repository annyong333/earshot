"""Turn a guitar recording into notes with Spotify's Basic Pitch model.

Basic Pitch hears any pitched instrument and handles chords, which suits
guitar. We run its ONNX copy through onnxruntime, so TensorFlow is not needed.
"""
from __future__ import annotations

import logging
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from earshot.piano import Note

logging.getLogger().setLevel(logging.ERROR)  # Basic Pitch warns about missing TF

SPARSE_NOTES_PER_SECOND = 3.0
LOW_SPLIT = 55  # G3: notes below this get the gentler low-note pluck test


def read_bends(bends: list[int] | None) -> tuple[float, bool]:
    """Turn Basic Pitch's pitch track for one note (in thirds of a semitone,
    about 86 readings a second) into a bend size and a vibrato flag."""
    if not bends or len(bends) < 8:
        return 0.0, False
    from scipy.ndimage import median_filter

    track = median_filter(np.asarray(bends, dtype=float), size=5) / 3.0  # semitones
    start = float(np.median(track[:4]))
    rise = track - start
    # a bend has to hold at least ~90 ms at its height to count
    held = np.convolve(rise >= 0.5, np.ones(8), mode="same") >= 8
    bend = float(rise[held].max()) if held.any() else 0.0
    bend = round(bend * 2) / 2 if bend >= 0.5 else 0.0       # nearest half step
    # vibrato: the pitch swings up and down several times on a long note
    if len(track) <= 35 or bend:
        return bend, False
    wobble = (track - np.convolve(track, np.ones(15) / 15, mode="same"))[7:-7]
    crossings = int(np.sum(np.diff(np.sign(wobble)) != 0))
    return bend, float(np.std(wobble)) > 0.2 and crossings >= 8


def keep_plucked_notes(notes: list[Note], wav: Path, min_rise: float = 6.0,
                       quiet_rise: float = 9.0, relative_loudness: float = 0.6,
                       neighbourhood: float = 0.75, low_rise: float = 4.0,
                       low_attack_window: float = 0.1, low_min_length: float = 0.12) -> list[Note]:
    """Keep notes whose own pitch suddenly gets louder when they start.

    Picking a string, or hammering a finger onto it, makes that pitch jump in
    loudness. Echoes of ringing strings and sound leaking from other
    instruments do not. This test looks at each note's own pitch, which
    suits fingerpicking better than the piano's whole-track attack test:
    a soft pluck under a loud one is still found.
    Notes much quieter than their neighbours need a bigger jump.

    Low notes (below G3) build up slowly, so neither test alone is reliable
    for them. A low note is kept if it shows either sign of a pluck (an attack
    in the whole track within 0.1 s, or a smaller jump at its own pitch), as
    long as it rings for at least an eighth of a second.
    """
    from earshot.cleanup import HOP, _pitch_db, _rise

    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    attacks = librosa.onset.onset_detect(y=y.mean(axis=1), sr=sr, hop_length=HOP,
                                         units="time", delta=0.1)
    db, fps = _pitch_db(wav)
    starts = np.array([n.start for n in notes])
    vels = np.array([n.velocity for n in notes])
    keep = []
    for n in notes:
        rise = _rise(db, fps, n.pitch, n.start)
        if n.pitch < LOW_SPLIT:
            picked = len(attacks) and np.min(np.abs(attacks - n.start)) <= low_attack_window
            if (picked or rise >= low_rise) and n.end - n.start >= low_min_length:
                keep.append(n)
            continue
        local_max = vels[np.abs(starts - n.start) <= neighbourhood].max()
        need = quiet_rise if n.velocity < relative_loudness * local_max else min_rise
        if rise >= need:
            keep.append(n)
    print(f"Kept {len(keep)} of {len(notes)} notes that were really plucked")
    return keep


def transcribe_guitar(wav: Path, onset_threshold: float = 0.5,
                      frame_threshold: float = 0.3) -> list[Note]:
    """Return the notes heard in `wav`.

    The audio is used exactly as recorded. (An earlier version nudged
    slightly off-pitch recordings back to concert pitch first, but that
    smeared the start of every note and lost a third of them; the detector
    already copes with small tuning differences by itself.)
    """
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import predict

    source = wav

    def run(onset: float, frame: float):
        return predict(
            str(source), build_icassp_2022_model_path(FilenameSuffix.onnx),
            onset_threshold=onset, frame_threshold=frame,
            minimum_note_length=60, minimum_frequency=75, maximum_frequency=1400,
            melodia_trick=True)[2]

    events = run(onset_threshold, frame_threshold)
    seconds = sf.info(str(source)).duration
    if len(events) < SPARSE_NOTES_PER_SECOND * seconds:
        # Distortion and effects soften the start of each note, so the
        # detector misses many; listen more sensitively. The pluck test
        # afterwards throws out what is not real.
        print(f"Only {len(events)} notes in {seconds:.0f} s; listening more closely")
        events = run(onset_threshold - 0.1, frame_threshold - 0.05)
    notes = []
    for s, e, p, a, bends in events:
        bend, vibrato = read_bends(bends)
        notes.append(Note(int(p), float(s), float(e), int(min(127, max(1, a * 127))),
                          bend, vibrato))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes



def join_bends(notes: list[Note], max_gap: float = 0.04, max_step_length: float = 0.15,
               max_rise: int = 3) -> list[Note]:
    """Put bent notes back together.

    When a string is bent, the detector often hears a chain of short notes
    climbing a semitone at a time (A, A#, B), each starting the instant the
    last one stops. A picked or hammered note jumps straight to its pitch;
    only a bend glides through the pitches in between. Such a chain becomes
    one note at the starting pitch, with its bend size. A chain sliding back
    down right after (the release) is folded into the same note.
    """
    notes = sorted(notes, key=lambda n: n.start)
    used = [False] * len(notes)
    # notes starting right as each note ends, one semitone away
    out = []
    for i, n in enumerate(notes):
        if used[i]:
            continue
        chain, k = [i], i
        direction = +1
        peak = n.pitch
        while True:
            last = notes[chain[-1]]
            nxt = None
            for j in range(chain[-1] + 1, len(notes)):
                m = notes[j]
                if m.start > last.end + max_gap:
                    break
                if used[j] or abs(m.start - last.end) > max_gap:
                    continue
                # the next step, or the detector hearing the same pitch twice
                if m.pitch in (last.pitch + direction, last.pitch):
                    nxt = j
                    break
                if direction == +1 and m.pitch == last.pitch - 1 and peak - n.pitch >= 2:
                    direction, nxt = -1, j   # the release starts
                    break
            if nxt is None:
                break
            # every step but the last is a quick pass through a pitch
            if last.end - last.start > max_step_length and len(chain) > 1:
                break
            if direction == +1 and notes[nxt].pitch - n.pitch > max_rise:
                break
            if direction == -1 and notes[nxt].pitch < n.pitch:
                break
            chain.append(nxt)
            peak = max(peak, notes[nxt].pitch)
        rise = peak - n.pitch
        # a single half-step move could just as well be a hammer-on: needs
        # the pass through a middle pitch to count as a bend
        if rise >= 2 and n.end - n.start <= max_step_length:
            for j in chain:
                used[j] = True
            end = max(notes[j].end for j in chain)
            out.append(Note(n.pitch, n.start, end, max(notes[j].velocity for j in chain),
                            float(rise), False))
        else:
            used[i] = True
            out.append(n)
    out.sort(key=lambda n: (n.start, n.pitch))
    return out
