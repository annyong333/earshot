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

SR = 22050
LOW_SPLIT = 55  # G3: notes below this get the gentler low-note pluck test


def tuning_offset(wav: Path) -> float:
    """How far the recording sits from concert pitch, in semitones (-0.5..0.5)."""
    y, sr = librosa.load(str(wav), sr=SR, mono=True)
    return float(librosa.estimate_tuning(y=y, sr=sr, bins_per_octave=36))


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
    import librosa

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


def transcribe_guitar(wav: Path, work_dir: Path, onset_threshold: float = 0.5,
                      frame_threshold: float = 0.3) -> tuple[list[Note], float]:
    """Return the notes heard in `wav` and the tuning offset that was removed.

    If the recording is tuned a fraction of a semitone away from concert pitch,
    it is nudged back first, so notes are not rounded to the wrong pitch.
    """
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import predict

    offset = tuning_offset(wav)
    source = wav
    if abs(offset) > 0.15:
        y, sr = librosa.load(str(wav), sr=SR, mono=True)
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=-offset)
        source = work_dir / "guitar_tuned.wav"
        sf.write(str(source), y, sr)

    _, _, events = predict(
        str(source), build_icassp_2022_model_path(FilenameSuffix.onnx),
        onset_threshold=onset_threshold, frame_threshold=frame_threshold,
        minimum_note_length=60, minimum_frequency=75, maximum_frequency=1400,
        melodia_trick=True)
    notes = []
    for s, e, p, a, bends in events:
        bend, vibrato = read_bends(bends)
        notes.append(Note(int(p), float(s), float(e), int(min(127, max(1, a * 127))),
                          bend, vibrato))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes, offset

