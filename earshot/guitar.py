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


def tuning_offset(wav: Path) -> float:
    """How far the recording sits from concert pitch, in semitones (-0.5..0.5)."""
    y, sr = librosa.load(str(wav), sr=SR, mono=True)
    return float(librosa.estimate_tuning(y=y, sr=sr, bins_per_octave=36))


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
    notes = [Note(int(p), float(s), float(e), int(min(127, max(1, a * 127))))
             for s, e, p, a, _ in events]
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes, offset

