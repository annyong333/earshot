"""Turn a piano recording into note events (pitch, start, end, loudness).

Uses ByteDance's high-resolution piano transcription model, which also detects
the sustain pedal. The convolution layers run on the graphics card through
DirectML; the GRU (recurrent) layers are not supported by DirectML, so each GRU
is kept on the processor and its inputs and outputs are moved across.
"""
from __future__ import annotations

import contextlib
import io
import time
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

from earshot.separate import pick_device

SAMPLE_RATE = 16000  # what the model expects


class _CpuGRU(torch.nn.Module):
    """Runs a wrapped GRU on the processor, whatever device its input is on."""

    def __init__(self, gru: torch.nn.GRU):
        super().__init__()
        self.gru = gru

    def _apply(self, fn, *args, **kwargs):  # ignore .to(device): stay on the CPU
        return self

    def forward(self, x, h=None):
        out, h = self.gru(x.cpu(), None if h is None else h.cpu())
        return out.to(x.device), h.to(x.device)


def _keep_grus_on_cpu(module: torch.nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, torch.nn.GRU):
            setattr(module, name, _CpuGRU(child))
        else:
            _keep_grus_on_cpu(child)


@dataclass
class Note:
    pitch: int        # MIDI number, 60 = middle C
    start: float      # seconds
    end: float        # seconds
    velocity: int     # 1-127, how hard the key was struck
    bend: float = 0.0       # guitar: largest upward bend, in semitones
    vibrato: bool = False   # guitar: the pitch wobbles while it rings


@dataclass
class Pedal:
    start: float
    end: float


def transcribe_piano(wav_path: Path, midi_out: Path | None = None
                     ) -> tuple[list[Note], list[Pedal]]:
    from piano_transcription_inference import PianoTranscription

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = torch.from_numpy(audio.mean(axis=1))
    mono = torchaudio.functional.resample(mono, sr, SAMPLE_RATE).numpy()

    with contextlib.redirect_stdout(io.StringIO()):  # the library is chatty
        model = PianoTranscription(device=torch.device("cpu"))
        device = pick_device()
        if device.type != "cpu":
            _keep_grus_on_cpu(model.model)
            model.model.to(device)
        start = time.time()
        result = model.transcribe(mono, str(midi_out) if midi_out else None)
    print(f"Transcribed piano in {time.time() - start:.1f} s")

    notes = [Note(int(e["midi_note"]), float(e["onset_time"]), float(e["offset_time"]),
                  int(e["velocity"])) for e in result["est_note_events"]]
    pedals = [Pedal(float(e["onset_time"]), float(e["offset_time"]))
              for e in result["est_pedal_events"]]
    return notes, pedals


if __name__ == "__main__":
    import sys

    wav = Path(sys.argv[1])
    notes, pedals = transcribe_piano(wav, wav.with_suffix(".mid"))
    print(f"{len(notes)} notes, {len(pedals)} pedal presses")
    for n in notes[:15]:
        print(n)


def pedals_from_midi(midi_path: Path) -> list[Pedal]:
    """Read sustain-pedal presses (MIDI controller 64) from a MIDI file."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(midi_path))
    pedals, down = [], None
    events = sorted((c.time, c.value) for i in pm.instruments
                    for c in i.control_changes if c.number == 64)
    for t, value in events:
        if value >= 64 and down is None:
            down = t
        elif value < 64 and down is not None:
            pedals.append(Pedal(down, t))
            down = None
    return pedals
