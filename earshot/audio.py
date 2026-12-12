"""Make listenable audio: play a MIDI file with a real piano sound, save as MP3."""
from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pretty_midi
import tinysoundfont

SOUNDFONT = Path.home() / ".earshot" / "FluidR3Mono_GM.sf3"
SR = 44100


def midi_to_wav_array(midi_path: Path, program: int = 0) -> np.ndarray:
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    events = []  # (time, kind, pitch, velocity); kind: 0 off, 1 on, 2 pedal up, 3 pedal down
    for inst in pm.instruments:
        for n in inst.notes:
            events.append((n.start, 1, n.pitch, n.velocity))
            events.append((n.end, 0, n.pitch, 0))
        for c in inst.control_changes:
            if c.number == 64:
                events.append((c.time, 3 if c.value >= 64 else 2, 0, 0))
    events.sort(key=lambda e: (e[0], e[1] % 2))  # releases before presses at a tie

    synth = tinysoundfont.Synth(samplerate=SR)
    sfid = synth.sfload(str(SOUNDFONT))
    synth.program_select(0, sfid, 0, program)
    # Sustain pedal: while it is down, released keys keep sounding until the
    # pedal comes up (done here rather than relying on the synth's own support).
    chunks, now, pedal_down, held = [], 0.0, False, set()
    for t, kind, pitch, vel in events:
        n = int(round((t - now) * SR))
        if n > 0:
            chunks.append(np.frombuffer(synth.generate(n), dtype=np.float32).copy())
            now += n / SR
        if kind == 1:
            if pitch in held:  # re-striking a held key: stop the old one first
                synth.noteoff(0, pitch)
                held.discard(pitch)
            synth.noteon(0, pitch, vel)
        elif kind == 0:
            if pedal_down:
                held.add(pitch)
            else:
                synth.noteoff(0, pitch)
        elif kind == 3:
            pedal_down = True
        else:
            pedal_down = False
            for h in held:
                synth.noteoff(0, h)
            held.clear()
    chunks.append(np.frombuffer(synth.generate(SR * 3), dtype=np.float32).copy())  # ring out
    return np.concatenate(chunks).reshape(-1, 2)


def to_mp3(audio: np.ndarray | Path, out: Path, sr: int = SR) -> Path:
    """Write float stereo samples (or an existing audio file) as an MP3."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    if isinstance(audio, Path):
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(audio)]
        data = None
    else:
        peak = float(np.abs(audio).max()) or 1.0
        data = (audio / peak * 0.9).astype(np.float32).tobytes()
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(sr),
               "-ac", "2", "-i", "pipe:0"]
    subprocess.run(cmd + ["-codec:a", "libmp3lame", "-b:a", "160k", str(out)],
                   input=data, check=True)
    return out


if __name__ == "__main__":
    import sys

    midi = Path(sys.argv[1])
    print(to_mp3(midi_to_wav_array(midi), midi.with_suffix(".mp3")))
