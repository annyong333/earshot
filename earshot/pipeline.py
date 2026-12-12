"""Run the whole song -> sheet music process, reusing any steps already done."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from earshot.audio import midi_to_wav_array, to_mp3
from earshot.cleanup import keep_real_attacks, merge_false_repeats
from earshot.beats import steady_beats, track_beats
from earshot.download import fetch_audio
from earshot.notation import build_score, write_performance_midi
from earshot.piano import Note, pedals_from_midi, transcribe_piano
from earshot.render import render_html
from earshot.separate import separate

WORK = Path("work")


def piano_score(source: str, title: str | None = None) -> Path:
    """`source` is a YouTube link, a yt-dlp search, or a local audio file."""
    wav = Path(source) if Path(source).exists() else None
    if wav is None:
        wav = fetch_audio(source, WORK)
    song_dir = WORK / wav.stem
    title = title or wav.stem

    stem = song_dir / "piano.wav"
    if not stem.exists():
        separate(wav, song_dir)

    notes_file = song_dir / "piano_notes.json"
    if notes_file.exists():
        notes = [Note(**n) for n in json.loads(notes_file.read_text())]
    else:
        notes, _ = transcribe_piano(stem, song_dir / "piano_raw.mid")
        notes_file.write_text(json.dumps([asdict(n) for n in notes]))
    pedals = pedals_from_midi(song_dir / "piano_raw.mid")
    notes = keep_real_attacks(notes, stem)
    notes = merge_false_repeats(notes, stem)

    beats_file = song_dir / "beats.json"
    if beats_file.exists():
        beats = np.asarray(json.loads(beats_file.read_text())["beats"])
    else:
        beats, downbeats = track_beats(wav)
        beats_file.write_text(json.dumps({"beats": beats.tolist(),
                                          "downbeats": downbeats.tolist()}))

    beats = steady_beats(beats, stem)
    score, placed, grid = build_score(notes, beats, title, pedals)
    xml = Path(score.write("musicxml", fp=str(song_dir / "piano.musicxml")))
    # MIDI and MP3 play the written notes, but timed to the real performance's
    # beats, so they line up with the original recording.
    midi = write_performance_midi(placed, grid, song_dir / "piano.mid", pedals)
    to_mp3(midi_to_wav_array(midi), song_dir / "piano.mp3")
    html = render_html(xml, song_dir / "piano.html", title)
    print(f"Wrote {xml}, {midi}, piano.mp3 and {html}")
    return html


if __name__ == "__main__":
    import sys

    piano_score(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
