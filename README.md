# Earshot

Listen to a song and get guitar tab, chords and piano sheet music.

**Status:** early prototype. Working so far:

- `python -m earshot.download <YouTube link>`: downloads a song's audio as a WAV file.
- `python -m earshot.separate <file.wav>`: splits it into drums, bass, vocals,
  guitar, piano and "other" using the Demucs model. Runs on the graphics card
  through DirectML (AMD, NVIDIA or Intel), or on the processor if there's no card.

- `python -m earshot.pipeline <YouTube link or file> "Title"`: the full piano
  path. Splits out the piano, detects its notes and the beats, and writes
  `piano.musicxml` (open in MuseScore), `piano.mid` and `piano.html` (sheet
  music you can view in a browser) into `work/<song id>/`.

Setup: install [uv](https://docs.astral.sh/uv/), then run commands with `uv run`.
