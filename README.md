# Earshot

Listen to a song and get guitar tab, chords and piano sheet music.

**Status:** early prototype. Working so far:

- `python -m earshot.download <YouTube link>`: downloads a song's audio as a WAV file.
- `python -m earshot.separate <file.wav>`: splits it into drums, bass, vocals,
  guitar, piano and "other" using the Demucs model. Runs on the graphics card
  through DirectML (AMD, NVIDIA or Intel), or on the processor if there's no card.

Setup: install [uv](https://docs.astral.sh/uv/), then run commands with `uv run`.
