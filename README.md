# Earshot

Listen to a song and get guitar tab, chords and piano sheet music.

**Status:** early prototype. Working so far:

- `python -m earshot.download <YouTube link>`: downloads a song's audio as a WAV file.
- `python -m earshot.separate <file.wav>`: splits it into drums, bass, vocals,
  guitar, piano and "other" using the Demucs model. Runs on the graphics card
  through DirectML (AMD, NVIDIA or Intel), or on the processor if there's no card.

- `python -m earshot.pipeline guitar <YouTube link or file> "Title" "Artist"`:
  the guitar lesson. Detects the guitar notes (Basic Pitch), picks the capo,
  strings, frets and fingers, names the chords (using the bass for the root),
  and writes `guitar.html` next to a small `video.mp4`: the video, a chord
  card, a live fretboard and scrolling tab that follow the music. A "Full tab"
  view shows the whole song bar by bar (click a bar to play from it), prints
  cleanly, and downloads as plain-text tab. Open it in Edge or Chrome. Also writes `guitar.mid` and `guitar.mp3`.
  Fingering style: by default Earshot decides passage by passage between
  open-position playing (strumming, fingerpicking) and lead playing up the
  neck (solos, single-note lines). Add `--style open` or `--style lead` to
  use one style for the whole song.
- `uv run python tools/bench_fretting.py <folder of tabs>`: scores the
  fingering against published tabs of eight test sections (see the file for
  the songs and the tab file names).
- `python -m earshot.pipeline [piano] <YouTube link or file> "Title"`: the full piano
  path. Splits out the piano, detects its notes and the beats, and writes
  `piano.musicxml` (open in MuseScore), `piano.mid` and `piano.html` (sheet
  music you can view in a browser) into `work/<song id>/`.

Setup: install [uv](https://docs.astral.sh/uv/), then run commands with `uv run`.
