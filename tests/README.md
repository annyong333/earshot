# Earshot's test suite

Sheet music is the answer key. Each file in `answer_keys/` holds one song's
chords from sheet music, and

    python -m earshot.evaluate           # score every song, show what changed
    python -m earshot.evaluate --save    # ...and keep these scores as the new baseline

runs the same piano steps as a real lesson on that song, scores the chords,
and compares with `scores.json` (the last saved scores). It ends with
"WORSE THAN BEFORE" and a list when anything dropped. Run it before and after
every change to how notes, beats or chords are found, and only keep changes
that don't make another song worse (or say why it's worth it).

The songs' audio lives in `work/` on the PC (not in git); a song whose audio
isn't there is skipped. Run it through Earshot once to get it.

## Adding a song

1. Put the song through Earshot (so its audio is in `work/<YouTube id>/`).
2. Copy `answer_keys/exile.json` and fill it in:
   - `video`: the YouTube id; `title`; `source`: where the sheet came from.
   - `transpose`: semitones from the sheet's key to the recording's (books
     often move songs to an easier key; exile's book is a half step higher, so -1).
   - `parts`: stretches of the song in order on the sheet. For each, the
     chords one per `beats_per_chord` beats (repeat a chord to hold it), and
     `search_seconds`: the window where that stretch starts in the recording.
     Sections inside a part are just named groups of its chords.
3. Run `python -m earshot.evaluate --save`.

A chord counts as right when its root and major/minor match (sevenths, sus
and power chords aside), or it names the same bass note as a slash chord.
