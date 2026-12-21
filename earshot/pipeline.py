"""Run the whole song -> sheet music process, reusing any steps already done."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from earshot.audio import media_offset, midi_to_wav_array, side_by_side, to_mp3
from earshot.cleanup import (drop_faint_notes, drop_overtones, keep_real_attacks, merge_false_repeats,
                             playback_velocity)
from earshot.beats import lock_to_attacks, split_slow_beats, steady_beats, track_beats
from earshot.chords import detect_chords, tidy_chords
from earshot.download import fetch_audio, fetch_video
from earshot.fretting import best_fretting, fret_song, mark_legato
from earshot.guitar import join_bends, keep_plucked_notes, low_notes_from_bass, transcribe_guitar
from earshot.player import build_player
from earshot.riff import repeat_cleanup
from earshot.second_opinion import combine, guitab_notes
from earshot.shapes import apply_shape_fingers
from earshot.notation import beats_to_time, build_score, write_performance_midi
from earshot.piano import Note, pedals_from_midi, transcribe_piano
from earshot.render import render_html
from earshot.separate import separate
from earshot.mvsep import guitar_track as mvsep_guitar_track, piano_track as mvsep_piano_track, transkun_midi

WORK = Path("work")


def _prepare(source: str) -> tuple[Path, Path]:
    """Download (if needed) and split the song; returns (song wav, stem folder)."""
    wav = Path(source) if Path(source).exists() else None
    if wav is None:
        wav = fetch_audio(source, WORK)
    song_dir = WORK / wav.stem
    if not (song_dir / "guitar.wav").exists() or not (song_dir / "piano.wav").exists():
        separate(wav, song_dir)
    return wav, song_dir


def _sounding_share(wav: Path, quiet_db: float = -35.0) -> float:
    """Share of the song's seconds in which this track is clearly audible."""
    import soundfile as sf

    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    frames = y[:len(y) // sr * sr].reshape(-1, sr)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    return float(np.mean(db > quiet_db)) if len(db) else 0.0


def _stem_for(song_dir: Path, name: str, weak: float = 0.3) -> tuple[Path, str | None]:
    """The track to transcribe for `name` ("piano" or "guitar"), plus a note for
    the lesson when it isn't just that instrument's own track.

    The splitter only knows a plain acoustic piano and guitar. Electric
    pianos, organs, synths and some guitars (nylon-string, heavy effects) all
    land in "other". When the instrument's own track is nearly silent but
    "other" is busy (Alligator Song: piano 9%, other 96% of the song), the
    lesson is made from the two together. A song with a clear piano or guitar
    keeps its clean track, since "other" also holds strings, horns and pads."""
    own, other = song_dir / f"{name}.wav", song_dir / "other.wav"
    if not other.exists():
        return own, None
    own_share, other_share = _sounding_share(own), _sounding_share(other)
    print(f"{name} track audible {own_share:.0%} of the song, other {other_share:.0%}")
    if own_share >= weak or other_share < 2 * own_share:
        return own, None
    mixed = song_dir / f"{name}_with_other.wav"
    if not mixed.exists():
        import soundfile as sf

        a, sr = sf.read(str(own), dtype="float32", always_2d=True)
        b, _ = sf.read(str(other), dtype="float32", always_2d=True)
        n = min(len(a), len(b))
        sf.write(str(mixed), a[:n] + b[:n], sr)
    kind = "keyboard" if name == "piano" else "guitar"
    return mixed, (f"Little plain {name} was found in this recording, so this lesson also "
                   f"includes the other instruments, such as electric {kind}s.")


def _beats(wav: Path, song_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    beats_file = song_dir / "beats.json"
    if beats_file.exists():
        b = json.loads(beats_file.read_text())
        return np.asarray(b["beats"]), np.asarray(b["downbeats"])
    beats, downbeats = track_beats(wav)
    beats_file.write_text(json.dumps({"beats": beats.tolist(), "downbeats": downbeats.tolist()}))
    return beats, downbeats


def guitar_bar_lines(song_dir: Path) -> np.ndarray:
    """The bar lines (downbeat times) the guitar lesson shows."""
    return _beats(song_dir.with_suffix(".wav"), song_dir)[1]


def pick_attacks(wav: Path) -> np.ndarray:
    """Moments where a string was picked (sudden bursts in the whole track)."""
    import librosa
    import soundfile as sf

    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    return librosa.onset.onset_detect(y=y.mean(axis=1), sr=sr, hop_length=256,
                                      units="time", delta=0.1)


def guitar_stem(wav: Path, song_dir: Path, online: bool = True) -> Path:
    """The guitar track to transcribe. MVSEP's guitar model (BS Roformer SW)
    beat Demucs's guitar track on all five tab songs tried (Carissa: notes
    right 57% -> 64%, tab notes found 76% -> 83%); Demucs's is the fallback.
    `online=False` uses only what's already on this PC, for the test suite."""
    stem = mvsep_guitar_track(wav, song_dir) if online else song_dir / "guitar_mvsep.wav"
    if stem is None or not stem.exists() or _sounding_share(stem) < 0.3:
        stem, _ = _stem_for(song_dir, "guitar")
    return stem


def guitar_notes(stem: Path, song_dir: Path) -> list[Note]:
    """The guitar's notes, cleaned up (also what the test suite checks).
    Detected notes are cached next to the stem, so a rebuild is quick."""
    def cached(path: Path, make) -> list[Note]:
        if path.exists():
            return [Note(**n) for n in json.loads(path.read_text())["notes"]]
        found = make()
        path.write_text(json.dumps({"notes": [asdict(n) for n in found]}))
        return found

    notes = cached(song_dir / f"{stem.stem}_notes.json", lambda: transcribe_guitar(stem))
    notes = merge_false_repeats(keep_plucked_notes(join_bends(notes), stem), stem)
    low = cached(song_dir / f"{stem.stem}_low_notes.json",
                 lambda: low_notes_from_bass(stem, song_dir / "bass.wav", notes))
    return sorted(notes + low, key=lambda n: (n.start, n.pitch))


def guitar_tab(stem: Path, song_dir: Path, style: str = "auto"):
    """The guitar part as a tab (also what the test suite checks).

    The tuning and capo are chosen from our own detector's notes (Guitab only
    knows standard tuning, so its notes would pull the choice that way); the
    tab itself is made from the notes both detectors agree on (see
    earshot.second_opinion). Returns (fretting, scores of each tuning and capo,
    repeat-cleanup report or None, the notes before fretting)."""
    ours = guitar_notes(stem, song_dir)
    notes, riff = repeat_cleanup(ours, stem)
    fretting, capo_scores = best_fretting(notes, style=style)
    theirs = guitab_notes(stem, song_dir)
    if theirs is not None:
        mixed = combine(ours, theirs)
        print(f"Second detector: {len(ours)} of our notes and {len(theirs)} of Guitab's -> {len(mixed)} kept")
        notes, riff = repeat_cleanup(mixed, stem)
        fretting = fret_song(notes, fretting.capo, fretting.tuning_shift, style, fretting.tuning,
                             open_rules=fretting.tuning != "standard")
    return fretting, capo_scores, riff, notes


def guitar_lesson(source: str, title: str | None = None, artist: str = "",
                  style: str = "auto") -> Path:
    """Make the guitar lesson player (guitar.html) plus guitar.mid / guitar.mp3.

    style: "auto" picks open-position or lead fingering passage by passage;
    "open" or "lead" uses one for the whole song."""
    wav, song_dir = _prepare(source)
    title = title or wav.stem
    stem = guitar_stem(wav, song_dir)
    print(f"Guitar track: {stem.name}")

    fretting, capo_scores, riff, notes = guitar_tab(stem, song_dir, style)
    if riff:
        print(f"Repeating pattern of {riff.size} notes every {riff.size * riff.pulse:.2f} s: "
              f"{riff.cleaned} of {riff.groups} passes cleaned by their look-alikes, "
              f"{riff.before} -> {riff.after} notes")
    mark_legato(fretting.notes, pick_attacks(stem))
    top = sorted(capo_scores.items(), key=lambda kv: kv[1])[:3]
    print(f"Tuning {fretting.tuning} {fretting.tuning_shift:+d}, capo {fretting.capo} (best: "
          + ", ".join(f"{t} {s:+d} capo {c} = {v:.0f}" for (t, s, c), v in top) + ")")
    beats, downbeats = _beats(wav, song_dir)   # the same bar lines as guitar_bar_lines
    # chords are found pass by pass of a repeating pattern (each pass is one
    # chord's arpeggio), but bar lines always come from the beat tracker: a
    # pattern can start mid-bar or span two bars (Fast Car's starts about a
    # beat after the bar line), and its passes as bars missed nearly every
    # bar line in the tab
    steps = np.array(riff.starts) if riff else beats
    chords = tidy_chords(detect_chords(notes, steps, song_dir / "bass.wav"),
                         float(np.median(np.diff(steps))))
    if fretting.tuning == "standard":   # the usual chord shapes only exist in standard tuning
        print(f"Used standard chord-shape fingers for "
              f"{apply_shape_fingers(fretting.notes, chords, fretting.capo + fretting.tuning_shift)} notes")

    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=25)  # steel-string acoustic
    inst.notes = [pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start,
                                   end=max(n.end, n.start + 0.25)) for n in fretting.notes]
    pm.instruments.append(inst)
    pm.write(str(song_dir / "guitar.mid"))
    played = midi_to_wav_array(song_dir / "guitar.mid", program=25)
    to_mp3(played, song_dir / "guitar.mp3")
    # left ear: the isolated guitar; right ear: Earshot's version
    to_mp3(side_by_side(stem, played), song_dir / "guitar_compare.mp3")

    video = song_dir / "video.mp4"
    try:
        fetch_video(wav.stem, video)
    except Exception as e:  # not a YouTube song, or video unavailable
        print(f"No video ({e}); the player will use the audio only")
        to_mp3(wav, song_dir / "song.mp3")
        video = song_dir / "song.mp3"
    offset = media_offset(wav, video)
    print(f"Video sound is {offset * 1000:+.0f} ms from the transcribed audio")
    out = build_player(song_dir / "guitar.html", title, artist, video.name, fretting,
                       chords, beats.tolist(), downbeats.tolist(), offset,
                       compare="guitar_compare.mp3", earshot="guitar.mp3")
    print(f"Wrote {out}")
    return out


def notes_from_transkun(midi: Path) -> list[Note]:
    """Transkun's notes, with its loudness rescaled to Earshot's own detector's
    (Transkun's typical note is about 25 of 127, Earshot's about 56), since the
    clean-up steps use fixed loudness limits tuned on Earshot's detector."""
    import pretty_midi

    found = [n for inst in pretty_midi.PrettyMIDI(str(midi)).instruments for n in inst.notes]
    if not found:
        return []
    scale = 56 / max(float(np.median([n.velocity for n in found])), 1.0)
    return sorted((Note(pitch=n.pitch, start=n.start, end=n.end,
                        velocity=int(min(127, max(1, round(n.velocity * scale)))))
                   for n in found), key=lambda n: n.start)


@dataclass
class PianoSteps:
    """What the piano lesson is built from (also what the test suite checks)."""
    stem: Path                 # the track the notes come from
    note: str | None           # a remark for the lesson page, if any
    notes: list[Note]
    pedals: list
    beats: np.ndarray          # one time per beat, lined up with the piano
    chords: list
    downbeats: np.ndarray | None = None   # the beat tracker's bar lines


def piano_steps(wav: Path, song_dir: Path, online: bool = True) -> PianoSteps:
    """Notes, beats and chords for the piano lesson. `online=False` uses only
    what's already on this PC (no MVSEP upload), for the test suite."""
    if not (song_dir / "piano.wav").exists():
        separate(wav, song_dir)   # still needed: bass (chords), and the fallback
    # MVSEP's piano model is far cleaner than Demucs's (see earshot/mvsep.py);
    # Demucs's piano track (plus "other" when it's thin) is the fallback.
    if online:
        stem, note = mvsep_piano_track(wav, song_dir), None
    else:
        cached = song_dir / "piano_mvsep.wav"
        stem, note = (cached if cached.exists() else None), None
    if stem is None or _sounding_share(stem) < 0.3:
        stem, note = _stem_for(song_dir, "piano")

    # Notes: MVSEP's Transkun when it's on MVSEP's piano track, else Earshot's own detector
    tk = None
    if stem.name == "piano_mvsep.wav":
        cached = song_dir / "piano_transkun.mid"
        tk = transkun_midi(stem, song_dir) if online else (cached if cached.exists() else None)
    if tk is not None:
        notes, raw_midi = notes_from_transkun(tk), tk
        print(f"Transkun heard {len(notes)} notes")
    else:
        notes_file = song_dir / f"{stem.stem}_notes.json"
        raw_midi = song_dir / f"{stem.stem}_raw.mid"
        if notes_file.exists():
            notes = [Note(**n) for n in json.loads(notes_file.read_text())]
        else:
            notes, _ = transcribe_piano(stem, raw_midi)
            notes_file.write_text(json.dumps([asdict(n) for n in notes]))
    pedals = pedals_from_midi(raw_midi) if raw_midi.exists() else []
    notes = drop_overtones(drop_faint_notes(keep_real_attacks(notes, stem), stem), stem)
    notes = merge_false_repeats(notes, stem)

    beats_file = song_dir / "beats.json"
    if beats_file.exists():
        saved = json.loads(beats_file.read_text())
        beats, downbeats = np.asarray(saved["beats"]), np.asarray(saved["downbeats"])
    else:
        beats, downbeats = track_beats(wav)
        beats_file.write_text(json.dumps({"beats": beats.tolist(),
                                          "downbeats": downbeats.tolist()}))

    beats = steady_beats(split_slow_beats(beats), stem)
    # line the beats up with the piano itself, not the whole band
    attacks = np.unique(np.round([n.start for n in notes], 2))
    beats = lock_to_attacks(beats, attacks[np.r_[True, np.diff(attacks) > 0.04]])
    bass = song_dir / "bass.wav"
    chords = tidy_chords(detect_chords(notes, beats, bass if bass.exists() else None),
                         float(np.median(np.diff(beats))))
    return PianoSteps(stem, note, notes, pedals, beats, chords, downbeats)


def piano_score(source: str, title: str | None = None, sheet: str | None = None) -> Path:
    """`source` is a YouTube link, a yt-dlp search, or a local audio file.
    `sheet` is a link to the song's original sheet music for the guide: a PDF,
    or a tutorial video that shows it (without one, the song's own video is
    checked for sheet music or tab on screen)."""
    wav = Path(source) if Path(source).exists() else None
    video_id = None
    if wav is None:
        wav = fetch_audio(source, WORK)
        video_id = wav.stem
    song_dir = WORK / wav.stem
    title = title or wav.stem

    steps = piano_steps(wav, song_dir)
    stem, note, notes, pedals, beats, chords = (steps.stem, steps.note, steps.notes,
                                                steps.pedals, steps.beats, steps.chords)
    import soundfile as sf
    from earshot.checks import check_piano
    problems = check_piano(notes, beats, chords, sf.info(str(wav)).duration)
    (song_dir / "piano_checks.json").write_text(json.dumps(problems))   # the worker shows these
    for p in problems:
        print(f"CHECK: {p}")
    score, placed, grid = build_score(notes, beats, title, pedals, chords=chords,
                                      downbeats=steps.downbeats)
    xml = Path(score.write("musicxml", fp=str(song_dir / "piano.musicxml")))
    # MIDI and MP3 play the written notes, but timed to the real performance's
    # beats, so they line up with the original recording; notes that are soft
    # in the recording are played soft.
    placed = [replace(p, velocity=playback_velocity(
                  p.velocity, p.pitch, beats_to_time(p.start + grid[1], grid[0]), stem))
              for p in placed]
    midi = write_performance_midi(placed, grid, song_dir / "piano.mid", pedals)
    played = midi_to_wav_array(midi)
    to_mp3(played, song_dir / "piano.mp3")
    # left ear: the isolated piano (or keyboards); right ear: Earshot's version
    to_mp3(side_by_side(stem, played), song_dir / "piano_compare.mp3")
    html = render_html(xml, song_dir / "piano.html", title, timing=grid, audio="piano.mp3",
                       note=note, compare="piano_compare.mp3")
    print(f"Wrote {xml}, {midi}, piano.mp3 and {html}")
    per_bar = score.parts[0].recurse().getElementsByClass("TimeSignature")[0].numerator
    try:
        song_guide(wav, song_dir, title, notes, chords, placed, grid, per_bar,
                   video_id=video_id, sheet=sheet)
    except Exception as e:   # the guide is a bonus: never lose the lesson over it
        print(f"No song guide ({type(e).__name__}: {e})")
    return html


def song_guide(wav: Path, song_dir: Path, title: str, notes: list[Note], chords: list,
               placed: list, grid: tuple, per_bar: int, video_id: str | None = None,
               sheet: str | None = None) -> Path:
    """The Song Guide (guide.html): key, main progression, song map, left hand,
    flourishes and practice recordings, explained by Claude when the Claude
    Code command line tool is on this PC (see earshot/guide.py), plus the
    original sheet music when there is some (see earshot/source_sheet.py)."""
    from earshot.guide import analyze, build_guide, write_explanation
    from earshot.notation import detect_key

    k = detect_key(notes)
    beats, first = grid
    analysis = analyze(chords, placed, beats, first, per_bar, k.tonic.pitchClass, k.mode,
                       song_dir / "vocals.wav", song_dir / "instrumental.wav",
                       notes=notes, bass_wav=song_dir / "bass.wav")
    (song_dir / "guide_analysis.json").write_text(json.dumps(analysis, indent=1))
    text = write_explanation(analysis, title)
    if text:
        (song_dir / "guide_text.json").write_text(json.dumps(text, indent=1))
    else:
        print("Claude didn't write the guide's explanation; using the plain one")
    if not (song_dir / "song.mp3").exists():
        to_mp3(wav, song_dir / "song.mp3")     # the guide's song player
    original = None
    try:
        from earshot.source_sheet import original_sheet
        original = original_sheet(song_dir, song_video=video_id, link=sheet)
    except Exception as e:   # a bonus on a bonus: the guide still comes without it
        print(f"No original sheet music ({type(e).__name__}: {e})")
    if sheet and not original:   # a link given on purpose: say so on the song (the worker shows these)
        checks = song_dir / "piano_checks.json"
        found = json.loads(checks.read_text()) if checks.exists() else []
        checks.write_text(json.dumps(found + [
            "Couldn't read the sheet music link (it needs to be a PDF file or a YouTube video "
            "that shows the sheet music), so the guide doesn't include it"]))
    out = build_guide(analysis, song_dir, title, "song.mp3", text, sheet=original)
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    import sys

    # usage: python -m earshot.pipeline [piano|guitar] <link or wav> [title] [artist]
    #        [--style auto|open|lead]   (guitar only)
    #        [--sheet <PDF or video link>]   (piano only: the original sheet music)
    args = sys.argv[1:]
    style, sheet = "auto", None
    if "--sheet" in args:
        i = args.index("--sheet")
        sheet = args[i + 1]
        del args[i:i + 2]
    if "--style" in args:
        i = args.index("--style")
        style = args[i + 1]
        del args[i:i + 2]
        if style not in ("auto", "open", "lead"):
            sys.exit("--style must be auto, open or lead")
    kind = args.pop(0) if args[0] in ("piano", "guitar") else "piano"
    src, rest = args[0], args[1:]
    if kind == "guitar":
        guitar_lesson(src, *rest, style=style)
    else:
        piano_score(src, *rest[:1], sheet=sheet)
