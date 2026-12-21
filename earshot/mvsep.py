"""Piano track and piano notes from MVSEP (mvsep.com), a separation service.

Two jobs, one after the other (a free account runs one at a time):
1. Piano separation ("MVSep Piano", BS Roformer SW model). Demucs, which
   Earshot runs locally, splits piano poorly; its own authors call the piano
   output experimental, with a lot of bleeding and artifacts. On Oh My Mother
   it filed much of the piano under "other" (piano audible 64% of the song,
   98% with MVSEP), leaving notes missing and static in the comparison. By
   ear MVSEP was "so much better, clearer, less missing notes, way less
   static"; the lesson found 75% of the song's piano notes instead of 56%.
2. Transkun, a newer piano-to-notes model, run on that piano track. Its
   lesson matched the recording's harmony a little better (stretches below
   0.8: 1% vs 4%) with no more notes than Earshot's own detector.

The API key lives with the other Earshot keys in
%USERPROFILE%\\.keys\\earshot-worker.json as "mvsep_token". Without it, or if
a job fails, Earshot does that step itself (Demucs / its own detector).

    python -m earshot.mvsep <song.wav> <out_dir>   try both jobs on one file
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import httpx

API = "https://mvsep.com/api"
KEYS_FILE = Path.home() / ".keys" / "earshot-worker.json"
PIANO = {"sep_type": "29", "add_opt1": "5"}     # MVSep Piano, BS Roformer SW model
GUITAR = {"sep_type": "31", "add_opt1": "7"}    # MVSep Guitar, BS Roformer SW model
TRANSKUN = {"sep_type": "113", "add_opt1": "0"}  # Transkun; the input is already piano only
WAV_16BIT = "1"
WAIT_LIMIT = 60 * 60                            # seconds before giving up on a job


def api_token() -> str | None:
    try:
        return json.loads(KEYS_FILE.read_text(encoding="utf-8-sig")).get("mvsep_token") or None
    except (OSError, ValueError):
        return None


def _ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _mp3_copy(wav: Path, mp3: Path) -> Path:
    """A smaller copy to send (320 kbps MP3: a few MB instead of ~100 MB)."""
    if not mp3.exists():
        subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-i", str(wav),
                        "-codec:a", "libmp3lame", "-b:a", "320k", str(mp3)], check=True)
    return mp3


def _job(upload: Path, params: dict, token: str, what: str) -> list[dict]:
    """Run one MVSEP job and return its finished files ({type, download, url})."""
    start = time.time()
    with httpx.Client(timeout=httpx.Timeout(300, connect=30)) as http:
        # MVSEP takes one job at a time per account ("You already have
        # unprocessed file in queue"), so if an earlier job (say, from a run
        # that was stopped) is still going, wait for it rather than give up
        while True:
            with upload.open("rb") as f:
                r = http.post(f"{API}/separation/create",
                              data={"api_token": token, "output_format": WAV_16BIT, **params},
                              files={"audiofile": (upload.name, f, "audio/mpeg")})
            job = r.json()
            if job.get("success"):
                break
            why = ((job.get("data") or {}).get("message")
                   or "; ".join(job.get("errors") or []) or f"HTTP {r.status_code}")
            if "unprocessed file in queue" not in why or time.time() - start > WAIT_LIMIT:
                raise RuntimeError(why)
            print(f"MVSEP {what}: waiting for an earlier job to finish")
            time.sleep(60)
        job_hash = job["data"]["hash"]
        print(f"MVSEP {what}: job started")
        status, data = "waiting", {}
        while time.time() - start < WAIT_LIMIT:
            time.sleep(15)
            got = http.get(f"{API}/separation/get", params={"hash": job_hash}).json()
            status, data = got.get("status", status), got.get("data") or {}
            if status in ("done", "failed", "not_found"):
                break
    if status != "done":
        raise RuntimeError(data.get("message") or f"job {status}")
    print(f"MVSEP {what}: done in {time.time() - start:.0f} s")
    return data.get("files") or []


def _download(url: str, out: Path) -> Path:
    with httpx.stream("GET", url, follow_redirects=True, timeout=600) as resp:
        resp.raise_for_status()
        with out.open("wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
    return out


def _named(files: list[dict], word: str, suffix: str = "") -> dict:
    """The file whose type or name says `word` (and ends with `suffix`)."""
    for f in files:
        label = f"{f.get('type', '')} {f.get('download', '')}".lower()
        if word in label and str(f.get("download", "")).lower().endswith(suffix):
            return f
    raise RuntimeError(f"no {word} file in MVSEP's result: {[f.get('download') for f in files]}")


def piano_track(wav: Path, out_dir: Path, token: str | None = None) -> Path | None:
    """MVSEP's piano track as out_dir/piano_mvsep.wav, or None (no key, or a failure)."""
    return _track("piano", PIANO, wav, out_dir, token)


def guitar_track(wav: Path, out_dir: Path, token: str | None = None) -> Path | None:
    """MVSEP's guitar track as out_dir/guitar_mvsep.wav, or None (no key, or a failure)."""
    return _track("guitar", GUITAR, wav, out_dir, token)


def _track(name: str, params: dict, wav: Path, out_dir: Path, token: str | None) -> Path | None:
    out = out_dir / f"{name}_mvsep.wav"
    if out.exists():
        return out
    token = token or api_token()
    if not token:
        print(f"No MVSEP API key; using Demucs's {name} track")
        return None
    try:
        files = _job(_mp3_copy(wav, out_dir / "mvsep_upload.mp3"), params, token, f"{name} separation")
        raw = _download(_named(files, name)["url"], out_dir / f"{name}_mvsep_download")
        # same sample rate and channels as the Demucs tracks, so everything lines up
        subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-i", str(raw),
                        "-ar", "44100", "-ac", "2", str(out)], check=True)
        raw.unlink(missing_ok=True)
        return out
    except Exception as e:  # any network or service problem: fall back to Demucs
        print(f"MVSEP {name} separation failed ({e}); using Demucs's {name} track")
        return None


def transkun_midi(piano_wav: Path, out_dir: Path, token: str | None = None) -> Path | None:
    """Transkun's notes for a piano-only track, as out_dir/piano_transkun.mid, or None."""
    out = out_dir / "piano_transkun.mid"
    if out.exists():
        return out
    token = token or api_token()
    if not token:
        return None
    try:
        files = _job(_mp3_copy(piano_wav, out_dir / "mvsep_piano_upload.mp3"), TRANSKUN, token,
                     "Transkun notes")
        return _download(_named(files, "transkun", ".midi")["url"], out)
    except Exception as e:
        print(f"MVSEP Transkun failed ({e}); using Earshot's own note detector")
        return None


if __name__ == "__main__":
    import sys

    piano = piano_track(Path(sys.argv[1]), Path(sys.argv[2]))
    print(piano, piano and transkun_midi(piano, Path(sys.argv[2])))
