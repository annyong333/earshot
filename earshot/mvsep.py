"""Get a song's piano track from MVSEP (mvsep.com), a separation service.

Demucs, which Earshot runs locally, splits piano poorly: its own authors call
the piano output experimental, with a lot of bleeding and artifacts. On Oh My
Mother it filed much of the piano under "other" (piano audible 64% of the
song against 98% with MVSEP), which left notes missing and static in the
comparison. MVSEP's piano model (BS Roformer SW) sounded far cleaner, and the
lesson made from it found 75% of the song's piano notes instead of 56%.

The API key lives with the other Earshot keys in
%USERPROFILE%\\.keys\\earshot-worker.json as "mvsep_token". Without it, or if
MVSEP fails, Earshot falls back to Demucs. Free accounts may run one job at
a time, which is all Earshot ever needs.

    python -m earshot.mvsep <song.wav> <out_dir>   try it on one file
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import httpx

API = "https://mvsep.com/api"
KEYS_FILE = Path.home() / ".keys" / "earshot-worker.json"
PIANO = {"sep_type": "29", "add_opt1": "5"}   # MVSep Piano, BS Roformer SW model
WAV_16BIT = "1"
WAIT_LIMIT = 45 * 60                           # seconds before giving up on a job


def api_token() -> str | None:
    try:
        return json.loads(KEYS_FILE.read_text(encoding="utf-8-sig")).get("mvsep_token") or None
    except (OSError, ValueError):
        return None


def _upload_copy(wav: Path, out_dir: Path) -> Path:
    """A smaller copy to send (a 320 kbps MP3: a few MB instead of ~100 MB)."""
    import imageio_ffmpeg

    mp3 = out_dir / "mvsep_upload.mp3"
    if not mp3.exists():
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(wav),
                        "-codec:a", "libmp3lame", "-b:a", "320k", str(mp3)], check=True)
    return mp3


def piano_track(wav: Path, out_dir: Path, token: str | None = None) -> Path | None:
    """Write MVSEP's piano track to out_dir/piano_mvsep.wav and return it, or
    None if there's no API key or MVSEP fails (the reason is printed)."""
    out = out_dir / "piano_mvsep.wav"
    if out.exists():
        return out
    token = token or api_token()
    if not token:
        print("No MVSEP API key; using Demucs's piano track")
        return None
    try:
        return _run(wav, out_dir, out, token)
    except Exception as e:  # any network or service problem: fall back to Demucs
        print(f"MVSEP failed ({e}); using Demucs's piano track")
        return None


def _run(wav: Path, out_dir: Path, out: Path, token: str) -> Path:
    import soundfile as sf
    import imageio_ffmpeg

    start = time.time()
    upload = _upload_copy(wav, out_dir)
    with httpx.Client(timeout=httpx.Timeout(120, connect=30)) as http:
        with upload.open("rb") as f:
            r = http.post(f"{API}/separation/create",
                          data={"api_token": token, "output_format": WAV_16BIT, **PIANO},
                          files={"audiofile": (upload.name, f, "audio/mpeg")})
        job = r.json()
        if not job.get("success"):
            raise RuntimeError(job.get("data", {}).get("message") or f"HTTP {r.status_code}")
        job_hash = job["data"]["hash"]
        print(f"MVSEP job {job_hash} started")
        status, data = "waiting", {}
        while time.time() - start < WAIT_LIMIT:
            time.sleep(10)
            got = http.get(f"{API}/separation/get", params={"hash": job_hash}).json()
            data = got.get("data", {})
            status = got.get("status") or data.get("status") or status
            if status in ("done", "failed", "not_found"):
                break
        if status != "done":
            raise RuntimeError(data.get("message") or f"job {status}")
        files = data.get("files") or []
        piano = [f for f in files if "piano" in json.dumps(f).lower() and "other" not in
                 str(f.get("type") or f.get("download") or f.get("url") or "").lower()]
        link = (piano or files)[0]
        url = link.get("url") or link.get("download") if isinstance(link, dict) else link
        raw = out_dir / "piano_mvsep_download"
        with http.stream("GET", url, follow_redirects=True) as resp:
            resp.raise_for_status()
            with raw.open("wb") as f:
                for chunk in resp.iter_bytes():
                    f.write(chunk)
    # same sample rate and channels as the Demucs tracks, so everything lines up
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(raw),
                    "-ar", "44100", "-ac", "2", str(out)], check=True)
    raw.unlink(missing_ok=True)
    seconds = sf.info(str(out)).duration
    print(f"MVSEP piano track: {seconds:.0f} s of audio in {time.time() - start:.0f} s")
    return out


if __name__ == "__main__":
    import sys

    print(piano_track(Path(sys.argv[1]), Path(sys.argv[2])))
