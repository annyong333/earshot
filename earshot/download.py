"""Fetch audio from a YouTube link (or any site yt-dlp supports) as a WAV file."""
from __future__ import annotations

from pathlib import Path

import deno
import imageio_ffmpeg
import yt_dlp


def fetch_audio(url: str, out_dir: Path) -> Path:
    """Download the audio track of `url` into `out_dir` and return the WAV path.

    `url` may also be a yt-dlp search such as "ytsearch1:artist song".
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(out_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
        "js_runtimes": {"deno": {"path": deno.find_deno_bin()}},
        # 44.1 kHz stereo is what the separation model expects.
        "postprocessor_args": {"extractaudio": ["-ar", "44100", "-ac", "2"]},
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if "entries" in info:  # search results
            info = info["entries"][0]
    wav = out_dir / f"{info['id']}.wav"
    print(f"Downloaded: {info.get('title')} ({info.get('duration')} s) -> {wav}")
    return wav


if __name__ == "__main__":
    import sys

    fetch_audio(sys.argv[1], Path("work"))


def fetch_video(video_id: str, out: Path, max_height: int = 480) -> Path:
    """Download a small MP4 (picture and sound) for the lesson player."""
    if out.exists():
        return out
    opts = {
        "format": f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/b[height<={max_height}][ext=mp4]/b",
        "outtmpl": str(out.with_suffix(".%(ext)s")),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
        "js_runtimes": {"deno": {"path": deno.find_deno_bin()}},
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
    return out
