"""Earshot PC worker: makes the lessons the iPhone app asks for.

The phone puts a YouTube link in the queue (server/api/songs.js). Task
Scheduler starts this file once, hidden, when you sign in ("Earshot Worker",
see scripts/install-worker-task.ps1), and it stays running: once a minute it
takes each waiting song, runs the guitar and/or piano pipeline on this PC's
graphics card, uploads the lesson files to private Blob storage, and sends a
notification to the phone. (It used to be started fresh every minute instead;
a program launched that often can flash a window over a full-screen game.)

    python -m earshot.worker --forever   keep checking once a minute (what the task runs)
    python -m earshot.worker             run everything waiting, then exit
    python -m earshot.worker --push      send a test notification

Settings live outside the repo in %USERPROFILE%\\.keys\\earshot-worker.json:
    {"kv_url": "...", "kv_token": "...",            Upstash (same database as appkit)
     "blob_token": "vercel_blob_rw_...",            Blob store read-write token
     "apns_key_id": "...", "apns_team_id": "...",   push-notification key (AuthKey_<id>.p8 in .keys)
     "bundle_id": "com.billroth.earshot"}
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import httpx
import jwt
import yt_dlp

REPO = Path(__file__).resolve().parents[1]
KEYS = Path.home() / ".keys"
CFG = json.loads((KEYS / "earshot-worker.json").read_text(encoding="utf-8-sig"))
WORK = REPO / "work"
LOCK = WORK / "worker.lock"
NS = "es"
FILES = {"guitar": ["guitar.html", "video.mp4", "guitar.mp3", "guitar_compare.mp3"],
         "piano": ["piano.html", "piano.mp3", "piano_compare.mp3"]}
# The Song Guide comes with the piano lesson; it's a bonus, so a song without
# one (the guide step failed) still counts as done.
EXTRAS = {"piano": ["guide.html", "song.mp3", "guide_simple.mp3", "guide_fancier.mp3"]}
# Lesson files stay in the cloud until the song is deleted, so the website
# can open them from anywhere (the phone keeps its own copy as well).
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

WORK.mkdir(exist_ok=True)
logging.basicConfig(filename=WORK / "worker.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("earshot-worker")
logging.getLogger("httpx").setLevel(logging.WARNING)


def kv(*cmd):
    """One Redis command through the Upstash REST API."""
    r = httpx.post(CFG["kv_url"], headers={"Authorization": f"Bearer {CFG['kv_token']}"},
                   json=list(cmd), timeout=30)
    r.raise_for_status()
    body = r.json()
    if "error" in body:
        raise RuntimeError(body["error"])
    return body.get("result")


def save(song: dict) -> None:
    kv("SET", f"{NS}:song:{song['id']}", json.dumps(song))


def update(song: dict, **changes) -> None:
    song.update(changes)
    save(song)
    kv("SET", f"{NS}:worker:lastSeen", int(time.time() * 1000))
    log.info("%s %s: %s", song["id"], song.get("title") or song["videoId"], changes)


# ---------- the work itself ----------

def describe(url: str) -> tuple[str, str]:
    """Title and artist from YouTube, without downloading."""
    with yt_dlp.YoutubeDL({"quiet": True, "noplaylist": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    title = info.get("track") or info.get("title") or info["id"]
    artist = info.get("artist") or info.get("creator") or ""
    if not artist and " - " in title:
        # 'Red House Painters - Trailways' uploaded by a fan: the artist is in the title
        head, _, rest = title.partition(" - ")
        artist, title = " ".join(head.split()), rest
    artist = artist or info.get("channel") or ""
    return clean_title(title, artist.removesuffix(" - Topic")), artist.removesuffix(" - Topic")


def clean_title(title: str, artist: str) -> str:
    """'Bill Withers - Ain't No Sunshine (Official Audio)' -> 'Ain't No Sunshine'."""
    import re
    junk = r"official|audio|video|lyrics?|visuali[sz]er|hd|hq|4k|remaster(ed)?( \d{4})?|\d{4} remaster|mv"
    t = re.sub(rf"\s*[\(\[][^\)\]]*\b({junk})\b[^\)\]]*[\)\]]", "", title, flags=re.I)
    if artist and t.lower().startswith(artist.lower()):
        t = t[len(artist):].lstrip(" -–—:|")
    elif " - " in t:
        head, tail = t.split(" - ", 1)
        if artist and head.lower() in artist.lower():
            t = tail
    t = t.strip()
    # 'Tom Waits - "Grapefruit Moon"': drop quote marks wrapped around the whole title
    for open_, close in (('"', '"'), ("“", "”"), ("'", "'"), ("‘", "’")):
        if len(t) > 2 and t.startswith(open_) and t.endswith(close):
            t = t[1:-1].strip()
    return t or title


def run_pipeline(kind: str, song: dict) -> None:
    python = REPO / ".venv" / "Scripts" / "python.exe"
    args = [str(python), "-m", "earshot.pipeline", kind, song["url"], song["title"]]
    if kind == "guitar":
        args.append(song["artist"] or "")
    if kind == "piano" and song.get("sheetUrl"):
        args += ["--sheet", song["sheetUrl"]]   # the original sheet music, for the guide
    logfile = WORK / f"worker-{song['id']}-{kind}.log"
    with open(logfile, "w", encoding="utf-8") as out:
        p = subprocess.run(args, cwd=REPO, stdout=out, stderr=subprocess.STDOUT,
                           creationflags=NO_WINDOW, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if p.returncode != 0:
        tail = logfile.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
        raise RuntimeError(f"The {kind} step failed: " + " / ".join(tail))


def vercel() -> str:
    found = shutil.which("vercel") or shutil.which("vercel.cmd")
    if found:
        return found
    fallback = Path(os.environ.get("APPDATA", "")) / "npm" / "vercel.cmd"
    if fallback.exists():
        return str(fallback)
    raise RuntimeError("The Vercel command line tool isn't installed")


def upload(path: Path, pathname: str) -> None:
    p = subprocess.run([vercel(), "blob", "put", str(path), "--access", "private",
                        "--pathname", pathname, "--force",
                        "--rw-token", CFG["blob_token"]],
                       capture_output=True, text=True, creationflags=NO_WINDOW)
    if p.returncode != 0:
        raise RuntimeError(f"Upload of {path.name} failed: {(p.stderr or p.stdout).strip()[-300:]}")


def make(song: dict) -> None:
    update(song, status="working", step="Looking up the song", startedAt=int(time.time() * 1000))
    title, artist = describe(song["url"])
    update(song, title=title, artist=artist)
    warnings = []
    for kind in song["parts"]:
        update(song, step=f"Making the {kind} lesson")
        checks = WORK / song["videoId"] / f"{kind}_checks.json"
        checks.unlink(missing_ok=True)
        run_pipeline(kind, song)
        if checks.exists():   # Earshot's own checks (earshot/checks.py) found something off
            warnings += [f"{kind.capitalize()}: {w}" for w in json.loads(checks.read_text())]
    update(song, step="Sending it to your phone")
    folder = WORK / song["videoId"]
    files = []
    for kind in song["parts"]:
        extras = EXTRAS.get(kind, []) if (folder / "guide.html").exists() else []
        for name in FILES[kind] + extras:
            path = folder / name
            if not path.exists():
                if name in extras:
                    continue   # e.g. no practice recording when no main progression was found
                raise RuntimeError(f"{name} wasn't made")
            if any(f["name"] == name for f in files):
                continue   # song.mp3 can belong to both lessons
            pathname = f"songs/{song['id']}/{name}"
            upload(path, pathname)
            files.append({"name": name, "pathname": pathname, "size": path.stat().st_size})
    update(song, status="done", step="Ready", files=files, warnings=warnings, doneAt=int(time.time() * 1000))


# ---------- notifications ----------

def push(title: str, body: str, song_id: str | None = None) -> int:
    """Send a notification to every registered iPhone; returns how many took it."""
    key_id = CFG.get("apns_key_id")
    key_file = KEYS / f"AuthKey_{key_id}.p8"
    if not key_id or not key_file.exists():
        log.info("No push key yet; skipped notification %r", title)
        return 0
    token = jwt.encode({"iss": CFG["apns_team_id"], "iat": int(time.time())}, key_file.read_text(),
                       algorithm="ES256", headers={"kid": key_id})
    payload = {"aps": {"alert": {"title": title, "body": body}, "sound": "default"}}
    if song_id:
        payload["song"] = song_id
    sent = 0
    with httpx.Client(http2=True, timeout=20) as client:
        for device in kv("SMEMBERS", f"{NS}:devices") or []:
            # TestFlight and App Store builds use Apple's production push server
            r = client.post(f"https://api.push.apple.com/3/device/{device}", json=payload,
                            headers={"authorization": f"bearer {token}", "apns-topic": CFG["bundle_id"],
                                     "apns-push-type": "alert", "apns-priority": "10"})
            if r.status_code == 200:
                sent += 1
            else:
                reason = r.json().get("reason", "") if r.content else ""
                log.warning("push to %s… failed: %s %s", device[:8], r.status_code, reason)
                if reason in ("BadDeviceToken", "Unregistered", "DeviceTokenNotForTopic"):
                    kv("SREM", f"{NS}:devices", device)
    return sent


def finished_message(song: dict) -> tuple[str, str]:
    name = song.get("title") or "Your song"
    if song["status"] == "done":
        what = " and ".join(song["parts"])
        return f"{name} is ready", f"The {what} lesson{'s are' if len(song['parts']) > 1 else ' is'} ready to open."
    return f"Couldn't finish {name}", song.get("error") or "Something went wrong."


# ---------- the loop ----------

def drain() -> None:
    while True:
        kv("SET", f"{NS}:worker:lastSeen", int(time.time() * 1000))
        song_id = kv("RPOP", f"{NS}:queue")
        if not song_id:
            return
        raw = kv("GET", f"{NS}:song:{song_id}")
        if not raw:
            continue
        song = json.loads(raw)
        if song.get("status") != "queued":
            continue
        try:
            make(song)
        except Exception as e:  # report every failure to the phone
            log.error("%s failed: %s\n%s", song_id, e, traceback.format_exc())
            update(song, status="failed", step="Failed", error=str(e)[:300])
        try:
            push(*finished_message(song), song_id=song["id"])
        except Exception as e:
            log.error("notification failed: %s", e)


CHECK_EVERY = 60   # seconds between looks at the queue in --forever mode


def pid_alive(pid: int) -> bool:
    """Is a process with this id still running?"""
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x00100000, False, pid)   # SYNCHRONIZE
    if not h:
        return False
    try:
        return k32.WaitForSingleObject(h, 0) == 0x102   # WAIT_TIMEOUT: still running
    finally:
        k32.CloseHandle(h)


def take_lock() -> bool:
    """One worker at a time. A lock is stale if its owner has exited, or if it
    hasn't been refreshed for 3 hours (the owner's id was reused after a reboot)."""
    for _ in range(2):
        try:
            fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                owner = int(LOCK.read_text().strip() or 0)
                fresh = time.time() - LOCK.stat().st_mtime < 3 * 3600
            except (OSError, ValueError):
                owner, fresh = 0, False
            if owner and owner != os.getpid() and fresh and pid_alive(owner):
                return False
            LOCK.unlink(missing_ok=True)
            continue
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return True
    return False


def forever() -> None:
    log.info("worker started (pid %s), checking every %ss", os.getpid(), CHECK_EVERY)
    while True:
        try:
            os.utime(LOCK)   # keep the lock fresh so it never looks abandoned
            drain()
        except Exception as e:   # no internet yet, Upstash hiccup...: try again next time
            log.error("worker error: %s\n%s", e, traceback.format_exc())
        time.sleep(CHECK_EVERY)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true", help="send a test notification")
    ap.add_argument("--forever", action="store_true", help="keep running, checking once a minute")
    args = ap.parse_args()
    if args.push:
        print("sent to", push("Earshot test", "Notifications from your PC are working."), "device(s)")
        return
    if not take_lock():
        return
    try:
        if args.forever:
            forever()
        else:
            drain()
    except Exception as e:
        log.error("worker error: %s\n%s", e, traceback.format_exc())
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
