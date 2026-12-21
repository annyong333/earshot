"""Add the original sheet music to a song whose guide is already made.

    python tools/add_sheet.py <song id> [<PDF or video link>]

Without a link, the song's own video is checked for sheet music or tab. The
published guide page is refreshed in place: its analysis and wording stay as
they are (nothing is remade, so it takes a minute, not half an hour), it gains
the "original sheet music" section, and the song remembers the link.

The website shows the new page straight away, and a phone that already saved
the song downloads it again the next time the app checks for songs.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import httpx

from earshot import worker
from earshot.guide import write_guide_page
from earshot.source_sheet import data_uris, original_sheet

SITE = "https://earshot-ashy-six.vercel.app/api"
TOKEN = (Path.home() / ".keys" / "earshot-app-token.txt").read_text(encoding="utf-8-sig").strip()


def published_guide(song_id: str) -> dict:
    """The data inside the song's published guide.html."""
    links = httpx.get(f"{SITE}/lesson", params={"id": song_id, "part": "guide"},
                      headers={"x-app-token": TOKEN}, timeout=60)
    links.raise_for_status()
    page = httpx.get(links.json()["page"], timeout=120).text
    m = re.search(r"^const D = (\{.*\});\r?$", page, re.M)   # pages made on Windows end lines with \r\n
    if not m:
        raise RuntimeError("Couldn't find the guide's data in its page")
    return json.loads(m.group(1))


def main(song_id: str, link: str | None = None) -> None:
    song = json.loads(worker.kv("GET", f"{worker.NS}:song:{song_id}") or "null")
    if not song or not any(f["name"] == "guide.html" for f in song.get("files", [])):
        sys.exit(f"Song {song_id} has no published guide")
    data = published_guide(song_id)
    out = worker.WORK / "sheet_added" / song_id
    out.mkdir(parents=True, exist_ok=True)
    sheet = original_sheet(out, song_video=None if link else song["videoId"], link=link)
    if not sheet:
        sys.exit("No sheet music found")
    data["sheet"] = {"from": sheet["from"], "link": sheet["link"], "pages": data_uris(out, sheet)}
    page = write_guide_page(data, out)
    pathname = next(f["pathname"] for f in song["files"] if f["name"] == "guide.html")
    worker.upload(page, pathname)
    for f in song["files"]:
        if f["name"] == "guide.html":
            f["size"] = page.stat().st_size
    song["sheetUrl"] = sheet["link"]
    song["updatedAt"] = int(time.time() * 1000)   # phones that saved the song fetch it again
    worker.save(song)
    print(f"{song['title']}: guide updated with {len(sheet['pages'])} page(s) of sheet music "
          f"({page.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
