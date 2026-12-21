"""The song's original sheet music or tab, for the Song Guide.

Many YouTube tutorials show the arranger's sheet music or tab on screen, a
line or two at a time, and some songs come with a PDF. The guide shows that
original next to Earshot's own lesson, so you can read what the arranger
actually wrote:

- a PDF (or a link to one): its pages, as pictures.
- a video (the song's own, or a tutorial link given with the song): Earshot
  finds the lines of music on screen (five evenly spaced staff lines, or six
  for tab), keeps each new line once, in the order the video shows it, and
  stacks the lines into pages. Each line is cut from a sharp 1080p frame
  taken while that line was on screen.

    python -m earshot.source_sheet <YouTube or PDF link> <out_dir>   pages as JPEGs
"""
from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

SCAN_WIDTH = 1280         # frames are searched at 720p...
SCAN_FPS = 1              # ...once a second
PAGE_WIDTH = 1280         # pictures in the guide
MAX_PAGES = 30
LINE_CONTRAST = 0.1       # a staff line is this much darker than just above and below it
SAME_LINE = 0.8           # two snapshots of one line of music correlate at least this much


def _ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# ---------- finding music on a frame ----------

@dataclass
class Staff:
    top: int
    bottom: int
    x0: int
    x1: int
    lines: int            # 5 (notes) or 6 (tab)


def find_staves(g: np.ndarray) -> list[Staff]:
    """Staves (and tab) on a grayscale frame (0 black .. 1 white): rows of
    long thin dark lines, five or six of them evenly spaced."""
    h, w = g.shape
    up, down = np.roll(g, 2, axis=0), np.roll(g, -2, axis=0)
    thin = ((up - g) > LINE_CONTRAST) & ((down - g) > LINE_CONTRAST)
    thin[:2] = thin[-2:] = False
    lines = []          # (row, x0, x1, how much of the row is line)
    for y in np.flatnonzero(thin.sum(axis=1) > 0.25 * w):
        # notes sit on the lines and break them up, so measure how far the
        # line reaches and how much of that stretch is line
        xs = np.flatnonzero(thin[y])
        x0, x1 = int(np.percentile(xs, 1)), int(np.percentile(xs, 99)) + 1
        fill = len(xs) / (x1 - x0)
        if x1 - x0 < 0.3 * w or fill < 0.5:
            continue
        if lines and y - lines[-1][0] <= 1:          # one line, two rows thick
            if fill > lines[-1][3]:
                lines[-1] = (int(y), x0, x1, fill)
            continue
        lines.append((int(y), x0, x1, fill))
    staves, i = [], 0
    while i < len(lines):
        for n in (6, 5):
            group = lines[i:i + n]
            if len(group) < n:
                continue
            gaps = np.diff([l[0] for l in group])
            if not (3 <= gaps.min() and gaps.max() <= h / 12 and gaps.max() <= 1.25 * gaps.min()):
                continue
            x0, x1 = int(np.median([l[1] for l in group])), int(np.median([l[2] for l in group]))
            if all(min(l[2], x1) - max(l[1], x0) >= 0.8 * (x1 - x0) for l in group):
                staves.append(Staff(group[0][0], group[-1][0], x0, x1, n))
                i += n
                break
        else:
            i += 1
    return staves


@dataclass
class System:
    """One line of music on a frame: `box` (y0, y1, x0, x1) has room above
    and below for chord names, high notes and fingering; `band` (y0, y1) is
    just its staves, which is what tells two lines apart."""
    box: tuple
    band: tuple
    staves: int


def find_systems(g: np.ndarray) -> list[System]:
    """Each line of music on the frame. Staves close together (a piano's two
    hands, notes above tab) belong to one line."""
    h, w = g.shape
    staves = find_staves(g)
    if not staves:
        return []
    gaps = [b.top - a.bottom for a, b in zip(staves, staves[1:])]
    together = 1.6 * min(gaps) if gaps else 0
    groups = [[staves[0]]]
    for gap, s in zip(gaps, staves[1:]):
        if gap < together and gap < 2.5 * (s.bottom - s.top):
            groups[-1].append(s)
        else:
            groups.append([s])
    boxes = []
    for grp in groups:
        size = max(s.bottom - s.top for s in grp)
        boxes.append([grp[0].top - 1.6 * size, grp[-1].bottom + 1.0 * size,
                      min(s.x0 for s in grp) - 0.025 * w, max(s.x1 for s in grp) + 0.01 * w])
    for a, b in zip(boxes, boxes[1:]):         # neighbours split the space between them
        mid = (a[1] + b[0]) / 2
        a[1], b[0] = min(a[1], mid), max(b[0], mid)
    return [System((max(0, int(y0)), min(h, int(y1)), max(0, int(x0)), min(w, int(x1))),
                   (grp[0].top, grp[-1].bottom + 1), len(grp))
            for (y0, y1, x0, x1), grp in zip(boxes, groups)]


def _signature(g: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
    crop = Image.fromarray((g[y0:y1, x0:x1] * 255).astype(np.uint8))
    return 1 - np.asarray(crop.resize((max(8, round(48 * (x1 - x0) / max(1, y1 - y0))), 48)), np.float32) / 255


def _likeness(a: np.ndarray, b: np.ndarray) -> float:
    if abs(a.shape[1] - b.shape[1]) > 0.08 * max(a.shape[1], b.shape[1]):
        return 0.0
    if a.shape != b.shape:
        b = np.asarray(Image.fromarray(b).resize((a.shape[1], a.shape[0])))
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


# ---------- reading a video ----------

@dataclass
class Line:
    """One line of music and the moments it was on screen."""
    sig: np.ndarray                              # its staves, to recognise it again
    staves: int
    seen: list = field(default_factory=list)     # [(seconds, box, picture of the whole box)]


def _frames(video: Path, fps: float = SCAN_FPS, width: int = SCAN_WIDTH):
    """(seconds, grayscale frame) once every 1/fps seconds."""
    probe = subprocess.run([_ffmpeg(), "-i", str(video)], capture_output=True, text=True).stderr
    m = re.search(r", (\d{2,5})x(\d{2,5})", probe)
    if not m:
        return
    vw, vh = int(m.group(1)), int(m.group(2))
    h = round(width * vh / vw / 2) * 2
    p = subprocess.Popen([_ffmpeg(), "-loglevel", "error", "-i", str(video), "-vf",
                          f"fps={fps},scale={width}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         stdout=subprocess.PIPE)
    size, i = width * h, 0
    while True:
        buf = p.stdout.read(size)
        if len(buf) < size:
            break
        yield i / fps, np.frombuffer(buf, np.uint8).reshape(h, width).astype(np.float32) / 255
        i += 1
    p.wait()


def scan(video: Path) -> list[Line]:
    """The lines of music a video shows, in the order it first shows them."""
    lines: list[Line] = []
    for t, g in _frames(video):
        for s in find_systems(g):
            y0, y1, x0, x1 = s.box
            sig = _signature(g, *s.band, x0, x1)
            match = next((ln for ln in reversed(lines)
                          if ln.staves == s.staves and _likeness(ln.sig, sig) >= SAME_LINE), None)
            if match is None:
                lines.append(match := Line(sig, s.staves))
            match.seen.append((t, s.box, _signature(g, *s.box)))
    if not lines:
        return []
    # a line on screen for under three seconds is a page turn or a mistake,
    # and one with a different number of staves from the rest (one hand of a
    # piano part, say) was caught mid-turn
    usual = max({ln.staves for ln in lines}, key=lambda n: sum(len(ln.seen) for ln in lines if ln.staves == n))
    return [ln for ln in lines if len(ln.seen) >= 3 and ln.staves == usual]


def best_view(ln: Line) -> tuple[float, tuple]:
    """The moment the line looks most like it usually does (not under a title
    or caption that covered it for a while): its time and box."""
    views = ln.seen[:: max(1, len(ln.seen) // 15)]
    score = [sum(_likeness(a[2], b[2]) for b in views) for a in views]
    t, box, _ = views[int(np.argmax(score))]
    return t, box


def _download_video(video_id: str, out: Path, height: int) -> Path:
    import deno
    import yt_dlp
    found = sorted(out.parent.glob(out.name + ".*"))
    if found:
        return found[0]
    opts = {"format": f"bv*[height<={height}]/b[height<={height}]/b",
            "outtmpl": str(out) + ".%(ext)s", "noplaylist": True, "quiet": True, "no_warnings": True, "noprogress": True,
            "ffmpeg_location": _ffmpeg(), "js_runtimes": {"deno": {"path": deno.find_deno_bin()}}}
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([f"https://www.youtube.com/watch?v={video_id}"])
    return sorted(out.parent.glob(out.name + ".*"))[0]


def _frame_at(video: Path, t: float) -> Image.Image:
    png = subprocess.run([_ffmpeg(), "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
                          "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                         capture_output=True, check=True).stdout
    return Image.open(io.BytesIO(png)).convert("L")


def video_sheet(video_id: str, work: Path) -> list[Image.Image]:
    """Pages of the sheet music or tab a YouTube video shows (none if it shows none)."""
    work.mkdir(parents=True, exist_ok=True)
    lines = scan(_download_video(video_id, work / f"sheet_scan_{video_id}", 720))
    if not lines or max(len(ln.seen) for ln in lines) < 4:
        return []
    sharp = _download_video(video_id, work / f"sheet_video_{video_id}", 1080)
    crops = []
    for ln in lines:
        t, (y0, y1, x0, x1) = best_view(ln)
        frame = _frame_at(sharp, t)
        k = frame.width / SCAN_WIDTH
        crops.append(_trim(frame.crop((round(x0 * k), round(y0 * k), round(x1 * k), round(y1 * k)))))
    return stack(crops)


# ---------- PDFs ----------

def pdf_sheet(pdf: Path) -> list[Image.Image]:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(str(pdf))
    pages = []
    for i in range(min(len(doc), MAX_PAGES)):
        page = doc[i]
        pages.append(page.render(scale=PAGE_WIDTH / page.get_width()).to_pil().convert("L"))
    return pages


# ---------- pages ----------

def _trim(img: Image.Image) -> Image.Image:
    """Cut off what isn't paper at the edges (a video's black border, the top
    of a keyboard): rows and columns that are mostly dark."""
    a = np.asarray(img, np.float32) / 255
    rows, cols = a.mean(axis=1) > 0.6, a.mean(axis=0) > 0.6
    if not rows.any() or not cols.any():
        return img
    y = np.flatnonzero(rows)
    x = np.flatnonzero(cols)
    return img.crop((int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1))


def _clean(img: Image.Image) -> Image.Image:
    """Paper white and ink black: video frames come out a little gray."""
    a = np.asarray(img, np.float32)
    lo, hi = np.percentile(a, 2), np.percentile(a, 60)
    if hi - lo < 40:
        return img
    return Image.fromarray(np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8))


def stack(crops: list[Image.Image], width: int = PAGE_WIDTH, gap: int = 16) -> list[Image.Image]:
    """Lines of music, one under another, as pages about as tall as a sheet of paper."""
    width = min(width, max(c.width for c in crops))
    rows = [_clean(c.resize((width, max(1, round(c.height * width / c.width))), Image.LANCZOS)) for c in crops]
    pages, page = [], []
    for r in rows:
        if page and sum(p.height + gap for p in page) + r.height > 1.4 * width:
            pages.append(page)
            page = []
        page.append(r)
    if page:
        pages.append(page)
    out = []
    for page in pages[:MAX_PAGES]:
        sheet = Image.new("L", (width, sum(p.height for p in page) + gap * (len(page) + 1)), 255)
        y = gap
        for p in page:
            sheet.paste(p, (0, y))
            y += p.height + gap
        out.append(sheet)
    return out


# ---------- links ----------

def youtube_id(link: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([A-Za-z0-9_-]{11})", link or "")
    return m.group(1) if m else None


def _fetch_pdf(link: str, work: Path) -> Path | None:
    import httpx
    m = re.match(r"https://github\.com/([^/]+/[^/]+)/blob/(.+)", link)
    if m:                                       # a GitHub page -> the file itself
        link = f"https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}"
    r = httpx.get(link, follow_redirects=True, timeout=120)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        return None
    out = work / "sheet_source.pdf"
    out.write_bytes(r.content)
    return out


def original_sheet(out_dir: Path, song_video: str | None = None, link: str | None = None) -> dict | None:
    """The original sheet music for the guide, from `link` (a PDF or a
    tutorial video) or, without one, from the song's own video. Saves the
    pages as out_dir/sheet_*.jpg and returns {"from", "link", "pages": [jpg names]}."""
    work = out_dir.parent / "sheet_work"
    pages, source = [], None
    try:
        if link and (vid := youtube_id(link)):
            pages, source = video_sheet(vid, work), "video"
        elif link:
            work.mkdir(parents=True, exist_ok=True)
            pdf = _fetch_pdf(link, work)
            if pdf is None:
                print(f"The sheet music link isn't a PDF or a YouTube video: {link}")
                return None
            pages, source = pdf_sheet(pdf), "pdf"
        elif song_video:
            pages, source = video_sheet(song_video, work), "song video"
            link = f"https://www.youtube.com/watch?v={song_video}"
    finally:
        shutil.rmtree(work, ignore_errors=True)    # the videos are big; the pages are all we keep
    if not pages:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet_*.jpg"):
        old.unlink()
    names = []
    for i, page in enumerate(pages, 1):
        names.append(f"sheet_{i:02d}.jpg")
        page.save(out_dir / names[-1], quality=82, optimize=True)
    info = {"from": source, "link": link, "pages": names}
    (out_dir / "sheet.json").write_text(json.dumps(info, indent=1))
    print(f"Original sheet music: {len(names)} page(s) from the {source}")
    return info


def data_uris(out_dir: Path, info: dict) -> list[str]:
    """The pages, ready to sit inside guide.html (so the page works offline on the phone)."""
    return ["data:image/jpeg;base64," + base64.b64encode((out_dir / n).read_bytes()).decode()
            for n in info["pages"]]


if __name__ == "__main__":
    import sys

    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    print(original_sheet(out, link=sys.argv[1]))
