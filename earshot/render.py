"""Draw a MusicXML score as an HTML page of sheet music, using Verovio."""
from __future__ import annotations

import html as html_lib
import re
from pathlib import Path

import verovio


def render_svg_pages(musicxml: Path, page_width: int = 1300) -> list[str]:
    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": page_width, "pageHeight": 2970, "scale": 55,
                   "adjustPageHeight": True, "footer": "none", "header": "none",
                   "breaks": "auto", "pageMarginLeft": 270})
    if not tk.loadFile(str(musicxml)):
        raise RuntimeError(f"Verovio could not read {musicxml}")
    return [label_staff_lines(tk.renderToSVG(i + 1)) for i in range(tk.getPageCount())]


# Note names for each staff, listed top to bottom as Verovio draws the lines.
LINE_NAMES = {"E050": "FDBGE",   # treble clef: lines E G B D F from the bottom
              "E062": "AFDBG"}   # bass clef:   lines G B D F A from the bottom
SPACE_NAMES = {"E050": "ECAF",   # treble spaces F A C E from the bottom
               "E062": "GECA"}   # bass spaces   A C E G from the bottom

_STAFF_START = re.compile(
    r'(<g id="[^"]+" class="staff">\s*)'
    r'((?:<path d="M-?\d+ \d+ L\d+ \d+" stroke-width="\d+" />\s*){5})'
    r'(?=<g id="[^"]+" class="clef">\s*<use xlink:href="#(E050|E062)-[^"]*" '
    r'transform="translate\((\d+),)')


def label_staff_lines(svg: str) -> str:
    """Write the note name of every line (bold blue) and space (small gray) in
    the left margin at the start of each row, to help with reading the music.

    Staff lines are too close together for readable letters in one column, so
    line names alternate between two columns (like rungs of a ladder), with a
    faint guide line from each outer letter to its staff line."""
    font = 'font-family="system-ui, sans-serif" text-anchor="end"'

    def add_labels(m: re.Match) -> str:
        clef, clef_x = m.group(3), int(m.group(4))
        if clef_x > 400:  # a clef change in the middle of a row, not a row start
            return m.group(0)
        coords = re.findall(r'M(-?\d+) (\d+) L', m.group(2))
        x0 = int(coords[0][0])
        ys = [int(y) for _, y in coords]
        inner, outer = x0 - 230, x0 - 520
        parts = []
        for i, (y, name) in enumerate(zip(ys, LINE_NAMES[clef])):
            x = inner if i % 2 == 0 else outer
            if x == outer:
                parts.append(f'<path d="M{outer + 30} {y} L{x0 - 170} {y}" '
                             f'stroke="#93c5fd" stroke-width="10" />')
            parts.append(f'<text x="{x}" y="{y + 105}" font-size="300" '
                         f'font-weight="700" fill="#1d4ed8" {font}>{name}</text>')
        for (a, b), name in zip(zip(ys, ys[1:]), SPACE_NAMES[clef]):
            parts.append(f'<text x="{x0 - 860}" y="{(a + b) // 2 + 55}" '
                         f'font-size="160" fill="#9ca3af" {font}>{name}</text>')
        return m.group(1) + m.group(2) + "".join(parts)

    return _STAFF_START.sub(add_labels, svg)


def render_html(musicxml: Path, out: Path, title: str) -> Path:
    pages = render_svg_pages(musicxml)
    body = "\n".join(f'<div class="page">{svg}</div>' for svg in pages)
    out.write_text(f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{html_lib.escape(title)}</title>
<style>
  body {{ margin: 0; font-family: system-ui; }}
  .page {{ background: #fff; max-width: 1000px; margin: 0 auto 16px; padding: 16px; border-radius: 8px;
           box-shadow: 0 1px 4px rgba(0,0,0,.15); }}
  .page svg {{ width: 100%; height: auto; }}
</style></head><body>{body}</body></html>""", encoding="utf-8")
    return out
