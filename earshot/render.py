"""Draw a MusicXML score as an HTML page of sheet music, using Verovio.

With a recording and its beat times, the page also gets a play bar and a
piano keyboard: notes light up on the page and on the keys as they sound,
the page scrolls along, and tapping a note jumps there."""
from __future__ import annotations

import html as html_lib
import json
import re
from pathlib import Path

import numpy as np
import verovio


def _toolkit(musicxml: Path, page_width: int = 1300) -> verovio.toolkit:
    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": page_width, "pageHeight": 2970, "scale": 55,
                   "adjustPageHeight": True, "footer": "none", "header": "none",
                   "breaks": "auto", "pageMarginLeft": 160})
    if not tk.loadFile(str(musicxml)):
        raise RuntimeError(f"Verovio could not read {musicxml}")
    return tk


def _pages(tk: verovio.toolkit) -> list[str]:
    return [scalable(label_staff_lines(tk.renderToSVG(i + 1))) for i in range(tk.getPageCount())]


def render_svg_pages(musicxml: Path, page_width: int = 1300) -> list[str]:
    return _pages(_toolkit(musicxml, page_width))


def scalable(svg: str) -> str:
    """Give the page drawing a viewBox, so it shrinks to fit a narrow (phone)
    screen instead of being cut off at the right edge."""
    return re.sub(r'^<svg width="(\d+)px" height="(\d+)px"',
                  lambda m: f'<svg viewBox="0 0 {m[1]} {m[2]}" width="{m[1]}px" height="{m[2]}px"',
                  svg, count=1)


# Note names for each staff, listed top to bottom as Verovio draws the lines.
LINE_NAMES = {"E050": "FDBGE",   # treble clef: lines E G B D F from the bottom
              "E062": "AFDBG"}   # bass clef:   lines G B D F A from the bottom

_STAFF_START = re.compile(
    r'(<g id="[^"]+" class="staff">\s*)'
    r'((?:<path d="M-?\d+ \d+ L\d+ \d+" stroke-width="\d+" />\s*){5})'
    r'(?=<g id="[^"]+" class="clef">\s*<use xlink:href="#(E050|E062)-[^"]*" '
    r'transform="translate\((\d+),)')


def label_staff_lines(svg: str) -> str:
    """Write the note name of each staff line in small, light letters in the
    left margin at the start of every row, as a quiet reading aid."""
    def add_labels(m: re.Match) -> str:
        clef, clef_x = m.group(3), int(m.group(4))
        if clef_x > 400:  # a clef change in the middle of a row, not a row start
            return m.group(0)
        coords = re.findall(r'M(-?\d+) (\d+) L', m.group(2))
        x0 = int(coords[0][0])
        parts = [f'<text x="{x0 - 300}" y="{int(y) + 55}" font-size="160" '
                 f'fill="#60a5fa" text-anchor="end" '
                 f'font-family="system-ui, sans-serif">{name}</text>'
                 for (_, y), name in zip(coords, LINE_NAMES[clef])]
        return m.group(1) + m.group(2) + "".join(parts)

    return _STAFF_START.sub(add_labels, svg)


def note_times(tk: verovio.toolkit, beats: np.ndarray, first: int) -> dict[str, list]:
    """{note id on the page: [start s, end s, MIDI pitch]} in the recording's time.

    Verovio counts in quarter notes from the start of the score; the recording
    follows the real performance's beats (the same mapping the MP3 is made with)."""
    from earshot.notation import beats_to_time

    on: dict[str, float] = {}
    out: dict[str, list] = {}
    for event in tk.renderToTimemap():
        t = round(beats_to_time(event["qstamp"] + first, beats), 3)
        for nid in event.get("off", []):
            if nid in on:
                pitch = tk.getMIDIValuesForElement(nid).get("pitch")
                if pitch:
                    out[nid] = [on.pop(nid), t, int(pitch)]
        for nid in event.get("on", []):
            on[nid] = t
    return out


def render_html(musicxml: Path, out: Path, title: str,
                timing: tuple[np.ndarray, int] | None = None, audio: str | None = None,
                note: str | None = None, compare: str | None = None) -> Path:
    """`note`: a short remark shown above the music (e.g. where the notes came from).
    `compare`: a stereo file with the recording in the left ear and Earshot's
    version in the right, offered by the Compare button."""
    tk = _toolkit(musicxml)
    pages = _pages(tk)
    body = "\n".join(f'<div class="page">{svg}</div>' for svg in pages)
    if note:
        body = f'<p class="source-note">{html_lib.escape(note)}</p>\n' + body
    player = ""
    if timing is not None and audio:
        notes = note_times(tk, *timing)
        player = PLAYER.replace("__AUDIO__", html_lib.escape(audio)).replace(
            "__COMPARE__", html_lib.escape(compare or "")).replace(
            "__NOTES__", json.dumps(notes, separators=(",", ":"))).replace("__MIXER__", EAR_MIXER_JS)
    out.write_text(f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{html_lib.escape(title)}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body {{ margin: 0; font-family: system-ui; }}
  .page {{ background: #fff; max-width: 1000px; margin: 0 auto 16px; padding: 16px; border-radius: 8px;
           box-shadow: 0 1px 4px rgba(0,0,0,.15); }}
  .page > svg {{ width: 100%; height: auto; }}
  .source-note {{ max-width: 1000px; margin: 12px auto; padding: 10px 16px; box-sizing: border-box;
           background: #fff7ed; color: #9a3412; border-radius: 8px; font-size: 14px; }}
</style></head><body>{body}{player}</body></html>""", encoding="utf-8")
    return out


EAR_MIXER_JS = r""" 
// Two ear volumes for the compare track: the recording (left) and Earshot
// (right). Uses Web Audio to split the two channels. Only on the website: a
// page opened from a file (the iPhone app's saved copy) can't pass its sound
// through Web Audio without going silent, so there the plain track plays.
function earMixer(media, box, leftName, rightName) {
  const usable = /^https?:$/.test(location.protocol) || location.protocol === "blob:";
  const saved = (k) => { try { const v = localStorage.getItem(k); return v === null ? 1 : +v; } catch (e) { return 1; } };
  const vols = { l: saved("earshot-vol-l"), r: saved("earshot-vol-r") };
  let graph = null, active = false;
  function build() {
    if (graph !== null) return graph;
    graph = false;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx || !usable) return graph;
      // keep playing with the iPhone's silent switch on (Safari 17+)
      if (navigator.audioSession) navigator.audioSession.type = "playback";
      const ctx = new Ctx();
      const src = ctx.createMediaElementSource(media);
      const split = ctx.createChannelSplitter(2), merge = ctx.createChannelMerger(2);
      const l = ctx.createGain(), r = ctx.createGain();
      src.connect(split); split.connect(l, 0); split.connect(r, 1);
      l.connect(merge, 0, 0); r.connect(merge, 0, 1); merge.connect(ctx.destination);
      graph = { ctx, l, r };
    } catch (e) { graph = false; }
    return graph;
  }
  function apply() {
    if (!graph) return;
    graph.l.gain.value = active ? vols.l : 1;
    graph.r.gain.value = active ? vols.r : 1;
  }
  box.innerHTML = "";
  for (const [side, name] of [["l", leftName], ["r", rightName]]) {
    const label = document.createElement("label");
    label.className = "ear";
    const input = document.createElement("input");
    Object.assign(input, { type: "range", min: 0, max: 1, step: 0.05, value: vols[side] });
    input.setAttribute("aria-label", `${side === "l" ? "Left" : "Right"} ear volume: ${name}`);
    input.addEventListener("input", () => {
      vols[side] = +input.value;
      try { localStorage.setItem(`earshot-vol-${side}`, input.value); } catch (e) {}
      apply();
    });
    label.append(`${side === "l" ? "L" : "R"} · ${name}`, input);
    box.append(label);
  }
  return {
    // call before giving the media element a new file
    prepare(url) { if (usable && /^https?:/i.test(url)) media.crossOrigin = "anonymous"; },
    on() {
      active = true;
      const g = build();
      if (g && g.ctx.state === "suspended") g.ctx.resume();
      box.hidden = !g;
      apply();
      return !!g;
    },
    off() { active = false; box.hidden = true; apply(); },
  };
}
"""


# The play bar and keyboard. Right hand orange, left hand blue, on the page
# and on the keys alike.
PLAYER = r"""
<div id="earshot-player">
  <div id="keys"></div>
  <div id="bar">
    <button id="play" aria-label="Play">&#9654;</button>
    <span id="clock">0:00</span>
    <input id="seek" type="range" min="0" max="1" step="0.01" value="0" aria-label="Position">
    <select id="speed" aria-label="Speed">
      <option value="0.5">0.5&times;</option><option value="0.75">0.75&times;</option>
      <option value="1" selected>1&times;</option>
    </select>
    <button id="compare" aria-pressed="false" hidden
            title="Left ear: the recording. Right ear: Earshot. Best with headphones.">Compare</button>
  </div>
  <div id="compare-hint" hidden>&#127911; Left ear: the recording &nbsp;&middot;&nbsp; Right ear: Earshot</div>
  <div id="ears" class="ears" hidden></div>
  <audio id="audio" src="__AUDIO__" preload="auto"></audio>
</div>
<style>
  :root { --rh: #f97316; --lh: #2563eb; }
  body { padding-bottom: 150px; }
  g.note { cursor: pointer; }
  g.note.rh, g.note.rh * { fill: var(--rh); stroke: var(--rh); }
  g.note.lh, g.note.lh * { fill: var(--lh); stroke: var(--lh); }
  #earshot-player { position: fixed; left: 0; right: 0; bottom: 0; z-index: 10;
    background: #f8fafc; border-top: 1px solid #cbd5e1; box-shadow: 0 -2px 8px rgba(0,0,0,.08); }
  #keys { position: relative; height: 80px; margin: 6px 8px 0; }
  .key { position: absolute; top: 0; box-sizing: border-box; border: 1px solid #94a3b8;
         border-radius: 0 0 4px 4px; transition: background .05s; }
  .key.white { height: 100%; background: #fff; z-index: 1; }
  .key.black { height: 60%; background: #1e293b; z-index: 2; border-color: #0f172a; }
  .key.rh { background: var(--rh); } .key.lh { background: var(--lh); }
  .key .c { position: absolute; bottom: 3px; width: 100%; text-align: center; font-size: 9px; color: #94a3b8; }
  #bar { display: flex; align-items: center; gap: 10px; padding: 8px 12px 10px; }
  #play { width: 44px; height: 44px; border-radius: 50%; border: 0; background: #0f172a; color: #fff;
          font-size: 18px; cursor: pointer; flex: none; }
  #clock { font-variant-numeric: tabular-nums; font-size: 13px; color: #475569; min-width: 36px; }
  #seek { flex: 1; min-width: 0; }
  #speed { font-size: 14px; }
  #compare { font: inherit; font-size: 14px; border: 1px solid #cbd5e1; border-radius: 999px;
             padding: 6px 12px; background: #fff; color: #0f172a; cursor: pointer; flex: none; }
  #compare[aria-pressed=true] { background: #0f172a; color: #fff; border-color: #0f172a; }
  #compare-hint { font-size: 12px; color: #475569; text-align: center; margin: -4px 0 8px; }
  .ears { display: flex; justify-content: center; gap: 16px; flex-wrap: wrap; padding: 0 12px 10px;
          font-size: 12px; color: #475569; }
  .ears label { display: flex; align-items: center; gap: 6px; }
  .ears input { width: 110px; }
  [hidden] { display: none !important; }
</style>
<script>
__MIXER__
(() => {
  const NOTES = __NOTES__;              // id -> [start s, end s, MIDI pitch]
  const audio = document.getElementById("audio");
  const play = document.getElementById("play");
  const seek = document.getElementById("seek");
  const clock = document.getElementById("clock");

  // Compare: switch to the stereo file with the recording in the left ear and
  // Earshot in the right, keeping the place, speed and play/pause.
  const NORMAL = audio.getAttribute("src");
  const COMPARE = "__COMPARE__";
  const compareBtn = document.getElementById("compare");
  compareBtn.hidden = !COMPARE;
  const ears = earMixer(audio, document.getElementById("ears"), "recording", "Earshot");
  compareBtn.addEventListener("click", () => {
    const on = compareBtn.getAttribute("aria-pressed") !== "true";
    ears.prepare(on ? COMPARE : NORMAL);
    const t = audio.currentTime, playing = !audio.paused, rate = audio.playbackRate;
    audio.addEventListener("loadedmetadata", () => {
      audio.currentTime = t; audio.playbackRate = rate;
      if (playing) audio.play();
    }, { once: true });
    audio.src = on ? COMPARE : NORMAL;
    compareBtn.setAttribute("aria-pressed", String(on));
    // with the volume sliders showing, they say which ear is which
    const sliders = on && ears.on();
    if (!on) ears.off();
    document.getElementById("compare-hint").hidden = !on || sliders;
  });

  // Each note: its element on the page and which hand (top staff = right hand).
  const notes = [];
  for (const [id, [on, off, pitch]] of Object.entries(NOTES)) {
    const el = document.getElementById(id);
    if (!el) continue;
    const staff = el.closest("g.staff");
    const staves = staff ? [...staff.parentNode.children].filter(c => c.classList.contains("staff")) : [];
    notes.push({ id, on, off, pitch, el, hand: staves.indexOf(staff) > 0 ? "lh" : "rh" });
  }
  notes.sort((a, b) => a.on - b.on);

  // A key lets go a moment before the same key is struck again, so every
  // re-strike shows as a fresh press instead of the key just staying lit.
  const RELEASE = 0.08;
  const lastOn = {};
  for (let i = notes.length - 1; i >= 0; i--) {
    const n = notes[i], next = lastOn[n.pitch];
    n.up = next !== undefined && next < n.off + 0.01
      ? Math.max(n.on + 0.04, Math.min(n.off, next - RELEASE)) : n.off;
    lastOn[n.pitch] = n.on;
  }

  // A hand holds at most 5 keys. Notes written long (held under the pedal)
  // give way to the newest ones that hand plays, and when one staff has a
  // chord too big for one hand, the other hand takes the inner notes if it
  // has a finger free. Returns note -> the hand pressing its key.
  const outer = (hand, a, b) => hand === "rh" ? b.pitch - a.pitch : a.pitch - b.pitch;
  function pick(hand, list, limit) {
    const taken = [], rest = [], seen = new Set();
    for (const n of list) {
      if (seen.has(n.pitch)) continue;
      (seen.size < limit ? taken : rest).push(n);
      seen.add(n.pitch);
    }
    return [taken, rest];
  }
  function held(t) {
    const own = { rh: [], lh: [] };
    for (const n of notes) {
      if (n.on > t) break;
      if (t < n.up) own[n.hand].push(n);
    }
    const spill = {};
    for (const hand of ["rh", "lh"]) {
      own[hand].sort((a, b) => b.on - a.on || outer(hand, a, b));
      spill[hand] = pick(hand, own[hand], 5)[1];
    }
    const down = new Map();
    for (const [hand, other] of [["rh", "lh"], ["lh", "rh"]]) {
      // the other hand's spill-over competes for free fingers; newest wins,
      // and a hand's own notes go first among notes struck together
      const list = [...own[hand], ...spill[other]];
      list.sort((a, b) => b.on - a.on || (b.hand === hand) - (a.hand === hand) || outer(hand, a, b));
      for (const n of pick(hand, list, 5)[0]) if (!down.has(n)) down.set(n, hand);
    }
    return down;
  }

  // Keyboard covering the song's range, whole octaves C to B.
  const pitches = notes.map(n => n.pitch);
  const lo = Math.floor(Math.min(...pitches, 60) / 12) * 12;
  const hi = Math.ceil((Math.max(...pitches, 71) + 1) / 12) * 12 - 1;
  const BLACK = new Set([1, 3, 6, 8, 10]);
  const whites = [];
  for (let p = lo; p <= hi; p++) if (!BLACK.has(p % 12)) whites.push(p);
  const keysEl = document.getElementById("keys");
  const keyEl = {};
  const w = 100 / whites.length;
  for (let p = lo; p <= hi; p++) {
    const k = document.createElement("div");
    if (BLACK.has(p % 12)) {
      const left = whites.indexOf(p - 1);
      k.className = "key black";
      k.style.left = `calc(${(left + 1) * w}% - ${w * 0.3}%)`;
      k.style.width = `${w * 0.6}%`;
    } else {
      k.className = "key white";
      k.style.left = `${whites.indexOf(p) * w}%`;
      k.style.width = `${w}%`;
      if (p % 12 === 0) k.innerHTML = `<span class="c">C${p / 12 - 1}</span>`;
    }
    keysEl.appendChild(k);
    keyEl[p] = k;
  }

  const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  let lit = new Map();     // note -> hand, for notes whose keys are down now
  let lastFollow = null;

  function follow(el) {
    // keep the music being played in view, a little above the middle
    const r = el.getBoundingClientRect();
    const bottom = window.innerHeight - document.getElementById("earshot-player").offsetHeight;
    if (r.top < 60 || r.bottom > bottom - 40) {
      window.scrollBy({ top: r.top - bottom * 0.3, behavior: "smooth" });
    }
  }

  function update() {
    const t = audio.currentTime;
    const now = held(t);
    for (const n of lit.keys()) if (!now.has(n)) n.el.classList.remove(n.hand);
    for (const n of now.keys()) if (!lit.has(n)) n.el.classList.add(n.hand);
    lit = now;
    const down = {};
    for (const [n, hand] of now) down[n.pitch] = down[n.pitch] === "rh" ? "rh" : hand;
    for (const [p, k] of Object.entries(keyEl)) {
      k.classList.toggle("rh", down[p] === "rh");
      k.classList.toggle("lh", down[p] === "lh");
    }
    let first = null;
    for (const n of now.keys()) if (!first || n.on > first.on) first = n;   // newest note
    if (first && !audio.paused && first !== lastFollow) { follow(first.el); lastFollow = first; }
    clock.textContent = fmt(t);
    if (!seek.matches(":active")) seek.value = t;
  }

  function loop() { update(); if (!audio.paused) requestAnimationFrame(loop); }

  audio.addEventListener("loadedmetadata", () => { seek.max = audio.duration; });
  audio.addEventListener("play", () => { play.innerHTML = "&#10074;&#10074;"; play.ariaLabel = "Pause"; loop(); });
  audio.addEventListener("pause", () => { play.innerHTML = "&#9654;"; play.ariaLabel = "Play"; update(); });
  audio.addEventListener("seeked", update);
  play.addEventListener("click", () => audio.paused ? audio.play() : audio.pause());
  seek.addEventListener("input", () => { audio.currentTime = Number(seek.value); });
  document.getElementById("speed").addEventListener("change", e => { audio.playbackRate = Number(e.target.value); });
  document.addEventListener("keydown", e => {
    if (e.code === "Space" && e.target === document.body) { e.preventDefault(); play.click(); }
  });

  // tap a note to play from there
  const byId = new Map(notes.map(n => [n.id, n]));
  document.addEventListener("click", e => {
    const g = e.target.closest && e.target.closest("g.note");
    const n = g && byId.get(g.id);
    if (n) { audio.currentTime = Math.max(0, n.on - 0.05); if (audio.paused) update(); }
  });
})();
</script>
"""
