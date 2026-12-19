"""Build the guitar lesson player: video, chord card, live fretboard and
scrolling tab, all following the music as it plays."""
from __future__ import annotations

import html as html_lib
import json
from pathlib import Path

from earshot.chords import Chord
from earshot.fretting import Fretting, TabNote, string_letters
from earshot.render import EAR_MIXER_JS
from earshot.tips import lesson_tips

TUNING_NAMES = {0: "Standard", -1: "E♭ (half step down)", -2: "D (whole step down)"}
STEPS_DOWN = {0: "", -1: ", a half step down", -2: ", a whole step down"}


def tuning_text(f: Fretting) -> str:
    if f.tuning == "standard":
        return TUNING_NAMES.get(f.tuning_shift, f"{f.tuning_shift:+d} semitones")
    letters = " ".join(string_letters(f.tuning, f.tuning_shift))
    down = STEPS_DOWN.get(f.tuning_shift, f", {f.tuning_shift:+d} semitones")
    return f"{f.tuning[0].upper()}{f.tuning[1:]}{down} ({letters})"


def string_names(f: Fretting) -> list[str]:
    """Names for strings 1 (top line of the tab) to 6."""
    if f.tuning == "standard":
        return ["e", "B", "G", "D", "A", "E"]
    return string_letters(f.tuning, f.tuning_shift)[::-1]


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _marks(n: TabNote) -> str:
    """Technique marks drawn with a tab number: h, p, / or \\, then a bend
    (b¼ quarter step, b½ half step, b1 whole step) and ~ for vibrato.
    n.bend is in semitones; a step is two semitones."""
    bend = "" if not n.bend else {0.5: "b¼", 1: "b½"}.get(n.bend, f"b{n.bend / 2:g}")
    return n.technique + bend + ("~" if n.vibrato else "")


def build_player(out: Path, title: str, artist: str, video: str, fretting: Fretting,
                 chords: list[Chord], beats: list[float], downbeats: list[float],
                 video_offset: float = 0.0, compare: str | None = None,
                 earshot: str | None = None) -> Path:
    """`earshot`: Earshot's version on its own (the notes played back, no
    song). `compare`: a stereo file with the isolated guitar in the left ear
    and Earshot's version in the right. The Hear buttons switch between the
    song (the video's own sound) and these."""
    capo, shift = fretting.capo, fretting.tuning_shift
    data = {
        "title": title, "artist": artist, "video": video, "compare": compare or "", "earshot": earshot or "",
        "offset": round(video_offset, 3),   # seconds the video's sound runs late
        "capo": capo,
        "capoText": f"{_ordinal(capo)} fret" if capo else "None",
        "tuning": tuning_text(fretting),
        "strings": string_names(fretting),
        "notes": [[round(n.start, 3), round(n.end, 3), n.string, n.fret, n.finger, _marks(n)]
                  for n in sorted(fretting.notes, key=lambda n: (n.start, -n.string))],
        "chords": [[round(c.start, 3), round(c.end, 3), c.name(capo + shift), c.name(), head, tip]
                   for c, (head, tip) in zip(chords, lesson_tips(
                       chords, fretting.notes, capo + shift,
                       None if fretting.tuning == "standard" else string_names(fretting)))],
        "downbeats": [round(b, 3) for b in downbeats],
    }
    page = TEMPLATE.replace("__TITLE__", html_lib.escape(f"{title} — guitar"))
    page = page.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    page = page.replace("__MIXER__", EAR_MIXER_JS)
    out.write_text(page, encoding="utf-8")
    return out


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #15171a; --panel: #1d2024; --line: #3a3f46; --text: #e9e6df; --muted: #9aa0a8;
    --accent: #f0a640; --accent-ink: #1b1306; --card: #f3eee4; --card-ink: #22201c;
    --card-muted: #6f6a60; --shape: #b23a2c; --dot: #6fd3c1;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 15px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
  .top { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr); }
  .video-wrap { position: relative; background: #000; aspect-ratio: 16 / 9; }
  video { width: 100%; height: 100%; display: block; object-fit: contain; }
  .badge { position: absolute; left: 12px; bottom: 10px; font-size: 12px; color: #ddd;
           background: rgba(0,0,0,.55); padding: 3px 8px; border-radius: 4px; }
  .card { background: var(--card); color: var(--card-ink); padding: 22px 28px; }
  .card h1 { font: italic 34px/1.1 Georgia, "Times New Roman", serif; margin: 0; }
  .artist { color: var(--card-muted); font-size: 13px; margin-top: 4px; letter-spacing: .04em;
            text-transform: uppercase; }
  .facts { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
           border-top: 1px solid #d8d1c3; margin-top: 16px; padding-top: 14px; }
  .facts label { display: block; font-size: 11px; letter-spacing: .1em; color: var(--card-muted); }
  .facts .big { font-size: 30px; font-weight: 600; line-height: 1.15; }
  .facts .shape { color: var(--shape); font-size: 40px; }
  .facts .small { font-size: 17px; font-weight: 600; padding-top: 10px; }
  .tip { border-top: 1px solid #d8d1c3; margin-top: 14px; padding-top: 12px; font-size: 16px; }
  .tip h2 { font: 26px/1.15 Georgia, "Times New Roman", serif; margin: 0 0 6px; }
  .legend { margin-top: 10px; font: 11px ui-monospace, Consolas, monospace; color: var(--card-muted);
            letter-spacing: .05em; }
  canvas { display: block; width: 100%; }
  #neck { height: 150px; background: var(--panel); }
  #tab { height: 220px; background: var(--bg); cursor: pointer; }
  .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
              padding: 10px 16px; background: var(--panel); border-top: 1px solid var(--line); }
  button { background: #2a2e34; color: var(--text); border: 1px solid var(--line);
           border-radius: 6px; padding: 6px 12px; font: inherit; cursor: pointer; }
  button.on { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
  #play { min-width: 76px; font-weight: 600; }
  #time { font: 13px ui-monospace, Consolas, monospace; color: var(--muted); margin-left: auto; }
  .speed-label { color: var(--muted); font-size: 13px; }
  .controls { position: sticky; bottom: 0; z-index: 2; }
  .views { display: inline-flex; gap: 0; }
  .views button { border-radius: 0; }
  .views button:first-child { border-radius: 6px 0 0 6px; }
  .views button:last-child { border-radius: 0 6px 6px 0; }
  .sheet-only { display: none; }
  body.full .sheet-only { display: inline-flex; align-items: center; gap: 8px; }
  body.full .play-only, body.full #neck, body.full #tab { display: none; }
  #sheet { display: none; background: #fbf8f1; color: #22201c; padding: 18px 16px 28px; }
  body.full #sheet { display: block; }
  #sheet header h2 { font: italic 28px/1.1 Georgia, "Times New Roman", serif; margin: 0; }
  #sheet header p { margin: 4px 0 14px; color: #6f6a60; font-size: 13px; }
  #sheet svg { display: block; width: 100%; height: auto; margin-bottom: 6px; overflow: visible; }
  #sheet .bar { fill: transparent; cursor: pointer; }
  #sheet .bar:hover { fill: rgba(0, 0, 0, .04); }
  #sheet .bar.now { fill: rgba(240, 166, 64, .22); }
  label.follow { color: var(--muted); font-size: 13px; }
  .hear { display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .ears { display: inline-flex; gap: 12px; flex-wrap: wrap; color: var(--muted); font-size: 13px; }
  .ears label { display: inline-flex; align-items: center; gap: 6px; }
  .ears input { width: 100px; }
  [hidden] { display: none !important; }
  @media print {
    body { background: #fff; }
    .top, .controls, #neck, #tab { display: none !important; }
    #sheet { display: block !important; background: #fff; padding: 0; }
    #sheet .bar.now { fill: transparent; }
    #sheet svg { break-inside: avoid; }
  }
  @media (max-width: 760px) {
    .top { grid-template-columns: 1fr; }
    .card { padding: 16px; }
    .card h1 { font-size: 26px; }
    .facts .big { font-size: 22px; } .facts .shape { font-size: 28px; }
    #neck { height: 120px; } #tab { height: 180px; }
  }
</style></head>
<body>
<div class="top">
  <div class="video-wrap">
    <video id="video" playsinline preload="auto"></video>
    <div class="badge">Audio transcription · fingering inferred</div>
  </div>
  <div class="card">
    <h1 id="title"></h1>
    <div class="artist" id="artist"></div>
    <div class="facts">
      <div><label>SHAPE</label><div class="big shape" id="shape">–</div></div>
      <div><label>SOUNDS</label><div class="big" id="sounds">–</div></div>
      <div><label>NEXT</label><div class="big" id="next">–</div></div>
      <div><label>CAPO</label><div class="small" id="capo"></div></div>
    </div>
    <div class="tip"><h2 id="heading"></h2><div id="tip"></div></div>
    <div class="legend">0 OPEN &nbsp;·&nbsp; h HAMMER-ON &nbsp;·&nbsp; p PULL-OFF &nbsp;·&nbsp; / SLIDE &nbsp;·&nbsp; b BEND &nbsp;·&nbsp; ~ VIBRATO<br>FINGERS 1–4 &nbsp;·&nbsp; TAB FRETS COUNT FROM THE CAPO</div>
  </div>
</div>
<canvas id="neck"></canvas>
<canvas id="tab"></canvas>
<div id="sheet"></div>
<div class="controls">
  <span class="views"><button id="viewPlay" class="on">Play along</button><button id="viewFull">Full tab</button></span>
  <button id="play">▶ Play</button>
  <button id="back">⟲ 5 s</button>
  <span class="speed-label">Speed</span>
  <button data-rate="0.5">50%</button><button data-rate="0.75">75%</button><button data-rate="1" class="on">100%</button>
  <span id="hear" class="hear" hidden><span class="speed-label">Hear</span>
    <button data-hear="song" class="on" title="The recording">Song</button><button data-hear="earshot" title="Only Earshot's notes, played back">Earshot only</button><button data-hear="compare" title="Left ear: the isolated guitar. Right ear: Earshot. Best with headphones.">Compare</button></span>
  <span id="ears" class="ears" hidden></span>
  <span class="play-only"><span class="speed-label">Zoom</span> <button id="zoomOut">−</button> <button id="zoomIn">+</button></span>
  <span class="sheet-only"><label class="follow"><input type="checkbox" id="follow" checked> Follow along</label>
    <button id="print">Print</button><button id="download">Download .txt</button></span>
  <span id="time">0:00 / 0:00</span>
</div>
<script>
const D = __DATA__;
const video = document.getElementById("video");
video.src = D.video;
document.getElementById("title").textContent = D.title;
document.getElementById("artist").textContent = D.artist;
document.getElementById("capo").textContent = D.capoText + (D.tuning !== "Standard" ? " · " + D.tuning : "");

const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const C = { line: css("--line"), text: css("--text"), muted: css("--muted"), accent: css("--accent"),
            ink: css("--accent-ink"), dot: css("--dot"), panel: css("--panel"), bg: css("--bg") };
const STRING_NAMES = D.strings;   // string 1 (top) .. 6

function setupCanvas(cv) {
  const r = cv.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: r.width, h: r.height };
}

// ---------- chord card ----------
function chordAt(t) {
  let lo = 0, hi = D.chords.length - 1, ans = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (D.chords[m][0] <= t) { ans = m; lo = m + 1; } else hi = m - 1; }
  return ans;
}
let lastChord = -2;
function updateCard(t) {
  const i = chordAt(t);
  if (i === lastChord) return; lastChord = i;
  const cur = i >= 0 && t < D.chords[i][1] + 1.5 ? D.chords[i] : null;
  const nxt = D.chords[i + 1];
  document.getElementById("shape").textContent = cur ? cur[2] : "–";
  document.getElementById("sounds").textContent = cur ? cur[3] : "–";
  document.getElementById("next").textContent = nxt ? nxt[2] : "–";
  document.getElementById("heading").textContent = cur ? cur[4] : (D.capo ? `Capo on the ${D.capoText}` : "Ready");
  document.getElementById("tip").textContent = cur
    ? cur[5] + (D.capo && cur[2] !== cur[3] ? ` With the capo it sounds as ${cur[3]}.` : "")
    : (D.capo ? `Put a capo on the ${D.capoText}. Press play to start.` : "Press play to start.");
}

// ---------- fretboard ----------
const FRETS = 15;
function drawNeck(t) {
  const { ctx, w, h } = setupCanvas(document.getElementById("neck"));
  const left = 34, right = w - 12, top = 14, bottom = h - 26;
  const fx = f => left + (right - left) * (1 - Math.pow(2, -f / 12)) / (1 - Math.pow(2, -FRETS / 12));
  const sy = s => top + (bottom - top) * (s - 1) / 5;
  ctx.fillStyle = C.panel; ctx.fillRect(0, 0, w, h);
  // inlay dots
  ctx.fillStyle = "#2c3036";
  for (const f of [3, 5, 7, 9, 15]) { ctx.beginPath(); ctx.arc((fx(f - 1) + fx(f)) / 2, (top + bottom) / 2, 5, 0, 7); ctx.fill(); }
  for (const y of [sy(2) + (sy(3) - sy(2)) / 2, sy(4) + (sy(5) - sy(4)) / 2]) {
    ctx.beginPath(); ctx.arc((fx(11) + fx(12)) / 2, y, 5, 0, 7); ctx.fill(); }
  // frets and numbers
  ctx.font = "11px ui-monospace, Consolas, monospace"; ctx.textAlign = "center";
  for (let f = 0; f <= FRETS; f++) {
    ctx.strokeStyle = f === 0 ? "#c9c4b8" : C.line; ctx.lineWidth = f === 0 ? 4 : 1.5;
    ctx.beginPath(); ctx.moveTo(fx(f), top - 4); ctx.lineTo(fx(f), bottom + 4); ctx.stroke();
    if (f > 0) { ctx.fillStyle = C.muted; ctx.fillText(f, (fx(f - 1) + fx(f)) / 2, h - 8); }
  }
  // strings
  for (let s = 1; s <= 6; s++) {
    ctx.strokeStyle = "#8a8f96"; ctx.lineWidth = 0.6 + s * 0.25;
    ctx.beginPath(); ctx.moveTo(fx(0), sy(s)); ctx.lineTo(right, sy(s)); ctx.stroke();
    ctx.fillStyle = C.muted; ctx.textAlign = "right"; ctx.fillText(STRING_NAMES[s - 1], left - 10, sy(s) + 4);
  }
  // capo
  if (D.capo) {
    const x = (fx(D.capo - 1) + fx(D.capo)) / 2 + (fx(D.capo) - fx(D.capo - 1)) * 0.25;
    ctx.fillStyle = "#5a5f66"; ctx.fillRect(x - 5, top - 8, 10, bottom - top + 16);
    ctx.fillStyle = C.text; ctx.textAlign = "center"; ctx.font = "10px system-ui"; ctx.fillText("CAPO", x, top - 10 < 8 ? 9 : top - 10);
  }
  // notes: sounding now (filled) and coming up next (outlined)
  const placeX = fret => {
    const abs = fret + D.capo;
    if (fret === 0) return D.capo ? (fx(D.capo - 1) + fx(D.capo)) / 2 - (fx(D.capo) - fx(D.capo - 1)) * 0.2 : fx(0) - 14;
    return (fx(abs - 1) + fx(abs)) / 2;
  };
  const shown = new Map();
  for (const n of visibleNotes(t - 0.05, t + 0.45)) {
    const [st, en, s, f, finger] = n;
    const now = st <= t + 0.02 && t < Math.max(en, st + 0.2);
    const soon = !now && st > t && st < t + 0.45;
    if (!now && !soon) continue;
    const key = s + ":" + f;
    if (shown.get(key) === "now") continue;
    shown.set(key, now ? "now" : "soon");
  }
  for (const [key, kind] of shown) {
    const [s, f] = key.split(":").map(Number);
    const finger = fingerFor(t, s, f);
    const x = placeX(f), y = sy(s);
    ctx.beginPath(); ctx.arc(x, y, 10, 0, 7);
    if (kind === "now") { ctx.fillStyle = f === 0 ? C.dot : C.accent; ctx.fill(); }
    else { ctx.strokeStyle = C.dot; ctx.lineWidth = 1.5; ctx.stroke(); }
    ctx.fillStyle = kind === "now" ? C.ink : C.dot; ctx.font = "bold 12px system-ui"; ctx.textAlign = "center";
    ctx.fillText(f === 0 ? "0" : finger, x, y + 4);
  }
}
function fingerFor(t, s, f) {
  for (const n of visibleNotes(t - 2, t + 1)) if (n[2] === s && n[3] === f) return n[4];
  return "";
}

// ---------- tab ----------
// Zoom (pixels per second): start wide enough that quick runs on one string
// do not overlap, then let the viewer zoom with the - / + buttons.
let PPS = (() => {
  const last = {}, gaps = [];
  for (const n of D.notes) { if (last[n[2]] !== undefined) gaps.push(n[0] - last[n[2]]); last[n[2]] = n[0]; }
  gaps.sort((a, b) => a - b);
  const quick = gaps.length ? Math.max(gaps[Math.floor(gaps.length * 0.1)], 0.05) : 0.3;
  return Math.min(320, Math.max(110, 34 / quick));
})();
function noteIndexAt(t) {
  let lo = 0, hi = D.notes.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (D.notes[m][0] < t) lo = m + 1; else hi = m; }
  return lo;
}
function* visibleNotes(a, b) {
  for (let i = Math.max(0, noteIndexAt(a - 8)); i < D.notes.length && D.notes[i][0] <= b; i++)
    if (D.notes[i][1] >= a || D.notes[i][0] >= a) yield D.notes[i];
}
let tabGeom = null;
function drawTab(t) {
  const { ctx, w, h } = setupCanvas(document.getElementById("tab"));
  const head = Math.round(w * 0.28), top = 58, gap = (h - top - 16) / 5;
  const sy = s => top + gap * (s - 1), tx = x => head + (x - t) * PPS;
  tabGeom = { head };
  ctx.fillStyle = C.bg; ctx.fillRect(0, 0, w, h);
  const t0 = t - head / PPS, t1 = t + (w - head) / PPS;
  // bar lines
  ctx.strokeStyle = "#2b2f35"; ctx.lineWidth = 1;
  for (const b of D.downbeats) if (b > t0 && b < t1) { ctx.beginPath(); ctx.moveTo(tx(b), top - 6); ctx.lineTo(tx(b), sy(6) + 6); ctx.stroke(); }
  // strings
  ctx.strokeStyle = C.line;
  for (let s = 1; s <= 6; s++) { ctx.beginPath(); ctx.moveTo(30, sy(s)); ctx.lineTo(w, sy(s)); ctx.stroke(); }
  // chord names at each change
  ctx.font = "600 13px system-ui"; ctx.textAlign = "left";
  for (const c of D.chords) if (c[1] > t0 && c[0] < t1) {
    const x = Math.max(tx(c[0]), 30);
    ctx.fillStyle = c[0] <= t && t < c[1] ? C.accent : C.muted;
    ctx.fillRect(tx(c[0]), 14, 1.5, 18);
    ctx.fillText(c[2], tx(c[0]) + 5, 28);
  }
  // notes
  ctx.textAlign = "center"; ctx.font = "600 14px ui-monospace, Consolas, monospace";
  const lastOnString = {};
  for (const [st, en, s, f, , marks] of visibleNotes(t0 - 1, t1)) {
    const prev = lastOnString[s]; lastOnString[s] = [st, f];
    const legato = marks && marks[0], x = tx(st), y = sy(s);
    if (prev && (legato === "h" || legato === "p")) {           // arc from the previous note
      const px = tx(prev[0]);
      ctx.strokeStyle = C.muted; ctx.lineWidth = 1.2;
      ctx.beginPath(); ctx.moveTo(px + 6, y - 11); ctx.quadraticCurveTo((px + x) / 2, y - 22, x - 6, y - 11); ctx.stroke();
      ctx.fillStyle = C.muted; ctx.font = "11px system-ui"; ctx.fillText(legato, (px + x) / 2, y - 19);
    } else if (prev && (legato === "/" || legato === "\\")) {   // slide line between the numbers
      const px = tx(prev[0]);
      ctx.strokeStyle = C.muted; ctx.lineWidth = 1.5; ctx.beginPath();
      if (legato === "/") { ctx.moveTo(px + 10, y + 6); ctx.lineTo(x - 10, y - 6); }
      else { ctx.moveTo(px + 10, y - 6); ctx.lineTo(x - 10, y + 6); }
      ctx.stroke();
    }
    ctx.font = "600 14px ui-monospace, Consolas, monospace";
    const extra = marks ? marks.replace(/^[hp\/\\]/, "") : "";
    if (extra) { ctx.fillStyle = C.muted; ctx.font = "11px system-ui"; ctx.textAlign = "left";
                 ctx.fillText(extra, x + 9, y - 9); ctx.textAlign = "center";
                 ctx.font = "600 14px ui-monospace, Consolas, monospace"; }
    if (st < t0) continue;
    const now = st <= t + 0.02 && t < Math.max(en, st + 0.2);
    if (en - st > 0.3) {
      ctx.strokeStyle = now ? C.accent : "#6b6f76"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x + 10, y); ctx.lineTo(tx(en), y); ctx.stroke();
    }
    const label = String(f), bw = 9 + 8 * label.length;
    ctx.fillStyle = now ? C.accent : C.bg; ctx.fillRect(x - bw / 2, y - 10, bw, 20);
    ctx.fillStyle = now ? C.ink : C.text; ctx.fillText(label, x, y + 5);
  }
  // left gutter with string names, then the playhead
  ctx.fillStyle = C.bg; ctx.fillRect(0, 0, 30, h);
  ctx.fillStyle = C.muted; ctx.font = "12px ui-monospace, Consolas, monospace"; ctx.textAlign = "center";
  ctx.fillText("TAB", 16, 28);
  for (let s = 1; s <= 6; s++) ctx.fillText(STRING_NAMES[s - 1], 14, sy(s) + 4);
  ctx.strokeStyle = C.accent; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(head, 8); ctx.lineTo(head, h - 4); ctx.stroke();
}

// ---------- controls and loop ----------
const fmt = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const playBtn = document.getElementById("play");
// the other track starts in the tap itself, as phones only let sound start from one
playBtn.onclick = () => {
  if (video.paused) { video.play(); if (hearing !== "song") alt.play().catch(() => {}); } else video.pause();
};
video.onplay = () => playBtn.textContent = "❚❚ Pause";
video.onpause = () => playBtn.textContent = "▶ Play";
document.getElementById("back").onclick = () => video.currentTime = Math.max(0, video.currentTime - 5);
for (const b of document.querySelectorAll("[data-rate]")) b.onclick = () => {
  video.playbackRate = +b.dataset.rate;
  document.querySelectorAll("[data-rate]").forEach(x => x.classList.toggle("on", x === b));
};
document.getElementById("tab").addEventListener("click", e => {
  const r = e.currentTarget.getBoundingClientRect();
  video.currentTime = Math.max(0, video.currentTime + (e.clientX - r.left - tabGeom.head) / PPS);
});
document.getElementById("zoomIn").onclick = () => PPS = Math.min(600, PPS * 1.3);
document.getElementById("zoomOut").onclick = () => PPS = Math.max(50, PPS / 1.3);
document.addEventListener("keydown", e => { if (e.code === "Space") { e.preventDefault(); playBtn.click(); } });

// ---------- full tab: the whole song, bar by bar ----------
const sheet = document.getElementById("sheet");
const TECH = new Set(["h", "p", "/", "\\"]);
const techOf = m => (m && TECH.has(m[0])) ? m[0] : "";
const extraOf = m => (m ? m.replace(/^[hp\/\\]/, "") : "");   // bend and vibrato marks

// Split the song into bars (from the beat tracker's downbeats), and each bar
// into moments when notes start (notes within 35 ms count as one chord).
const bars = (() => {
  const db = D.downbeats.slice();
  const lastStart = D.notes.length ? D.notes[D.notes.length - 1][0] : 0;
  if (db.length < 2) { db.length = 0; for (let t = 0; t <= lastStart + 2.4; t += 2.4) db.push(t); }
  const barLen = (db[db.length - 1] - db[0]) / (db.length - 1);
  while (D.notes.length && D.notes[0][0] < db[0]) db.unshift(Math.max(0, db[0] - barLen));
  while (db[db.length - 1] <= lastStart) db.push(db[db.length - 1] + barLen);
  const out = [];
  for (let i = 0; i < db.length - 1; i++) out.push({ start: db[i], end: db[i + 1], onsets: [], chords: [] });
  let b = 0;
  for (const n of D.notes) {
    while (b < out.length - 1 && n[0] >= out[b].end) b++;
    const bar = out[b], last = bar.onsets[bar.onsets.length - 1];
    if (last && n[0] - last.t < 0.035) last.notes.push(n); else bar.onsets.push({ t: n[0], notes: [n] });
  }
  b = 0; let prevName = "";
  for (const c of D.chords) {
    while (b < out.length - 1 && c[0] >= out[b].end) b++;
    if (c[2] !== prevName) out[b].chords.push({ t: Math.max(c[0], out[b].start), name: c[2] });
    prevName = c[2];
  }
  while (out.length > 1 && !out[out.length - 1].onsets.length) out.pop();
  return out;
})();
const barStarts = bars.map(b => b.start);

// Where each note-start sits inside its bar: roughly in time, but never
// closer than MIN_GAP pixels to the one before.
const MIN_GAP = 22, PAD = 14;
function barWidth(bar) { return Math.max(bar.onsets.length ? 96 : 56, bar.onsets.length * MIN_GAP + 2 * PAD); }
function placeOnsets(bar, w) {
  const xs = bar.onsets.map(o => PAD + (o.t - bar.start) / (bar.end - bar.start) * (w - 2 * PAD));
  for (let i = 1; i < xs.length; i++) xs[i] = Math.max(xs[i], xs[i - 1] + MIN_GAP);
  const last = xs[xs.length - 1];
  if (xs.length && last > w - PAD) for (let i = 0; i < xs.length; i++) xs[i] = PAD + (xs[i] - PAD) * (w - 2 * PAD) / Math.max(last - PAD, 1);
  return xs;
}

const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;");
function layoutSheet() {
  const W = Math.max(320, sheet.clientWidth - 32);
  const GUT = 22, TOP = 34, GAP = 14, H = TOP + 5 * GAP + 16;
  const rows = []; let cur = [], used = GUT;
  bars.forEach((bar, i) => {
    const w = barWidth(bar);
    if (cur.length && used + w > W) { rows.push(cur); cur = []; used = GUT; }
    cur.push(i); used += w;
  });
  if (cur.length) rows.push(cur);
  const sy = s => TOP + GAP * (s - 1);
  let html = `<header><h2>${esc(D.title)}</h2><p>${esc(D.artist)} · Tuning: ${esc(D.tuning)} · Capo: ${esc(D.capoText)}` +
             ` · Audio transcription, fingering inferred · Click a bar to play from there</p></header>`;
  rows.forEach((row, ri) => {
    const natural = row.reduce((a, i) => a + barWidth(bars[i]), 0);
    const stretch = ri < rows.length - 1 ? (W - GUT) / natural : 1;
    const end = GUT + natural * stretch;
    let s = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" font-family="ui-monospace, Consolas, monospace">`;
    let marks = "", nums = "", lastOn = {};
    let x0 = GUT;
    for (const i of row) {
      const bar = bars[i], w = barWidth(bar) * stretch, xs = placeOnsets(bar, w);
      s += `<rect class="bar" id="bar-${i}" data-bar="${i}" x="${x0}" y="2" width="${w}" height="${H - 4}" rx="3"/>`;
      s += `<text x="${x0 + 3}" y="11" font-size="9" fill="#9a9385">${i + 1}</text>`;
      let lastChordX = -99;
      for (const c of bar.chords) {
        const cx = x0 + PAD + (c.t - bar.start) / (bar.end - bar.start) * (w - 2 * PAD);
        if (cx - lastChordX < 46) continue;
        s += `<text x="${cx - 4}" y="25" font-size="12" font-weight="700" font-family="system-ui, sans-serif" fill="#b23a2c">${esc(c.name)}</text>`;
        lastChordX = cx;
      }
      bar.onsets.forEach((o, k) => {
        const x = x0 + xs[k];
        for (const n of o.notes) {
          const [, , str, fret, , m] = n, y = sy(str), label = String(fret), bw = 6 + 7.5 * label.length;
          const tech = techOf(m), extra = extraOf(m), prev = lastOn[str];
          if (tech === "h" || tech === "p") {
            if (prev && x - prev > 8) marks += `<path d="M${prev + 5} ${y - 7} Q${(prev + x) / 2} ${y - 15} ${x - 5} ${y - 7}" fill="none" stroke="#6f6a60" stroke-width="1"/>`;
            marks += `<text x="${prev && x - prev > 8 ? (prev + x) / 2 : x - 9}" y="${y - 12}" font-size="9" text-anchor="middle" fill="#6f6a60">${tech}</text>`;
          } else if (tech) {
            const sx = prev && x - prev > 16 ? prev + 8 : x - 16;
            marks += tech === "/" ? `<line x1="${sx}" y1="${y + 4}" x2="${x - 8}" y2="${y - 4}" stroke="#6f6a60"/>`
                                  : `<line x1="${sx}" y1="${y - 4}" x2="${x - 8}" y2="${y + 4}" stroke="#6f6a60"/>`;
          }
          if (extra) marks += `<text x="${x + bw / 2}" y="${y - 6}" font-size="9" fill="#6f6a60">${esc(extra)}</text>`;
          nums += `<rect x="${x - bw / 2}" y="${y - 7}" width="${bw}" height="14" fill="#fbf8f1"/>` +
                  `<text x="${x}" y="${y + 4.5}" font-size="12.5" font-weight="600" text-anchor="middle" fill="#22201c">${label}</text>`;
          lastOn[str] = x;
        }
      });
      x0 += w;
      s += `<line x1="${x0}" y1="${sy(1)}" x2="${x0}" y2="${sy(6)}" stroke="#8d8676"/>`;
    }
    let lines = "";
    for (let st = 1; st <= 6; st++) {
      lines += `<line x1="${GUT}" y1="${sy(st)}" x2="${end}" y2="${sy(st)}" stroke="#b9b2a4" stroke-width="1"/>`;
      lines += `<text x="4" y="${sy(st) + 4}" font-size="11" fill="#6f6a60">${STRING_NAMES[st - 1]}</text>`;
    }
    lines += `<line x1="${GUT}" y1="${sy(1)}" x2="${GUT}" y2="${sy(6)}" stroke="#8d8676"/>`;
    // the bar rectangles go first (underneath), then lines, marks and numbers on top
    s += lines + marks + nums + "</svg>";
    html += s;
  });
  sheet.innerHTML = html;
  lastBar = -1;
}

sheet.addEventListener("click", e => {
  const el = e.target.closest("[data-bar]");
  if (el) video.currentTime = Math.max(0, bars[+el.dataset.bar].start + D.offset);
});

let lastBar = -1;
function updateSheet(t) {
  let lo = 0, hi = barStarts.length - 1, i = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (barStarts[m] <= t) { i = m; lo = m + 1; } else hi = m - 1; }
  if (i === lastBar) return;
  const old = document.getElementById("bar-" + lastBar), now = document.getElementById("bar-" + i);
  if (old) old.classList.remove("now");
  if (now) {
    now.classList.add("now");
    if (document.getElementById("follow").checked && !video.paused) {
      const svg = now.ownerSVGElement, r = svg.getBoundingClientRect();
      if (r.top < 0 || r.bottom > window.innerHeight - 70) svg.scrollIntoView({ block: "center", behavior: "smooth" });
    }
  }
  lastBar = i;
}

// Plain-text tab, the format guitar sites use, for copying anywhere.
function asciiTab() {
  const out = [`${D.title} - ${D.artist}`, `Tuning: ${D.tuning}   Capo: ${D.capoText}`,
               "Transcribed by Earshot (audio transcription, fingering inferred)",
               "h hammer-on  p pull-off  / \\ slide  b bend  ~ vibrato", ""];
  const names = STRING_NAMES.map(s => s.padEnd(Math.max(...STRING_NAMES.map(x => x.length))));
  let block = null;
  const flush = () => { if (block) { out.push(block.chords.trimEnd(), ...block.strings.map((l, k) => names[k] + "|" + l)); out.push(""); } block = null; };
  for (const bar of bars) {
    const strings = ["", "", "", "", "", ""]; let chords = "";
    const chordAt = bar.chords.slice();
    const lead = "-";
    strings.forEach((_, k) => strings[k] = lead); chords = " ";
    for (const o of bar.onsets) {
      const tokens = {};
      for (const n of o.notes) tokens[n[2]] = techOf(n[5]) + n[3] + (n[5] && n[5].includes("b") ? "b" : "") + (n[5] && n[5].includes("~") ? "~" : "");
      const width = Math.max(...Object.values(tokens).map(x => x.length)) + 1;
      let label = "";
      while (chordAt.length && chordAt[0].t <= o.t + 0.05) label = chordAt.shift().name;
      chords += label.padEnd(width, " ");
      for (let k = 0; k < 6; k++) strings[k] += (tokens[k + 1] || "").padEnd(width, "-");
    }
    if (!bar.onsets.length) { for (let k = 0; k < 6; k++) strings[k] += "---"; chords += "   "; }
    for (let k = 0; k < 6; k++) strings[k] += "|";
    chords += " ";
    if (block && block.strings[0].length + strings[0].length > 76) flush();
    if (!block) block = { chords: "  ", strings: ["", "", "", "", "", ""] };
    block.chords += chords;
    for (let k = 0; k < 6; k++) block.strings[k] += strings[k];
  }
  flush();
  return out.join("\n");
}
document.getElementById("download").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([asciiTab()], { type: "text/plain" }));
  a.download = `${D.title} - guitar tab.txt`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
document.getElementById("print").onclick = () => window.print();

// ---------- switching views ----------
function setView(full) {
  document.body.classList.toggle("full", full);
  document.getElementById("viewFull").classList.toggle("on", full);
  document.getElementById("viewPlay").classList.toggle("on", !full);
  if (full) layoutSheet();
  try { localStorage.setItem("earshot-view", full ? "full" : "play"); } catch (e) {}
}
document.getElementById("viewFull").onclick = () => setView(true);
document.getElementById("viewPlay").onclick = () => setView(false);
let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (document.body.classList.contains("full")) layoutSheet(); }, 150);
});
window.addEventListener("beforeprint", () => { if (!sheet.innerHTML) layoutSheet(); });
try { if (localStorage.getItem("earshot-view") === "full" || location.hash === "#full") setView(true); } catch (e) {}

function frame() {
  const t = (video.currentTime || 0) - D.offset;
  updateCard(t);
  if (document.body.classList.contains("full")) updateSheet(t);
  else { drawNeck(t); drawTab(t); }
  document.getElementById("time").textContent = `${fmt(t)} / ${fmt(video.duration || 0)}`;
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// ---------- what to hear ----------
__MIXER__
// "Song" plays the video's own sound. "Earshot only" and "Compare" quieten the
// video and play another track in step with it: Earshot's notes alone, or the
// isolated guitar in the left ear and Earshot's version in the right.
const alt = new Audio();
alt.preload = "auto";
const ears = earMixer(alt, document.getElementById("ears"), "guitar", "Earshot");
const TRACKS = { earshot: D.earshot, compare: D.compare };
const hearBtns = [...document.querySelectorAll("[data-hear]")];
for (const b of hearBtns) if (b.dataset.hear !== "song" && !TRACKS[b.dataset.hear]) b.hidden = true;
document.getElementById("hear").hidden = hearBtns.filter(b => !b.hidden).length < 2;
let hearing = "song", lastSync = 0;
function syncAlt(force) {
  if (hearing === "song") return;
  const want = Math.max(0, video.currentTime - D.offset);
  if (force || Math.abs(alt.currentTime - want) > 0.15) alt.currentTime = want;
  alt.playbackRate = video.playbackRate;
  if (video.paused && !alt.paused) alt.pause();
  if (!video.paused && alt.paused) alt.play().catch(() => {});
}
function hear(mode) {
  if (mode !== "song" && !TRACKS[mode]) mode = "song";
  hearing = mode;
  for (const b of hearBtns) b.classList.toggle("on", b.dataset.hear === mode);
  if (mode === "song") { alt.pause(); ears.off(); video.muted = false; return; }
  const url = TRACKS[mode];
  if (alt.dataset.src !== url) {
    alt.pause();
    ears.prepare(url);
    alt.src = url; alt.dataset.src = url;
  }
  if (mode === "compare") ears.on(); else ears.off();
  video.muted = true;
  const start = () => syncAlt(true);
  if (alt.readyState >= 1) start(); else alt.addEventListener("loadedmetadata", start, { once: true });
}
for (const b of hearBtns) b.onclick = () => {
  hear(b.dataset.hear);
  try { localStorage.setItem("earshot-hear", hearing === "compare" ? "song" : hearing); } catch (e) {}
};
try { const h = localStorage.getItem("earshot-hear"); if (h === "earshot") hear(h); } catch (e) {}
for (const ev of ["play", "pause", "seeked", "ratechange"]) video.addEventListener(ev, () => syncAlt(true));
(function keepInStep() {
  if (hearing !== "song" && !video.paused && performance.now() - lastSync > 500) { lastSync = performance.now(); syncAlt(false); }
  requestAnimationFrame(keepInStep);
})();
</script>
</body></html>
"""
