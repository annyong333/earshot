"""Build the guitar lesson player: video, chord card, live fretboard and
scrolling tab, all following the music as it plays."""
from __future__ import annotations

import html as html_lib
import json
from pathlib import Path

from earshot.chords import Chord
from earshot.fretting import Fretting, TabNote
from earshot.tips import lesson_tips

TUNING_NAMES = {0: "Standard", -1: "E♭ (half step down)", -2: "D (whole step down)"}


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
                 video_offset: float = 0.0) -> Path:
    capo, shift = fretting.capo, fretting.tuning_shift
    data = {
        "title": title, "artist": artist, "video": video,
        "offset": round(video_offset, 3),   # seconds the video's sound runs late
        "capo": capo,
        "capoText": f"{_ordinal(capo)} fret" if capo else "None",
        "tuning": TUNING_NAMES.get(shift, f"{shift:+d} semitones"),
        "notes": [[round(n.start, 3), round(n.end, 3), n.string, n.fret, n.finger, _marks(n)]
                  for n in sorted(fretting.notes, key=lambda n: (n.start, -n.string))],
        "chords": [[round(c.start, 3), round(c.end, 3), c.name(capo + shift), c.name(), head, tip]
                   for c, (head, tip) in zip(chords, lesson_tips(chords, fretting.notes,
                                                                  capo + shift))],
        "downbeats": [round(b, 3) for b in downbeats],
    }
    page = TEMPLATE.replace("__TITLE__", html_lib.escape(f"{title} — guitar"))
    page = page.replace("__DATA__", json.dumps(data, separators=(",", ":")))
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
<div class="controls">
  <button id="play">▶ Play</button>
  <button id="back">⟲ 5 s</button>
  <span class="speed-label">Speed</span>
  <button data-rate="0.5">50%</button><button data-rate="0.75">75%</button><button data-rate="1" class="on">100%</button>
  <span class="speed-label">Zoom</span><button id="zoomOut">−</button><button id="zoomIn">+</button>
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
const STRING_NAMES = ["e", "B", "G", "D", "A", "E"];   // string 1 (top) .. 6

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
playBtn.onclick = () => video.paused ? video.play() : video.pause();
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

function frame() {
  const t = (video.currentTime || 0) - D.offset;
  updateCard(t); drawNeck(t); drawTab(t);
  document.getElementById("time").textContent = `${fmt(t)} / ${fmt(video.duration || 0)}`;
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
</script>
</body></html>
"""
