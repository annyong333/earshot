// Search YouTube from the app, so there's no need to copy a link.
//
// GET /api/search?q=words -> { results: [{ videoId, title, channel, length, seconds }] }
//
// Uses the same search the YouTube website does (no API key, no daily quota).
// It isn't an official API, so if YouTube changes its format this returns an
// error and pasting a link still works.
import { guard } from "./_kit.js";

const ENDPOINT = "https://www.youtube.com/youtubei/v1/search?prettyPrint=false";
const VIDEOS_ONLY = "EgIQAQ%3D%3D"; // the website's "Type: Video" filter
const MAX_RESULTS = 15;

const text = (t) => (t?.simpleText ?? (t?.runs || []).map((r) => r.text).join("")) || "";

function seconds(length) {
  if (!length) return null;
  return length.split(":").reduce((total, part) => total * 60 + Number(part), 0);
}

// Pull the plain video entries out of YouTube's deeply nested page data.
export function videosFrom(data) {
  const out = [];
  const walk = (node) => {
    if (!node || typeof node !== "object" || out.length >= MAX_RESULTS) return;
    if (Array.isArray(node)) { node.forEach(walk); return; }
    const v = node.videoRenderer;
    if (v && /^[A-Za-z0-9_-]{11}$/.test(v.videoId || "")) {
      const length = text(v.lengthText);
      if (length) {  // no length means a live stream or an upcoming premiere
        out.push({
          videoId: v.videoId,
          title: text(v.title),
          channel: text(v.ownerText || v.longBylineText),
          length,
          seconds: seconds(length),
        });
      }
      return;
    }
    Object.values(node).forEach(walk);
  };
  walk(data?.contents);
  return out;
}

export default async function handler(req, res) {
  if (!guard(req, res, ["GET"])) return;
  const q = String(req.query.q || "").trim().slice(0, 200);
  if (!q) return res.status(400).json({ error: "Type something to search for." });
  try {
    const r = await fetch(ENDPOINT, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        context: { client: { clientName: "WEB", clientVersion: "2.20241201.00.00", hl: "en", gl: "US" } },
        query: q,
        params: VIDEOS_ONLY,
      }),
      signal: AbortSignal.timeout(10_000),
    });
    if (!r.ok) throw new Error(`YouTube answered ${r.status}`);
    return res.json({ results: videosFrom(await r.json()) });
  } catch (e) {
    console.error("search error", e && e.message);
    return res.status(502).json({ error: "YouTube search isn't working right now. Paste a link instead." });
  }
}
