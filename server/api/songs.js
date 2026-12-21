// Songs the phone asks Earshot to work out. The PC worker (earshot/worker.py)
// takes them from the queue, runs the pipeline, uploads the lesson files to
// Blob storage (private) and updates the song here.
//
// GET  /api/songs                  -> { songs: [...newest first], workerLastSeen }
// GET  /api/songs?id=ID            -> song
// GET  /api/songs?files=ID         -> { files: [{ name, size, url }] }  short-lived download links
// POST /api/songs { url, parts, sheet? } -> song   (parts: ["guitar", "piano"];
//                                  sheet: the song's original sheet music for the
//                                  piano guide, a PDF link or a video that shows it)
// POST /api/songs { downloaded: ID } -> { ok }  phone has the files (the cloud copy stays for the website)
// POST /api/songs { retry: ID }    -> song   queue a failed song again
// POST /api/songs { remove: ID }   -> { ok }  forget the song (and any cloud files)
import { randomBytes } from "node:crypto";
import { del, issueSignedToken, presignUrl } from "@vercel/blob";
import { redis, k, guard, parse } from "./_kit.js";

const PARTS = ["guitar", "piano"];
const LINK_MINUTES = 60;

// A link to sheet music: any web address (the worker checks it is a PDF or a YouTube video).
export function sheetLink(text) {
  if (text == null || String(text).trim() === "") return "";
  let u;
  try { u = new URL(String(text).trim()); } catch { return null; }
  return /^https?:$/.test(u.protocol) && u.href.length <= 600 ? u.href : null;
}

export function videoId(text) {
  let u;
  try { u = new URL(String(text).trim()); } catch { return null; }
  const host = u.hostname.replace(/^(www|m|music)\./, "");
  let id = null;
  if (host === "youtu.be") id = u.pathname.slice(1).split("/")[0];
  else if (host === "youtube.com" || host === "youtube-nocookie.com") {
    id = u.searchParams.get("v");
    const m = u.pathname.match(/^\/(shorts|live|embed|v)\/([^/?#]+)/);
    if (!id && m) id = m[2];
  }
  return id && /^[A-Za-z0-9_-]{11}$/.test(id) ? id : null;
}

async function getSong(id) {
  if (!/^[a-f0-9]{12}$/.test(String(id))) return null;
  return parse(await redis.get(k.song(id)));
}

async function deleteFiles(song) {
  const names = (song.files || []).map((f) => f.pathname);
  if (names.length) await del(names);
}

export default async function handler(req, res) {
  if (!guard(req, res, ["GET", "POST"])) return;
  try {
    if (req.method === "GET") {
      if (req.query.id) {
        const song = await getSong(req.query.id);
        return song ? res.json(song) : res.status(404).json({ error: "not found" });
      }
      if (req.query.files) {
        const song = await getSong(req.query.files);
        if (!song) return res.status(404).json({ error: "not found" });
        if (song.status !== "done" || !song.files?.length) return res.status(409).json({ error: "no files" });
        const validUntil = Date.now() + LINK_MINUTES * 60_000;
        const token = await issueSignedToken({ pathname: "*", operations: ["get"], validUntil });
        const files = [];
        for (const f of song.files) {
          const { presignedUrl } = await presignUrl(token, { operation: "get", pathname: f.pathname, access: "private" });
          files.push({ name: f.name, size: f.size, url: presignedUrl });
        }
        return res.json({ files });
      }
      const ids = await redis.zrange(k.songs(), 0, 49, { rev: true });
      const docs = ids.length ? await redis.mget(...ids.map(k.song)) : [];
      const lastSeen = Number(await redis.get(k.lastSeen())) || null;
      return res.json({ songs: docs.map(parse).filter(Boolean), workerLastSeen: lastSeen });
    }

    const body = req.body || {};
    for (const action of ["downloaded", "retry", "remove"]) {
      if (!body[action]) continue;
      const song = await getSong(body[action]);
      if (!song) return res.status(404).json({ error: "not found" });
      if (action === "downloaded") {
        song.downloaded = true;
        await redis.set(k.song(song.id), JSON.stringify(song));
        return res.json({ ok: true });
      }
      if (action === "retry") {
        if (song.status !== "failed") return res.status(409).json({ error: "not failed" });
        Object.assign(song, { status: "queued", step: "Waiting for the PC", error: null, queuedAt: Date.now() });
        await redis.set(k.song(song.id), JSON.stringify(song));
        await redis.lpush(k.queue(), song.id);
        return res.json(song);
      }
      await deleteFiles(song).catch(() => {});
      await redis.del(k.song(song.id));
      await redis.zrem(k.songs(), song.id);
      await redis.lrem(k.queue(), 0, song.id);
      return res.json({ ok: true });
    }

    const vid = videoId(body.url);
    if (!vid) return res.status(400).json({ error: "That doesn't look like a YouTube link." });
    const parts = (Array.isArray(body.parts) ? body.parts : PARTS).filter((p) => PARTS.includes(p));
    if (!parts.length) return res.status(400).json({ error: "Choose guitar, piano or both." });
    const sheet = sheetLink(body.sheet);
    if (sheet === null) return res.status(400).json({ error: "The sheet music link should be a web address (a PDF or a YouTube video)." });
    const id = randomBytes(6).toString("hex");
    const song = {
      id, videoId: vid, url: `https://www.youtube.com/watch?v=${vid}`, parts,
      title: null, artist: null, status: "queued", step: "Waiting for the PC",
      error: null, queuedAt: Date.now(), startedAt: null, doneAt: null, files: [], downloaded: false,
      sheetUrl: sheet || null,
    };
    await redis.set(k.song(id), JSON.stringify(song));
    await redis.zadd(k.songs(), { score: song.queuedAt, member: id });
    await redis.lpush(k.queue(), id);
    return res.json(song);
  } catch (e) {
    console.error("songs error", e && e.message);
    return res.status(500).json({ error: "server" });
  }
}
