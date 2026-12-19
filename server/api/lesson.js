// Links for opening a finished lesson on the website.
//
// GET /api/lesson?id=ID&part=piano|guitar|guide
//   -> { page: url, media: { "piano.mp3": url } }   short-lived download links
//
// The lesson files live in private Blob storage. The browser downloads the page
// itself (pages can be over 4.5 MB, more than a Vercel function may send back),
// then swaps the sound or video file name the page refers to ("piano.mp3",
// "video.mp4", which only works next to the file on the phone) for its link.
import { issueSignedToken, presignUrl } from "@vercel/blob";
import { redis, k, guard, parse } from "./_kit.js";

// sound or video each page refers to; *_compare.mp3 is the left/right ear comparison
const MEDIA = { piano: ["piano.mp3", "piano_compare.mp3"], guitar: ["video.mp4", "song.mp3", "guitar.mp3", "guitar_compare.mp3"],
                guide: ["song.mp3", "guide_simple.mp3", "guide_fancier.mp3"] };
const LINK_HOURS = 6;  // long enough to practise along without reloading

export default async function handler(req, res) {
  if (!guard(req, res, ["GET"])) return;
  try {
    const { id, part } = req.query;
    if (!/^[a-f0-9]{12}$/.test(String(id)) || !MEDIA[part]) return res.status(400).json({ error: "bad request" });
    const song = parse(await redis.get(k.song(id)));
    const files = new Map((song?.files || []).map((f) => [f.name, f.pathname]));
    if (!song || !files.has(`${part}.html`)) return res.status(404).json({ error: "This lesson isn't in the cloud." });

    const token = await issueSignedToken({ pathname: "*", operations: ["get"], validUntil: Date.now() + LINK_HOURS * 3600_000 });
    const link = async (pathname) =>
      (await presignUrl(token, { operation: "get", pathname, access: "private" })).presignedUrl;
    const media = {};
    for (const name of MEDIA[part]) if (files.has(name)) media[name] = await link(files.get(name));
    return res.json({ page: await link(files.get(`${part}.html`)), media });
  } catch (e) {
    console.error("lesson error", e && e.message);
    return res.status(500).json({ error: "server" });
  }
}
