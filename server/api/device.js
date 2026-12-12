// The iPhone app registers its push-notification token here so the PC worker
// can tell it when a song is ready.
// POST /api/device { token } -> { ok }
import { redis, k, guard } from "./_kit.js";

export default async function handler(req, res) {
  if (!guard(req, res, ["POST"])) return;
  const token = String((req.body || {}).token || "");
  if (!/^[a-f0-9]{64,200}$/.test(token)) return res.status(400).json({ error: "bad token" });
  await redis.sadd(k.devices(), token);
  return res.json({ ok: true });
}
