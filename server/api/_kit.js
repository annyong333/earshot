// Shared server bits: passcode check and the Upstash Redis connection.
// Same pattern as appkit (C:\Users\billr\Claude Projects\appkit); Earshot keeps
// its data under the "es" prefix in the shared database.
import { Redis } from "@upstash/redis";
import { timingSafeEqual } from "node:crypto";

export const redis = Redis.fromEnv(); // KV_REST_API_URL + KV_REST_API_TOKEN
export const NS = "es";

export const k = {
  song: (id) => `${NS}:song:${id}`,  // one requested song (JSON)
  songs: () => `${NS}:songs`,        // sorted set: song id by time requested
  queue: () => `${NS}:queue`,        // list of song ids waiting for the PC
  devices: () => `${NS}:devices`,    // set of iPhone push tokens
  lastSeen: () => `${NS}:worker:lastSeen`,
};

export function authorized(req) {
  const expected = (process.env.APP_TOKEN || "").trim();
  const given = String(req.headers["x-app-token"] || "").trim();
  if (!expected || given.length !== expected.length) return false;
  return timingSafeEqual(Buffer.from(given), Buffer.from(expected));
}

export function guard(req, res, methods) {
  res.setHeader("Cache-Control", "no-store");
  if (!methods.includes(req.method)) { res.status(405).json({ error: "method" }); return false; }
  if (!authorized(req)) { res.status(401).json({ error: "unauthorized" }); return false; }
  return true;
}

export const parse = (v) => (v == null ? null : typeof v === "string" ? JSON.parse(v) : v);
