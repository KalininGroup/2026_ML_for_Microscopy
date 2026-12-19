// Ask the Court: a small Vercel function that answers questions about this entry with Claude (Anthropic).
// The API key lives only in Vercel's environment (ANTHROPIC_API_KEY); the page never sees it.
// Answers are grounded in docs/court-facts.json, which scripts/build_site.py writes from the computed results.
//
//   GET  /api/ask            -> {"configured": true|false, "model": "..."}   (health check)
//   POST /api/ask {question} -> {"answer": "..."}
//
// Optional environment: ANTHROPIC_MODEL (default claude-sonnet-5-5), ALLOWED_ORIGIN (comma-separated origins
// allowed to call from another site, e.g. https://<you>.github.io; default: same origin only),
// ANTHROPIC_BASE_URL (tests only).

const FACTS = require("../docs/court-facts.json");

const MODEL = process.env.ANTHROPIC_MODEL || "claude-sonnet-5-5";
const MAX_Q = 600;           // characters per question
const MAX_TURNS = 6;         // earlier turns kept from the page
const WINDOW_MS = 10 * 60 * 1000, MAX_PER_WINDOW = 20;
const seen = new Map();      // best-effort rate limit per client address (per warm instance)

const SYSTEM = [
  "You are the clerk of Cascade Court, a hackathon entry (MIC Hackathon 3, challenge 2.3, Cascade Hunters) that",
  "reads scanning tunnelling spectroscopy cascade maps of magic-angle twisted bilayer graphene and returns calibrated",
  "verdicts. Answer the visitor's question using only the FACTS below, which were computed by the entry's code.",
  "Rules: quote numbers exactly as they appear in FACTS; if FACTS does not contain the answer, say so plainly and",
  "point to the section of the page that is closest; you may add one or two sentences of textbook physics background",
  "if it helps, marked as background; never invent results, citations or numbers; keep answers under 150 words,",
  "plain English, no markdown headings.",
  "",
  "FACTS (JSON):",
  JSON.stringify(FACTS),
].join("\n");

function allowedOrigin(req) {
  const origin = req.headers.origin;
  if (!origin) return null;
  const list = (process.env.ALLOWED_ORIGIN || "").split(",").map((s) => s.trim()).filter(Boolean);
  return list.includes(origin) ? origin : null;
}

function cors(req, res) {
  const o = allowedOrigin(req);
  if (o) {
    res.setHeader("Access-Control-Allow-Origin", o);
    res.setHeader("Vary", "Origin");
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  }
  return o;
}

function limited(req) {
  const ip = String(req.headers["x-forwarded-for"] || "").split(",")[0].trim() || "unknown";
  const now = Date.now();
  const recent = (seen.get(ip) || []).filter((t) => now - t < WINDOW_MS);
  recent.push(now);
  seen.set(ip, recent);
  return recent.length > MAX_PER_WINDOW;
}

async function readBody(req) {
  if (req.body && typeof req.body === "object") return req.body;
  if (typeof req.body === "string") return JSON.parse(req.body || "{}");
  const chunks = [];
  for await (const c of req) chunks.push(c);
  return JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
}

module.exports = async function handler(req, res) {
  const origin = cors(req, res);
  res.setHeader("Cache-Control", "no-store");
  if (req.method === "OPTIONS") return res.status(204).end();
  if (req.method === "GET") {
    return res.status(200).json({ configured: Boolean(process.env.ANTHROPIC_API_KEY), model: MODEL });
  }
  if (req.method !== "POST") return res.status(405).json({ error: "Use GET or POST." });
  if (req.headers.origin && !origin && req.headers.origin !== `https://${req.headers.host}`) {
    return res.status(403).json({ error: "This origin is not allowed to ask. Set ALLOWED_ORIGIN on the server." });
  }
  if (!process.env.ANTHROPIC_API_KEY) return res.status(503).json({ error: "The clerk is offline (no API key set)." });
  if (limited(req)) return res.status(429).json({ error: "Too many questions; try again in a few minutes." });

  let body;
  try { body = await readBody(req); } catch { return res.status(400).json({ error: "Send JSON: {\"question\": \"...\"}" }); }
  const q = String(body.question || "").trim();
  if (!q) return res.status(400).json({ error: "Ask a question." });
  if (q.length > MAX_Q) return res.status(400).json({ error: `Keep questions under ${MAX_Q} characters.` });
  const history = Array.isArray(body.history) ? body.history.slice(-MAX_TURNS) : [];
  const messages = [];
  for (const h of history) {
    if (h && (h.role === "user" || h.role === "assistant") && typeof h.content === "string" && h.content.length <= 2000) {
      messages.push({ role: h.role, content: h.content });
    }
  }
  while (messages.length && messages[0].role !== "user") messages.shift();
  if (messages.length && messages[messages.length - 1].role === "user") messages.pop();
  messages.push({ role: "user", content: q });

  const base = process.env.ANTHROPIC_BASE_URL || "https://api.anthropic.com";
  try {
    const r = await fetch(`${base}/v1/messages`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-api-key": process.env.ANTHROPIC_API_KEY,
        "anthropic-version": "2023-06-01",
      },
      body: JSON.stringify({ model: MODEL, max_tokens: 600, system: SYSTEM, messages }),
    });
    const data = await r.json().catch(() => ({}));
    if (!r.ok) {
      const msg = (data && data.error && data.error.message) || `status ${r.status}`;
      return res.status(502).json({ error: `The model service refused the request (${msg}).` });
    }
    const answer = (data.content || []).filter((b) => b.type === "text").map((b) => b.text).join("\n").trim();
    return res.status(200).json({ answer: answer || "No answer came back.", model: data.model || MODEL });
  } catch (e) {
    return res.status(502).json({ error: "Could not reach the model service." });
  }
};
