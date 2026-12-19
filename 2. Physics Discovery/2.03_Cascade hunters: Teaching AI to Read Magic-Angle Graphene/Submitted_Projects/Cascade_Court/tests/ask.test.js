// node --test tests/   : checks api/ask.js against a local stand-in for the Anthropic API (no key, no network).
const test = require("node:test");
const assert = require("node:assert");
const http = require("node:http");

let seen = null;
const mock = http.createServer((req, res) => {
  let body = "";
  req.on("data", (c) => (body += c));
  req.on("end", () => {
    seen = { headers: req.headers, body: JSON.parse(body) };
    res.setHeader("content-type", "application/json");
    res.end(JSON.stringify({ model: "stand-in", content: [{ type: "text", text: "stand-in answer" }] }));
  });
});

function call(handler, { method = "POST", headers = {}, body } = {}) {
  return new Promise((resolve) => {
    const out = { code: 200, headers: {}, payload: null };
    const res = {
      setHeader: (k, v) => (out.headers[k.toLowerCase()] = v),
      status(c) { out.code = c; return this; },
      json(p) { out.payload = p; resolve(out); return this; },
      end() { resolve(out); return this; },
    };
    handler({ method, headers: { host: "court.example.app", ...headers }, body }, res);
  });
}

test("ask.js", async (t) => {
  await new Promise((r) => mock.listen(0, "127.0.0.1", r));
  process.env.ANTHROPIC_BASE_URL = `http://127.0.0.1:${mock.address().port}`;
  process.env.ANTHROPIC_API_KEY = "test-placeholder";
  process.env.ALLOWED_ORIGIN = "https://someone.github.io";
  const handler = require("../api/ask.js");

  await t.test("health check", async () => {
    const r = await call(handler, { method: "GET" });
    assert.equal(r.code, 200);
    assert.equal(r.payload.configured, true);
  });
  await t.test("answers a question, with facts in the system prompt", async () => {
    const r = await call(handler, { body: { question: "What does the Court do?" } });
    assert.equal(r.code, 200);
    assert.equal(r.payload.answer, "stand-in answer");
    assert.equal(seen.headers["x-api-key"], "test-placeholder");
    assert.equal(seen.headers["anthropic-version"], "2023-06-01");
    assert.match(seen.body.system, /FACTS \(JSON\)/);
    assert.match(seen.body.system, /self_driving/);
    assert.equal(seen.body.messages.at(-1).content, "What does the Court do?");
  });
  await t.test("CORS for an allowed origin", async () => {
    const r = await call(handler, { headers: { origin: "https://someone.github.io" }, body: { question: "hi" } });
    assert.equal(r.code, 200);
    assert.equal(r.headers["access-control-allow-origin"], "https://someone.github.io");
  });
  await t.test("refuses other origins", async () => {
    const r = await call(handler, { headers: { origin: "https://elsewhere.example" }, body: { question: "hi" } });
    assert.equal(r.code, 403);
  });
  await t.test("rejects empty and over-long questions", async () => {
    assert.equal((await call(handler, { body: { question: "  " } })).code, 400);
    assert.equal((await call(handler, { body: { question: "x".repeat(601) } })).code, 400);
  });
  await t.test("offline without a key", async () => {
    delete process.env.ANTHROPIC_API_KEY;
    const g = await call(handler, { method: "GET" });
    assert.equal(g.payload.configured, false);
    assert.equal((await call(handler, { body: { question: "hi" } })).code, 503);
  });
  mock.close();
});
