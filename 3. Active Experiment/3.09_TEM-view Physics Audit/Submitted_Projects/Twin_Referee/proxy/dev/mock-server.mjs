// Runs api/ask.js locally with Claude replaced by a canned reply, to try the page's answer panel without a key or any cost.
//   node proxy/dev/mock-server.mjs          (listens on http://localhost:8787/api/ask)
// Then serve docs/ on port 8000 and set ASK_ENDPOINT in docs/court/config.js to that address. The panel shows the model as
// "mock, no Claude call", so a canned reply cannot be mistaken for a real one.
import http from "node:http";

process.env.ANTHROPIC_API_KEY = "test-key-not-real";
const realFetch = globalThis.fetch;
const CANNED = {
  cc: "TEM-view uses Cc and dE only through the focal spread, 38.83 Å, so every pair on that curve gives the same images [C:focal_spread]. " +
    "The entry reports the focal spread and submits Cc 1.894 mm and dE 0.495 eV, the point with the best expected score [C:Cc, C:dE].\n\n" +
    "With TEM-view as shipped, a calibration of the repaired twin's data puts the focal spread at 93.54 Å, about 2.4 times too large [C:crossexam]. " +
    "This line cites an entry that does not exist [C:nothing] and gives a number that is not in the record, 7.77.",
  other: "The record holds 14 laws; TEM-view as supplied breaks 7 of them and the repaired twin breaks none [T:summary].",
};
globalThis.fetch = async (url, init) => {
  if (!String(url).startsWith("https://api.anthropic.com/")) return realFetch(url, init);
  const body = JSON.parse(init.body);
  const q = body.messages.at(-1).content.toLowerCase();
  await new Promise((r) => setTimeout(r, 700));
  return new Response(JSON.stringify({ model: "mock, no Claude call", stop_reason: "end_turn", usage: {},
    content: [{ type: "text", text: /\bcc\b|\bde\b/.test(q) ? CANNED.cc : CANNED.other }] }), { status: 200 });
};
const { default: handler } = await import("../api/ask.js");
http.createServer(handler).listen(8787, () => console.log("mock ask server on http://localhost:8787/api/ask"));
