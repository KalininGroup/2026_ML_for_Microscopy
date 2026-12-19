// Write the pictograms of the submission video as PNG files with a transparent background, into this folder.
//
//   node results/report_grill/pictograms/export.mjs [--browser <chrome.exe or msedge.exe>]
//
// The drawing is done by video/anim/anim.js itself, loaded by export.html beside this file; nothing in video/ is
// changed. Needs an installed Chrome or Edge and nothing else (no npm package). Each picture is a screenshot of a
// headless browser window that has exactly the size of the pictogram; the size is checked in the written file.
import { fileURLToPath, pathToFileURL } from "node:url";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

function fail(message) { console.error("ERROR: " + message); process.exit(1); }

const here = path.dirname(fileURLToPath(import.meta.url));
const at = process.argv.indexOf("--browser");
const candidates = [at > 0 ? process.argv[at + 1] : "",
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe"].filter(Boolean);
const browser = candidates.find(p => fs.existsSync(p));
if (!browser) fail("no Chrome or Edge found; give one with --browser");

const page = pathToFileURL(path.join(here, "export.html")).href;
const profile = fs.mkdtempSync(path.join(os.tmpdir(), "pictograms-"));      // own profile: an open browser is not touched
const common = ["--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", "--no-first-run",
  "--allow-file-access-from-files", "--default-background-color=00000000", "--user-data-dir=" + profile];
const run = extra => spawnSync(browser, [...common, ...extra], { encoding: "utf8", maxBuffer: 1 << 26 });

try {
  const dom = run(["--dump-dom", page + "?sizes=1"]);
  const found = /<pre id="sizes">([^<]*)<\/pre>/.exec(dom.stdout || "");
  if (!found) fail("the page gave no sizes:\n" + (dom.stderr || "").slice(-2000));
  const sizes = JSON.parse(found[1].replace(/&quot;/g, '"'));
  for (const [name, [w, h]] of Object.entries(sizes)) {
    const file = path.join(here, name + ".png");
    fs.rmSync(file, { force: true });
    run([`--window-size=${w},${h}`, "--screenshot=" + file, page + "?item=" + name]);
    if (!fs.existsSync(file)) fail("no picture written for " + name);
    const head = fs.readFileSync(file).subarray(0, 26);                      // PNG: width and height at bytes 16 and 20, colour type at 25
    const got = [head.readUInt32BE(16), head.readUInt32BE(20)];
    if (got[0] !== w || got[1] !== h) fail(`${name}.png is ${got[0]} x ${got[1]}, wanted ${w} x ${h}`);
    if (head[25] !== 6) fail(`${name}.png has no transparency (colour type ${head[25]})`);
    console.log(`${name}.png  ${w} x ${h}`);
  }
  console.log("all pictures written");
} finally {
  try { fs.rmSync(profile, { recursive: true, force: true }); } catch { /* the browser may still hold a file; the temp folder is harmless */ }
}
