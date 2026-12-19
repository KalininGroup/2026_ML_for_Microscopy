// Render the animation in video/anim to PNG frames and an MP4, with an installed Chrome or Edge.
//
//   node render.mjs <output folder> [--fps 30] [--first 0] [--last N] [--scenedir <folder>] [--query "run=h21&tip=network"]
//                   [--browser <chrome.exe or msedge.exe>] [--ffmpeg <ffmpeg.exe>] [--name anim] [--no-video]
//
// Frames and video go to the output folder, never into the repository. Nothing is installed globally:
// run "npm install puppeteer-core" once INSIDE the output folder; the module is loaded from there.
// --scenedir: folder with scene_00001.jpg ... (30 per second, 1690 x 950) to show the scene inside the page;
// without it the scene area is a grey placeholder and join.ps1 lays the scene video over the result.
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

function fail(message) { console.error("ERROR: " + message); process.exit(1); }

const args = process.argv.slice(2);
if (!args.length || args[0].startsWith("--")) fail("first argument must be the output folder");
const out = path.resolve(args[0]);
const opt = { fps: "30", first: "0", last: "", scenedir: "", query: "", browser: "", ffmpeg: "ffmpeg", name: "anim", video: true };
for (let i = 1; i < args.length; i++) {
  const key = args[i].replace(/^--/, "");
  if (key === "no-video") { opt.video = false; continue; }
  if (!(key in opt) || i + 1 >= args.length) fail("unknown or incomplete option " + args[i]);
  opt[key] = args[++i];
}
const fps = Number(opt.fps);
if (!(fps > 0)) fail("--fps must be a positive number");
fs.mkdirSync(out, { recursive: true });

let puppeteer;
try { puppeteer = createRequire(path.join(out, "noop.js"))("puppeteer-core"); }
catch (e) { fail(`puppeteer-core not found in ${out}. Run there once: npm install puppeteer-core\n(${e.message})`); }

const candidates = [opt.browser,
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe",
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe"].filter(Boolean);
const browserPath = candidates.find(p => fs.existsSync(p));
if (!browserPath) fail("no Chrome or Edge found; give one with --browser");

const here = path.dirname(fileURLToPath(import.meta.url));
const page0 = pathToFileURL(path.join(here, "anim", "index.html")).href;
const query = [];
if (opt.scenedir) query.push("scenedir=" + encodeURIComponent(pathToFileURL(path.resolve(opt.scenedir)).href));
if (opt.query) query.push(opt.query);
const url = page0 + (query.length ? "?" + query.join("&") : "");

const started = Date.now();
const browser = await puppeteer.launch({
  executablePath: browserPath, headless: true,
  args: ["--allow-file-access-from-files", "--force-device-scale-factor=1", "--hide-scrollbars", "--disable-gpu"],
  defaultViewport: { width: 1920, height: 1080, deviceScaleFactor: 1 }
});
let count = 0, first = 0, last = 0;
try {
  const page = await browser.newPage();
  const problems = [];
  page.on("pageerror", e => problems.push(String(e)));
  await page.goto(url, { waitUntil: "load" });
  await page.evaluate(() => window.animReady);
  const duration = await page.evaluate(() => window.ANIM.duration);
  first = Number(opt.first) || 0;
  last = opt.last === "" ? Math.round(duration * fps) - 1 : Number(opt.last);
  if (!(last >= first)) fail("--last must not be below --first");
  console.log(`browser ${browserPath}\npage ${url}\nframes ${first} to ${last} at ${fps} per second, into ${out}`);
  for (let i = first; i <= last; i++) {
    await page.evaluate(t => window.renderAt(t), i / fps);
    await page.screenshot({ path: path.join(out, `frame_${String(i).padStart(5, "0")}.png`), type: "png" });
    count++;
    if (count % 150 === 0) console.log(`${count} frames, ${Math.round((Date.now() - started) / 1000)} s`);
  }
  if (problems.length) fail("the page reported errors:\n" + problems.join("\n"));
} finally {
  await browser.close();
}

const missing = [];
for (let i = first; i <= last; i++) if (!fs.existsSync(path.join(out, `frame_${String(i).padStart(5, "0")}.png`))) missing.push(i);
if (missing.length) fail(`${missing.length} frames are missing, first ${missing[0]}`);

if (opt.video) {
  const video = path.join(out, opt.name + ".mp4");
  const r = spawnSync(opt.ffmpeg, ["-y", "-loglevel", "error", "-framerate", String(fps), "-start_number", String(first),
    "-i", path.join(out, "frame_%05d.png"), "-frames:v", String(count), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", video],
    { stdio: "inherit" });
  if (r.error) fail("ffmpeg could not be started: " + r.error.message);
  if (r.status !== 0) fail("ffmpeg ended with code " + r.status);
  if (!fs.existsSync(video) || fs.statSync(video).size === 0) fail("no video was written");
  console.log(`done: ${count} frames, ${(count / fps).toFixed(2)} s, ${video} (${Math.round(fs.statSync(video).size / 1024)} KiB), ${Math.round((Date.now() - started) / 1000)} s of work`);
} else {
  console.log(`done: ${count} frames, ${(count / fps).toFixed(2)} s, no video asked, ${Math.round((Date.now() - started) / 1000)} s of work`);
}
