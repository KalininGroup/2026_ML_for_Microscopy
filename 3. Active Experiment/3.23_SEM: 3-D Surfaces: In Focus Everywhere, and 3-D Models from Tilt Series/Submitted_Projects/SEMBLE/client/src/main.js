// Router. The job lives in the URL (#/job/<id>), so a reload or a second tab shows the same thing.
// The only thing kept in memory is the file chosen on the start screen (a File cannot go in a URL).
import "./style.css";
import { health } from "./api.js";
import { icons } from "./icons.js";
import { showStart } from "./start.js";
import { pending } from "./state.js";
import { showResults } from "./results.js";
import { showSettings } from "./settings.js";
import { showBenchStart } from "./bench-start.js";
import { showBenchResults } from "./bench-results.js";
import { showSem } from "./sem.js";
import { logoFull, NAME, TAGLINE } from "./brand.js";

const app = document.getElementById("app");

let dispose = null; // stops polling and frees the 3D viewer of the screen being left

function route() {
  if (dispose) { dispose(); dispose = null; }
  const hash = location.hash.replace(/^#/, "") || "/";
  const job = hash.match(/^\/job\/([A-Za-z0-9]+)$/);
  const run = hash.match(/^\/run\/([A-Za-z0-9_-]+)$/);
  const sem = hash.match(/^\/sem\/(s2|s3)$/);
  const bench = hash === "/run" || run;
  const stepNow = hash === "/settings" ? 2 : job ? 3 : 1;
  for (const n of [1, 2, 3]) document.getElementById("step-" + n).classList.toggle("active", !bench && n === stepNow);
  document.getElementById("nav-bench").classList.toggle("active", !!bench);
  // Step 2 can be opened only once a zip is chosen (the file lives in memory, not in the URL).
  document.getElementById("step-2").classList.toggle("disabled", !pending.file);
  if (bench) {
    document.title = "SEMBLE: bench";
    if (run) dispose = showBenchResults(app, run[1]);
    else showBenchStart(app);
  } else if (sem) {
    dispose = showSem(app, sem[1]);
  } else if (hash === "/settings") {
    dispose = showSettings(app);
  } else if (job) {
    dispose = showResults(app, job[1]);
  } else {
    dispose = showStart(app);
  }
}

async function checkServer() {
  const el = document.getElementById("server-state");
  try {
    await health();
    el.textContent = "server: ok";
    el.className = "";
  } catch (e) {
    el.textContent = "server: " + e.message;
    el.className = "bad";
  }
}

// The title is a link to the upload page. Clicking it there again starts a fresh upload screen.
const brand = document.getElementById("brand");
brand.innerHTML = `<a href="#/" class="brand-link" title="${NAME}: ${TAGLINE}. Back to upload" aria-label="${NAME}, back to upload">${logoFull()}</a>`;
brand.querySelector("a").addEventListener("click", (e) => {
  const here = location.hash.replace(/^#/, "") || "/";
  if (here === "/") { e.preventDefault(); route(); }
});
window.addEventListener("hashchange", route);
// Light / dark switch. The choice is saved in this browser; the first visit follows the system setting (index.html).
const themeBtn = document.createElement("button");
themeBtn.type = "button";
themeBtn.className = "theme-toggle";
document.querySelector("header").appendChild(themeBtn);
function paintThemeButton() {
  const dark = document.documentElement.dataset.theme === "dark";
  themeBtn.innerHTML = dark ? `${icons.sun} Light` : `${icons.moon} Dark`;
  themeBtn.title = dark ? "Switch to the light theme" : "Switch to the dark theme";
  themeBtn.setAttribute("aria-pressed", String(dark));
}
themeBtn.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch (e) { /* private mode: the choice just is not saved */ }
  paintThemeButton();
});
paintThemeButton();

checkServer();
route();
