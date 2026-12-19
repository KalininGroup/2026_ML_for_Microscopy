(() => {
  const $ = id => document.getElementById(id);
  const cv = $("cv"), ctx = cv.getContext("2d"), S = cv.width;
  const names = { au: ["Gold", "Au", 4.078, "fcc"], si: ["Silicon", "Si", 5.431, "diamond"], sto: ["SrTiO<sub>3</sub>", "SrTiO<sub>3</sub>", 3.905, "sc"] };
  let part = "ctf", index = 0, pic = new Image();

  // Relativistic electron wavelength in Å (as in Part_A/ctf_tools.py).
  const wavelength = kV => 12.2643 / Math.sqrt(kV * 1e3 * (1 + 0.978476e-6 * kV * 1e3));

  // CTF zeros: where chi/pi crosses a whole number (same convention as ctf_tools.ctf_phase).
  function ctfRings(c) {
    const n = 224, lam = wavelength(c.kV), cs = c.cs * 1e7, ang = c.ang * Math.PI / 180;
    const order = new Int16Array(S * S), inside = new Uint8Array(S * S);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      // canvas pixel -> image pixel; zero frequency sits at index n/2
      const ix = (x + .5) * n / S - .5 - n / 2, iy = (y + .5) * n / S - .5 - n / 2;
      const k = Math.hypot(ix, iy) / (n * c.px), th = Math.atan2(iy, ix);
      const df = 10 * (c.df + c.a * Math.cos(2 * (th - ang)));
      const i = y * S + x;
      order[i] = Math.floor(lam * df * k * k + .5 * cs * lam ** 3 * k ** 4);
      inside[i] = k > .02 && k < .5 / c.px && ix >= 0;   // right half only, so the data stays visible
    }
    ctx.fillStyle = "#f47230";
    for (let y = 0; y < S - 1; y++) for (let x = 0; x < S - 1; x++) {
      const i = y * S + x;
      if (inside[i] && (order[i] !== order[i + 1] || order[i] !== order[i + S])) ctx.fillRect(x, y, 2, 2);
    }
  }

  // Allowed reflections for each crystal (as in Part_B_Notebook.ipynb).
  function allowedN(kind) {
    const out = new Set();
    for (let h = 0; h < 10; h++) for (let k = 0; k <= h; k++) for (let l = 0; l <= k; l++) {
      const N = h * h + k * k + l * l;
      if (!N || (kind !== "sc" && new Set([h % 2, k % 2, l % 2]).size > 1)) continue;
      if (kind === "diamond" && h % 2 === 0 && (h + k + l) % 4 === 2) continue;
      out.add(N);
    }
    return [...out].sort((a, b) => a - b);
  }

  function diffractionRings(c) {
    const scale = S / 256;
    ctx.strokeStyle = "#f47230"; ctx.lineWidth = 1.5;
    for (const N of allowedN(names[c.spec][3])) {
      const r = Math.sqrt(N) / c.a / c.k;       // radius in pattern pixels
      if (r > 128) break;
      ctx.beginPath(); ctx.arc(S / 2, S / 2, r * scale, -Math.PI / 2, Math.PI / 2); ctx.stroke();
    }
  }

  function draw() {
    const c = CASES[part][index];
    if (!pic.complete || !pic.naturalWidth) return;
    ctx.imageSmoothingEnabled = part === "ctf";
    ctx.drawImage(pic, 0, 0, S, S);
    if ($("rings").checked) (part === "ctf" ? ctfRings : diffractionRings)(c);
  }

  function show() {
    const c = CASES[part][index], isCtf = part === "ctf";
    $("case").value = index;
    $("imgfig").hidden = !isCtf;
    document.querySelector(".views").classList.toggle("single", !isCtf);
    ctx.clearRect(0, 0, S, S);
    pic = new Image(); pic.onload = draw;
    pic.src = `img/${c.id}${isCtf ? "-ps" : ""}.jpg`;
    if (isCtf) { $("img").src = `img/${c.id}.jpg`; $("img").alt = `Simulated TEM image ${c.id}`; }
    $("cvcap").textContent = isCtf
      ? "Its power spectrum. Rings on the right half mark the predicted CTF zeros."
      : "The pattern, log scale. Arcs on the right half mark the allowed reflections.";
    cv.setAttribute("aria-label", `${isCtf ? "Power spectrum" : "Diffraction pattern"} of ${c.id} with predicted rings`);
    const dose = c.dose === "noise-free" ? "Noise-free" : `${c.dose} e<sup>−</sup>/px`;
    const rows = isCtf
      ? [["Defocus", `${c.df.toFixed(2).replace("-", "−")} nm`], ["Astigmatism", `${c.a.toFixed(2)} nm`], ["Angle", `${c.ang.toFixed(1)}°`], ["Dose", dose]]
      : [["Specimen", names[c.spec][0]], ["Lattice parameter", `${c.a.toFixed(4)} Å`], ["Camera length", `${c.cl} mm`], ["Dose", dose]];
    $("readout").innerHTML = rows.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  }

  function setPart(p) {
    part = p; index = 0;
    document.querySelectorAll("[data-part]").forEach(b => b.setAttribute("aria-pressed", b.dataset.part === p));
    $("case").replaceChildren(...CASES[p].map((c, i) => new Option(c.id, i)));
    show();
  }

  const step = d => { index = (index + d + CASES[part].length) % CASES[part].length; show(); };
  document.querySelectorAll("[data-part]").forEach(b => b.onclick = () => setPart(b.dataset.part));
  $("prev").onclick = () => step(-1);
  $("next").onclick = () => step(1);
  $("case").onchange = e => { index = +e.target.value; show(); };
  $("rings").onchange = draw;
  setPart("ctf");
})();
