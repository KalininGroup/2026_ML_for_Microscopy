// Genera slides/s1..s8.html y narration/n1..n8.txt para el video de TRUST-SCAN.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const OUT = path.join(here, "..", "out").replace(/\\/g, "/");
fs.mkdirSync(path.join(here, "slides"), { recursive: true });
fs.mkdirSync(path.join(here, "narration"), { recursive: true });

const css = `
*{box-sizing:border-box;margin:0}
body{width:1920px;height:1080px;background:#0f1b2d;color:#f4f1ea;font-family:'Segoe UI',Arial,sans-serif;padding:90px 120px;position:relative;overflow:hidden}
.tag{position:absolute;top:50px;left:120px;font-size:26px;letter-spacing:3px;color:#f2a65a;text-transform:uppercase}
h1{font-size:96px;line-height:1.05;margin-top:150px;font-weight:700}
h2{font-size:68px;margin-top:70px;font-weight:700;color:#ffffff}
p.sub{font-size:44px;color:#c9d3e3;margin-top:40px;line-height:1.35;max-width:1500px}
ul{margin-top:50px;font-size:46px;line-height:1.5;color:#e7ecf4;padding-left:50px;max-width:1600px}
li{margin-bottom:18px}
.foot{position:absolute;bottom:40px;left:120px;font-size:26px;color:#8ea0bb}
.accent{color:#f2a65a}
img.fig{display:block;margin:30px auto 0 auto;border-radius:10px;background:#fff}
table{border-collapse:collapse;margin-top:50px;font-size:40px;width:100%}
th,td{padding:16px 22px;text-align:right;border-bottom:1px solid #2c3d57}
th:first-child,td:first-child{text-align:left}
th{color:#f2a65a;font-weight:600}
`;
const page = (tag, body) =>
  `<!doctype html><html><head><meta charset="utf-8"><style>${css}</style></head><body><div class="tag">${tag}</div>${body}<div class="foot">TRUST-SCAN · Challenge 1.27 · github.com/BrendaCali/trust-scan</div></body></html>`;
const img = (f, h) => `<img class="fig" src="file:///${OUT}/${f}" style="height:${h}px">`;

const slides = [
  {
    html: page("ML for Microscopy Hackathon 3", `<h1>TRUST-SCAN</h1><p class="sub">Uncertainty-aware inpainting of AFM, PFM, KPFM and STEM images, and uncertainty-guided rescanning.</p><p class="sub accent">Challenge 1.27 · Trust the Fill</p>`),
    text: "Hello. This is TRUST-SCAN, our project for challenge one point twenty-seven, Trust the Fill.",
  },
  {
    html: page("The problem", `<h2>Filling gaps is only half of it</h2><ul><li>Scanning microscopes lose data: skipped lines, scans that stop early, dirt on the tip.</li><li>We also need to know <span class="accent">how much to trust</span> each filled pixel.</li></ul>`),
    text: "Scanning microscopes lose data: skipped lines, scans that stop early, dirt on the tip. Filling those gaps is only half of the problem. We also need to know how much to trust each filled pixel.",
  },
  {
    html: page("The method", `<h2>Four fillers, one calibrated uncertainty</h2><ul><li>Four classical fillers, weighted per dataset and per type of gap.</li><li>Uncertainty from distance to known data, local gradient and disagreement between fillers.</li><li>Calibrated on <span class="accent">synthetic holes in known pixels</span>: nothing is tuned on hidden data.</li></ul>`),
    text: "Our method combines four classical fillers, with weights fitted for each dataset and each type of gap. We predict an uncertainty for every pixel from the distance to known data, the local gradient, and the disagreement between fillers. We calibrate it on synthetic holes cut into known pixels, so nothing is tuned on the hidden data.",
  },
  {
    html: page("Example · AFM height", img("example_afm_height.png", 860)),
    text: "Here is an example on AFM height. On the left, the input with missing pixels. In the middle, the filled image. On the right, the uncertainty, which is higher where the filler had less information.",
  },
  {
    html: page("Official scoring server", `<h2>Coverage at 90% is close to the ideal 0.90</h2><table><tr><th>Dataset</th><th>Images</th><th>NRMSE</th><th>SSIM</th><th>Coverage 90%</th></tr><tr><td>AFM height</td><td>21</td><td>0.026</td><td>0.84</td><td>0.89</td></tr><tr><td>PFM amplitude</td><td>21</td><td>0.060</td><td>0.67</td><td>0.88</td></tr><tr><td>AFM topography</td><td>51</td><td>0.045</td><td>0.72</td><td>0.87</td></tr><tr><td>KPFM</td><td>10</td><td>0.065</td><td>0.62</td><td>0.85</td></tr><tr><td>HAADF-STEM</td><td>19</td><td>0.091</td><td>0.66</td><td>0.87</td></tr></table>`),
    text: "On the official scoring server, we tested all five datasets. The coverage at ninety percent is between zero point eight five and zero point eight nine, close to the ideal zero point nine zero. The error is lowest on AFM height and highest on STEM.",
  },
  {
    html: page("Using the uncertainty", `<h2>Which lines to measure again?</h2>${img("rescan_curves.png", 720)}`),
    text: "We also tested a use for the uncertainty: deciding which scan lines to measure again. Choosing lines by uncertainty lowers the error compared with evenly spaced lines by about ten percent on AFM topography, and by four to six percent on three more datasets. On STEM there is no clear benefit.",
  },
  {
    html: page("Where it fails", `<h2>Honest limits</h2><ul><li>Stopped scans have no nearby data: poor fill, but a large uncertainty, which is the right behavior.</li><li>STEM lattices are hard for a smooth filler.</li><li>Calibration error is still between 0.08 and 0.14.</li></ul>`),
    text: "Where does it fail? Stopped scans have no nearby data, so the fill is poor, but the uncertainty is large there, which is the right behavior. STEM lattices are hard for a smooth filler, and the calibration error is still between point zero eight and point one four.",
  },
  {
    html: page("Open code", `<h1 style="font-size:84px">github.com/BrendaCali/trust-scan</h1><p class="sub">All code, parameters and results are open (MIT). Developed with the assistance of Claude; narration is a synthetic voice.</p><p class="sub accent">Thank you.</p>`),
    text: "All code is open in our repository, github dot com slash BrendaCali slash trust-scan. The code was written with the assistance of Claude, and this narration is a synthetic voice. Thank you.",
  },
];

slides.forEach((s, i) => {
  fs.writeFileSync(path.join(here, "slides", `s${i + 1}.html`), s.html);
  fs.writeFileSync(path.join(here, "narration", `n${i + 1}.txt`), s.text);
});
console.log("slides:", slides.length);
