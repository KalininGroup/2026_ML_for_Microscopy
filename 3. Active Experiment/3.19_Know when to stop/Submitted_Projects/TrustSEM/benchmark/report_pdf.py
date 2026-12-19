# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Composes the 2-page report (A4) with HTML + headless Firefox and saves it as submission/TrustSEM-summary.pdf.
Sober style: almost everything in greys, one rust-red accent, black headings, tables without grid. The numbers come from the saved
CSVs (see SUMMARY_EN.md for the same text in Markdown). Usage: python benchmark/report_pdf.py"""
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
E = RAIZ / "submission"
ESCALA = 2.4
CSS = """
*{box-sizing:border-box} html,body{margin:0;padding:0;background:#fff;width:%(W)spx;height:%(H)spx;overflow:hidden}
body{font-family:'Bitstream Charter','Noto Serif','DejaVu Serif',serif;font-size:8.7pt;line-height:1.33;color:#333}
.pagina{width:794px;height:1123px;padding:52px 64px 44px;position:relative;overflow:hidden;transform:scale(%(esc)s);transform-origin:0 0}
.kicker{font-family:'Liberation Sans',Arial,sans-serif;font-size:7.2pt;letter-spacing:.09em;color:#A33D2D;text-transform:uppercase;margin:0 0 5px}
h1{font-size:21pt;line-height:1.08;margin:0;color:#171717;font-weight:700;letter-spacing:-.01em}
.sub{font-size:11.2pt;color:#171717;margin:4px 0 6px;font-style:italic}
.autores{font-family:'Liberation Sans',Arial,sans-serif;font-size:7.6pt;color:#737373;margin:0 0 7px}
hr{border:0;border-top:.8px solid #171717;margin:5px 0 7px}
h2{font-family:'Liberation Sans',Arial,sans-serif;font-size:8.6pt;font-weight:700;color:#171717;margin:7px 0 2px;letter-spacing:.01em}
p{margin:0 0 4px;text-align:justify;hyphens:auto} .cols{column-count:2;column-gap:22px}
.cols p,.cols h2{break-inside:avoid-column} h2{break-after:avoid;page-break-after:avoid}
.res{font-size:8.9pt;line-height:1.36;color:#171717}
.fig{margin:6px 0 3px} .fig img{width:100%%;display:block}
.cap{font-family:'Liberation Sans',Arial,sans-serif;font-size:7pt;line-height:1.3;color:#555;margin:2px 0 7px;text-align:left}
.cap b{color:#171717}
table{border-collapse:collapse;width:100%%;font-family:'Liberation Sans',Arial,sans-serif;font-size:7.8pt;margin:3px 0 2px;color:#171717}
th{font-weight:700;text-align:right;padding:2px 6px;border-top:1px solid #171717;border-bottom:.6px solid #171717}
td{text-align:right;padding:1.6px 6px} th:first-child,td:first-child{text-align:left}
tr.fin td{border-bottom:1px solid #171717} .oxido{color:#A33D2D;font-weight:700} b{color:#171717}
.nota{font-family:'Liberation Sans',Arial,sans-serif;font-size:6.9pt;color:#555;margin:2px 0 4px}
.pie{position:absolute;left:64px;right:64px;bottom:20px;font-family:'Liberation Sans',Arial,sans-serif;font-size:6.6pt;color:#737373;border-top:.6px solid #D4D4D4;padding-top:4px;display:flex;justify-content:space-between}

.bloque{break-inside:avoid}
code{font-family:'DejaVu Sans Mono',monospace;font-size:6.9pt}
""" % {"esc": ESCALA, "W": int(794 * ESCALA), "H": int(1123 * ESCALA)}

P1 = """
<p class="kicker">Machine Learning for Microscopy Hackathon 3 &nbsp;·&nbsp; Challenge 3.19 &nbsp;·&nbsp; Know when to stop</p>
<h1>TrustSEM</h1>
<p class="sub">When a better image does not mean a better measurement</p>
<p class="autores">IEQ369 · SaulCr0c0 · ErikaCA99 &nbsp;—&nbsp; github.com/IEQ369/TrustSEM</p>
<hr>
<p class="res"><b>Abstract.</b> We estimate the eutectic-carbide area fraction of high-chromium cast iron from a cheap back-scattered-electron (BSE) view
and ask when a 25&times; more expensive view, or abstention, is warranted. A pixel random forest on 14 multiscale features reaches
<b>11.8 pp</b> held-out error against 14.3 pp for the training-mean constant, a modest gain on 3 specimens that is not independent. The expensive view lowers the mean by only
0.7 pp: it improves six regions and worsens six. Predictions follow the training specimens more than the image, and none of more than 45 stop signals we tested
survived confirmation on unseen images. We report this negative result, its failure modes and the imaging physics behind them.</p>
<div class="fig"><img src="figA_micrographs.png" style="width:66%;margin:0 auto"></div>
<p class="cap"><b>Fig. 1 | One region, three views.</b> Q980 9 h, detail, Vilella etch (BSE low and high dwell aligned to 0–1 px). The reference mask marks only the large grey
eutectic carbides (19.3 %); the many small bright particles in the matrix are not in the mask. The forest predicted 41.2 % from the cheap view (error 21.8 pp) and 37.8 % from the expensive view (18.5 pp).</p>
<div class="cols">
<h2>1&nbsp; Problem and data</h2>
<p>Twelve regions (3 specimens &times; 2 fields &times; 2 etchants) are imaged with SE and BSE at a cheap dwell (0.3 or 0.5 &micro;s) and an expensive one (10 &micro;s); reference masks are approximate.
In BSE the Cr-rich carbides look darker than the iron matrix (lower mean atomic number), but grey levels differ between regions. Cost is a proxy (dwell &times; pixels).
The full dataset holds the <b>same 12 fields</b> imaged under about 64 conditions each, so it supports comparing acquisition settings, not generalising to new material.</p>
<h2>2&nbsp; Method and protocol</h2>
<p>Each pixel of the cheap BSE view is described by 14 multiscale features (grey level, smoothed levels, gradients, curvature, local variance and range), each replaced by its rank inside its own image
to resist brightness shifts. A 120-tree forest (depth 16, balanced, 8000 pixels per image, seed 12345) gives a carbide probability; the fraction is the share above 0.5 and the mean of 4p(1&minus;p) is a risk score.
We train on two specimens and test on the third; this run was fixed in writing and executed once, but development had already rotated all three specimens, so it is <b>not independent</b>.
Reliability signals were judged on an internal bench (train on one specimen, test on two) against random abstention <i>within</i> each specimen.</p>
</div>
<p class="cap" style="margin-top:6px"><b>Table 1 | Held-out fraction error (pp, mean absolute; lower is better), 100&nbsp;% coverage.</b></p>
<table>
<tr><th>Method</th><th>AsCast</th><th>Q980 0 h</th><th>Q980 9 h</th><th>Mean</th><th>Cost per region</th></tr>
<tr><td>Constant (training mean)</td><td>17.91</td><td>8.33</td><td>16.53</td><td>14.26</td><td>0.42 M</td></tr>
<tr><td><b>Random forest, cheap view</b></td><td>14.85</td><td>4.53</td><td>16.07</td><td><b>11.82</b></td><td>0.42 M</td></tr>
<tr><td>Random forest, expensive view</td><td>17.04</td><td>3.74</td><td>12.61</td><td>11.13</td><td>10.49 M</td></tr>
<tr class="fin"><td>Unsupervised clustering (secondary)</td><td>19.38</td><td>10.42</td><td>6.21</td><td>12.01</td><td>0.42 M</td></tr>
</table>
<p class="nota">Starter controls (Otsu): always cheap 15.67, always expensive 14.41, random upgrade 14.43, quality gate 15.09, quality gate with abstention 35.33 (accepts 4 of 12). Cost proxy: dwell &times; pixels.</p>
<div class="fig"><img src="fig1_error_cost_coverage.png"></div>
<p class="cap"><b>Fig. 2 | Error, cost and coverage.</b> (a) Held-out error against cost with the starter controls and random upgrades of our forest (grey band, &plusmn;1 s.d.). (b, c) Internal tests: error and wrong stops (&gt;5&nbsp;pp) of the accepted answers when abstaining on the riskiest; grey band is random abstention (5–95&nbsp;%). Neither signal leaves the band.</p>
"""

P2 = """
<div class="fig"><img src="figC_paired_prediction.png" style="width:82%;margin:0 auto"></div>
<p class="cap"><b>Fig. 3 | What the measurement gets right and wrong.</b> (a) Held-out error with the cheap (open) and expensive (filled) view for each region; the expensive view improves six regions and worsens six, 0.69 pp on average at about 25&times; the cost. (b) Predicted against true fraction: predictions span 26–42&nbsp;% while the truth spans 19–62&nbsp;%; only 3 of 12 regions are within 5&nbsp;pp (Pearson &minus;0.31). Confident error: AsCast detail, Nital, predicted 27.6&nbsp;% against a true 62.0&nbsp;% with a risk value at the median.</p>
<p class="cap" style="margin-bottom:2px"><b>Table 2 | Per specimen: measurement and decision policy.</b> Held-out error and IoU are for the frozen cheap-view forest; the policy columns are from the internal bench (8 rows per specimen, trained on one specimen), where accepting everything gives 13.96 pp.</p>
<table>
<tr><th>Specimen</th><th>Held-out error (pp)</th><th>IoU within / across</th><th>Accept at once / extra view / abstain</th><th>Accepted error (pp)</th><th>Wrong stops (&gt;5 pp)</th></tr>
<tr><td>AsCast</td><td>14.85</td><td>0.69 / 0.57</td><td>6 / 2 / 1</td><td>17.78</td><td>7 of 7</td></tr>
<tr><td>Q980 0 h</td><td>4.53</td><td>0.70 / 0.65</td><td>4 / 4 / 4</td><td>8.38</td><td>3 of 4</td></tr>
<tr class="fin"><td>Q980 9 h</td><td>16.07</td><td>0.67 / 0.54</td><td>0 / 8 / 6</td><td>14.22</td><td>1 of 2</td></tr>
<tr class="fin"><td><b>All</b></td><td><b>11.82</b></td><td><b>0.69 / 0.59</b></td><td><b>10 / 14 / 11</b></td><td><b>14.34</b></td><td><b>11 of 13</b></td></tr>
</table>
<p class="nota">Extra views are requested before accepting or abstaining, so the second and third counts overlap.</p>
<div class="cols">
<h2>3&nbsp; Can it know when to stop?</h2>
<p>Not with what we tested. Rejecting the riskier half by forest ambiguity gives 12.4 against 14.0 pp at random on the cheap view, not distinguishable; on the expensive view it reaches 8.2 against 13.2 pp but mostly by picking the easy specimen.
Two signals looked real on the internal bench, the ambiguity of an extended model and later the disagreement among the 120 trees (3 of 4 seeds, <i>p</i>&nbsp;&lt;&nbsp;0.05). Each was tried on 24 images that played no part in choosing it (same specimens, 5 and 20&nbsp;kV): gains of 0.9 pp
(<i>p</i>&nbsp;=&nbsp;0.22) and &minus;0.02 pp (<i>p</i>&nbsp;=&nbsp;0.53). <b>Neither confirmed.</b> More than 45 signals were tried in total (disagreement, stability, shape, histogram, etch and dwell, calibration, grey-tone separability and more).</p>
<p>We implemented the three decisions (accept, buy the expensive view, abstain) with preregistered thresholds: 54&nbsp;% coverage, accepted error 14.3 pp against 14.0 accepting everything and 13.8 deciding at random (<i>p</i>&nbsp;=&nbsp;0.67): we detected no difference, and with so few images a modest effect cannot be excluded. The rule runs but is <b>experimental and not validated</b>.
Our reported measurement therefore accepts everything (9 of 12 held-out answers exceed 5&nbsp;pp) and the risk value is not presented as a confidence. Even an oracle keeping the best 7 of 12 regions would still leave 4 of 7 above 5&nbsp;pp.</p>
<h2>4&nbsp; Why: the number follows the training specimens</h2>
<p>Inside a held-out specimen the predictions vary 0.2 times as much as the truth. Rank-normalising each feature inside its image was meant to resist brightness shifts and also appears to flatten predictions; removing it moved them the wrong way (error 14.0 to 19.1 pp).
Adding unranked features tracked regions better (correlation 0.62 against 0.25) but worsened AsCast (16.0 to 19.8 pp). A frozen ResNet18 pretrained on microscopy (MicroNet) with the same forest failed the adoption rule (19.66 against 13.96 pp); since the encoder and the normalisation changed together, this does not rule out transfer learning.</p>
<h2>5&nbsp; Imaging physics (exploratory)</h2>
<p>Counting dark pixels with reference masks, the error is 10.7 pp in BSE (atomic-number contrast) against 28.4 in SE and 32.1 in InLens (topography), and in BSE it falls with voltage (5 / 10 / 20&nbsp;kV: 18.9 / 12.4 / 5.0 pp; 20 kV beats 5 kV in 88&nbsp;% of 86 paired images).
<b>Our forest does not share that gain</b>: on all 277 BSE images of each held-out specimen its error is flat (12.1 / 11.5 / 12.7 pp), with specimen bias dominating. Two failure modes appear: etch grooves around carbides (AsCast) and a rough dark matrix in the quenched specimens.</p>
<h2>6&nbsp; Limitations and conclusion</h2>
<p>Three specimens and twelve fields: every difference is descriptive. The held-out run is not independent, the physics analysis used reference masks, and 82 internal bench runs were logged (10 for the delivered method, above our own limit of 5), so an isolated good result may be luck.
<b>We did not find a validated rule for when to stop.</b> What we can state is that a costlier image is not a better measurement here, that the bottleneck is the measurement itself rather than the stop rule, and where it fails.</p>
</div>
"""
PIE = '<div class="pie"><span>TrustSEM · Challenge 3.19 · github.com/IEQ369/TrustSEM</span><span>%s</span></div>'
CREDITOS = ('<p class="nota"><b>Data</b> HCCI SEM dataset, Bachmann, Stiefel, M&uuml;ller &amp; M&uuml;cklich, Zenodo 10.5281/zenodo.21931379, CC BY 4.0; starter code DL4EM/michack3-reliable-sem. '
            '<b>Reference</b> MicroNet pretrained encoders, npj Computational Materials (2022), doi:10.1038/s41524-022-00878-5. '
            '<b>AI use</b> Code and analysis were produced with AI assistants (Claude Code and Claude Fable; candidates and reviews from OpenAI, Xiaomi MiMo, DeepSeek, NVIDIA and ChatGPT models). '
            '<b>Reproduce</b> <code>archive/notebook_16dec/TrustSEM.ipynb</code> at tag <code>v1.0-submission</code>.</p>')


def main():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "perfil").mkdir()
    imagenes = []
    for i, cuerpo in enumerate((P1, P2), 1):
        cuerpo = cuerpo.replace('src="', f'src="{E}/')
        cuerpo = re.sub(r'(<h2>.*?</h2>\s*<p>.*?</p>)', r'<div class="bloque">\1</div>', cuerpo, flags=re.S)
        extra = CREDITOS if i == 2 else ""
        (tmp / f"p{i}.html").write_text(f'<html lang="en"><head><meta charset="utf-8"><style>{CSS}</style></head><body><div class="pagina">{cuerpo}{extra}{PIE % f"{i} / 2"}</div></body></html>')
        png = tmp / f"p{i}.png"
        subprocess.run(["firefox", "--headless", "--no-remote", "--profile", str(tmp / "perfil"), f"--window-size={int(794 * ESCALA)},{int(1123 * ESCALA)}",
                        "--screenshot", str(png), f"file://{tmp / f'p{i}.html'}"], capture_output=True, timeout=180)
        imagenes.append(Image.open(png).convert("RGB"))
        imagenes[-1].save(tmp / f"vista{i}.png")
    destino = E / "TrustSEM-summary.pdf"
    imagenes[0].save(destino, "PDF", resolution=imagenes[0].width / 8.27, save_all=True, append_images=imagenes[1:])
    print("PDF:", destino, f"{destino.stat().st_size / 1e6:.2f} MB", imagenes[0].size, "vistas en", tmp)


if __name__ == "__main__":
    main()
