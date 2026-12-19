// Compile from the repository root with typst compile report.typ Beyond_the_First_Neighbour.pdf
#let ink = rgb("#142d40")
#let teal = rgb("#006c65")
#let mint = rgb("#e7f4f1")
#let rust = rgb("#b04524")
#let gray = rgb("#465f70")
#let rule = rgb("#c6d5db")
#let authors = ("Ehtesham Anwar", "Soham Pal")
#set document(title: "Beyond the First Neighbour: How Far Must a Learned Descriptor Look?", author: authors)
#set text(font: ("Source Sans Pro", "Libertinus Serif"), size: 10.8pt, fill: ink, lang: "en", region: "GB")
#set par(leading: 4.3pt, spacing: 8pt, justify: false)
#set page(paper: "us-letter", margin: (x: 40pt, top: 48pt, bottom: 43pt),
  header: [
    #set text(size: 8.6pt, weight: "bold", tracking: .75pt, fill: teal)
    MICROSCOPY HACKATHON 2026 #h(1fr) CHALLENGE 2.6  /  ATOMIC DESCRIPTORS
    #v(-2pt)
    #line(length: 100%, stroke: .8pt + teal)
  ],
  footer: [
    #line(length: 100%, stroke: .5pt + rule)
    #v(-2pt)
    #set text(size: 8.6pt, fill: gray)
    Team Disorder   ·   Beyond the First Neighbour #h(1fr) #context counter(page).display("01")   /   02
  ])
#let section(body) = block(above: 11pt, below: 5pt,
  text(size: 14pt, weight: "bold", fill: teal, body))
#let note(body) = block(above: 4pt, below: 5pt, text(size: 9.4pt, fill: gray, body))
#let lead(body) = block(fill: mint, inset: (x: 11pt, y: 8pt), width: 100%, stroke: (left: 2.5pt + teal),
  text(size: 11.3pt, body))
#let header(body) = text(fill: gray, weight: "semibold", size: 9.5pt, body)
#let good(body) = table.cell(fill: mint, text(weight: "bold", fill: teal, body))
#set table(stroke: (x, y) => (bottom: .5pt + rule), inset: (x: 5pt, y: 4pt))

// Show the cross and one representative displacement for each family.
#let stencil(y, x) = grid(
  columns: (4.6pt,) * 5, rows: (4.6pt,) * 5, align: center + horizon,
  ..range(25).map(i => {
    let dx = calc.rem(i, 5) - 1
    let dy = calc.div-euclid(i, 5) - 1
    let pair = dx == x and dy == y
    let core = dx == 0 and dy == 0
    circle(radius: if pair or core { 2.15pt } else { 1.45pt },
      fill: if pair { rust } else if core { ink } else if calc.abs(dx) + calc.abs(dy) == 1 { teal } else { rule })
  }))

#text(size: 26pt, weight: "bold")[Beyond the First Neighbour]
#v(-2pt)
#text(size: 17pt, fill: teal, weight: "semibold")[How Far Must a Learned Descriptor Look?]
#v(1pt)
#text(size: 10.5pt, weight: "semibold")[#authors.join("   ·   ")]
#v(2pt)
#lead[Extending the window to include a knight’s move raised accuracy from *52% to 86%*. When only the image noise changed, we could keep the learned descriptor and update the reference simulations.]

#section[What the first-neighbour cross can see]
Can we infer atomic interactions from a noisy image without specifying the relevant neighbours in advance? The inverse Ising problem links local configurations to interaction strengths #box[\[1, 3\]]. The challenge codebook #box[\[2\]] groups a central atom and its four neighbours into 12 patterns under rotations and reflections. Two arms can form a diagonal pair. No two sites in the cross form a knight’s move (2, 1), although indirect correlations can still carry its signal.

We simulated 30 × 30 periodic lattices at 45% bright sites. Swaps preserve composition. The energy in units of #box[$k_B T$] counts unlike bonds weighted by a nearest-neighbour coupling and one hidden coupling. We rendered scanning tunnelling microscopy (STM) images and projected each registered tile onto a mean atomic profile learned from unlabelled images. The closest simulated reference mean predicts the hidden coupling’s sign (negative, zero or positive). Chance accuracy is 33%.

#section[The gain appears when the window includes the hidden pair]
#table(columns: (34pt, 1fr, 63pt, 63pt, 63pt, 63pt), align: (x, y) => if x == 1 { left + horizon } else { center + horizon },
  [], header[Hidden pair (row, column)], header[12 bins], header[Reach 1], header[Reach 2], header[Reach 3],
  stencil(1,1), [Diagonal (1, 1)], [94%], good[96%], [94%], [92%],
  stencil(2,1), [Knight’s move (2, 1)], [67%], [52%], good[86%], [87%],
  stencil(3,1), [Long jump (3, 1)], [44%], [41%], [49%], good[83%],
)
#note[*Table 1.* Mean accuracy over two seeds at noise σ = 0.12. Orange marks a partner of the dark centre. Reach is the maximum displacement along either axis. Shading marks the first reach that directly includes the pair. Each reach uses all distinct pair correlations up to that distance.]

*Sensitivity.* In a separate presence test, learned directions reached 80% accuracy at a total knight coupling near 0.45, compared with 0.58 for pair correlations. The 12 bins stayed below 80% through 1.0. Total coupling is the magnitude per bond times the number of neighbours in the hidden class.

*Baselines and cost.* For the knight’s move, frozen k-means codebooks of 3 × 3 atom windows scored 42% with 12 clusters and 50% with 100. Extracting reach-2 correlations took 0.52 ms per image, compared with 0.58 ms for 12 bins and 6.3–7.3 ms for k-means on the original benchmark machine. For intermediate couplings withheld from ridge regression, reach-2 correlations gave #box[$R^2 = 0.72$] versus 0.35 for 12 bins.

#section[Which neighbours carry the signal?]
#let maps = (json("results/H_seed0.json"), json("results/H_seed1.json"))
#let heatmap(key, title) = {
  let change = range(12).map(i => calc.abs(maps.map(m => m.at("0.12|" + key + "|+").at(i)).sum()/2))
  let peak = calc.max(..change)
  stack(dir: ttb, spacing: 4pt, header(title), grid(
    columns: (14pt,) * 5, rows: (14pt,) * 5, gutter: 1pt,
    ..range(25).map(i => {
      let k = calc.abs(i - 12)
      let partner = k in (3, 7, 9, 11)
      let intensity = if k == 0 { 0 } else { change.at(k - 1)/peak }
      rect(width: 14pt, height: 14pt,
        fill: if k == 0 { ink } else { color.mix((mint, 1 - intensity), (teal, intensity)) },
        stroke: if partner { .9pt + ink } else { none })
    })))
}
#grid(columns: (85pt, 85pt, 1fr), gutter: 10pt,
  heatmap("corr", "Correlations"), heatmap("weights", "Ridge weights"),
  [We predicted each site from the surrounding 24 sites with ridge regression. Across both signs of the added interaction, the four distinct knight offsets accounted for *72%* of the absolute change in regression weights and *52%* of the change in correlations.

  #note[*Figure 1.* Absolute change for a +0.12 knight coupling, scaled to each map’s maximum. Darker cells indicate larger changes. Outlines mark knight offsets around the central site.]]
)
*Symmetry.* Pair correlations identified the stronger axis in 100% of horizontal versus vertical tests, compared with 54% for the rotation-invariant bins. The mean horizontal and vertical regression weights were 0.115 and 0.104 for equal interactions and 0.176 and 0.038 for unequal interactions.

*Changing the interaction.* We projected the correlations onto directions learned by singular value decomposition of the centred regression weights. Transferring the hard filter between diagonal and knight families scored 53–58%. Refitting it on unlabelled target images restored 91–95% at σ = 0.12. At σ = 0.30, the knight score fell to 61 ± 16% across the two seeds.

#pagebreak()
#text(size: 22pt, weight: "bold")[Which signals survive image noise?]
#v(2pt)
We repeated the classification test at *31 noise levels* from σ = 0 to 0.60 in steps of 0.02, using 24 new simulation seeds each for diagonal and knight interactions. Each seed supplied 54 unlabelled fitting images, 54 labelled references and 90 independent test images. We reused each lattice and scaled the same Gaussian noise draw across levels.

#section[Replacing a cutoff with a continuous weight]
For each singular value $s_k$, the original filter keeps a direction only if $s_k > tau$. We set $tau$ to 1.25 times the 95th percentile of the largest singular value from 50 within-image shuffles. The soft filter scales each projected coordinate by #box[$s_k^2 / (s_k^2 + tau^2)$]. At the cutoff it retains half the amplitude, avoiding an abrupt loss of information.

#let runs = csv("results/noise_sweep.csv", row-type: dictionary).filter(r => r.family == "knight")
#let series(key, spread) = range(31).map(i => {
  let vals = runs.filter(r => calc.round(float(r.noise)*100) == 2*i).map(r => 100 * int(r.at(key)) / int(r.trials))
  assert(vals.len() == 24)
  let mean = vals.sum()/vals.len()
  if spread { calc.sqrt(vals.map(x => (x - mean)*(x - mean)).sum()/23) } else { mean }
})
#let chart(title, spread: false) = {
  let w = 226pt
  let h = 102pt
  let base = if spread { 0 } else { 60 }
  let ymax = if spread { 20 } else { 100 }
  let y(v) = h * (ymax - v) / (ymax - base)
  set text(size: 8.6pt, fill: gray)
  block(width: 256pt, height: 137pt)[
    #text(size: 10pt, weight: "semibold", fill: ink, title)
    #place(top + left, dx: 24pt, dy: 18pt, box(width: w, height: h)[
      #for k in range(5) {
        let v = base + k * (ymax - base) / 4
        place(top + left, dy: y(v), line(length: w, stroke: .5pt + rule))
        place(top + right, dx: -w - 4pt, dy: y(v) - 3pt, str(int(v)))
      }
      #for i in range(7) {
        place(top + left, dx: w * i / 6 - 10pt, dy: h + 4pt, box(width: 20pt, align(center, str(i/10))))
      }
      #for (key, colour) in (("matched_hard_or_full", rust), ("matched_soft", teal)) {
        let vals = series(key, spread)
        for i in range(30) {
          place(top + left, line(start: (w * i / 30, y(vals.at(i))),
            end: (w * (i+1) / 30, y(vals.at(i+1))), stroke: (paint: colour, thickness: 1.8pt, cap: "round")))
        }
      }
      #for i in (5, 10, 15, 20, 25, 30) {
        let v = series("matched_soft", spread).at(i)
        place(top + left, dx: w*i/30 - 2.25pt, dy: y(v) - 2.25pt, circle(radius: 2.25pt, fill: teal))
      }
    ])
  ]
}
#v(4pt)
#grid(columns: (1fr, 1fr), gutter: 16pt, chart[Accuracy (%)], chart(spread: true)[Standard deviation across seeds (points)])
#note[*Figure 2.* Knight-move results across image noise σ (horizontal axis), with both filters refitted at each level. #text(fill: teal, weight: "bold")[Soft weighting (dots)] and #text(fill: rust, weight: "bold")[hard selection] use the same input correlations. When hard selection retained no directions, we used all correlations. This happened for 13 of 24 seeds at σ = 0.40.]

#lead[At *σ = 0.30*, soft weighting raised knight-move accuracy from *73.3% to 84.1%* and reduced the standard deviation across seeds from *15.9 to 3.8* percentage points. Hard selection retained only one direction in 17 of 24 fits.]

Over σ = 0.30–0.50, soft weighting improved on hard selection with fallback by *7.86 percentage points* for knight moves (95% CI 5.50–10.35) and *6.50 points* for diagonals (4.55–8.43). Both methods were refitted at each noise level. At σ = 0.12 the knight scores were nearly identical (91.1% and 90.9%).

#section[Can we keep the descriptor fixed as noise increases?]
We trained the soft filter and atomic template at σ = 0.12. We then froze everything, updated only the simulated reference means at the known test noise, or refitted the full pipeline. Updating references performed about as well as refitting in both families.

#table(columns: (1fr, 82pt, 126pt, 82pt), align: (left, center, center, center),
  header[Hidden pair], header[All frozen], header[References updated], header[Full refit],
  [Knight’s move], [77.08%], good[78.99%], [78.30%],
  [Diagonal], [79.04%], good[83.59%], [82.99%],
)
#note[*Table 2.* Mean soft-filter accuracy over the 11 levels from σ = 0.30 to 0.50. Relative to freezing everything, updating references gained 1.91 points (95% CI 0.76–3.13) for knight moves and 4.55 (3.19–6.05) for diagonals. We resampled whole paired seed trajectories 10,000 times.]

#section[Implications and limits]
For a new interaction geometry, test whether the existing window covers the relevant offsets and refit on unlabelled images. For a change in noise alone, start by matching the reference images to the new noise level.

The sweep changes additive noise within a fixed interaction family. Real scans, unknown noise, misregistration and many-body terms remain untested. The original two-seed study used coarse grids and froze k-means across targets, whereas the challenge refits it for each target.

#v(5pt)
#line(length: 100%, stroke: .5pt + rule)
#block(above: 4pt)[
  #set text(size: 9pt, fill: gray)
  #set par(leading: 2.8pt)
  *References* \
  \[1\] #link("https://doi.org/10.1063/5.0024387")[Valleti et al. (2020). Reconstruction and uncertainty quantification of lattice Hamiltonian model parameters from observations of microscopic degrees of freedom. _J. Appl. Phys._ *128*, 214103.] \
  \[2\] #link("https://github.com/ramav87/Microscopy-Hackathon-2026")[Vasudevan (2026). Automated learning of atomic or mesoscale descriptors. Microscopy Hackathon, Challenge 2.6.] \
  \[3\] #link("https://doi.org/10.1080/00018732.2017.1341604")[Nguyen, Zecchina & Berg (2017). Inverse statistical problems\: from the inverse Ising problem to data science. _Adv. Phys._ *66*, 197–261.]
]
