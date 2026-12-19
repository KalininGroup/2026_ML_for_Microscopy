"""Create a local HTML archive browser and a concise training handoff after indexing."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
from string import Template

from index_site_batches import DATA, read_csv


PAGE = Template("""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MolGenesis | Site archive</title>
<style>
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;background:#f4f7f8;color:#142d42}
main{max-width:1180px;padding:24px;margin:auto}header{background:#102e41;color:white}
header p{margin:6px 0;color:#d9ebf2}small{font-size:12px;letter-spacing:1.6px;font-weight:700;color:#61ddc8}
h1{font-size:clamp(25px,4vw,36px);line-height:1.15;margin:10px 0}h2{font-size:21px;margin:8px 0}
a{color:#006d65;text-underline-offset:3px;font-weight:600}a:hover{color:#004455}
nav,section,.filters{display:flex;flex-wrap:wrap;gap:12px 20px;align-items:center}
nav{padding:10px 0 20px}section{display:block;background:white;padding:18px 22px;margin-bottom:18px;
border-radius:10px;border:1px solid #dfe7ea;overflow:auto}p{margin:6px 0 12px}
img{max-width:100%;height:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:9px 10px;white-space:nowrap;border-bottom:1px solid #e6eaef}
th{background:#f0f5f7;font-size:13px}tbody tr:hover{background:#f2fbf9}input,select{font:inherit;
padding:7px 10px;border:1px solid #abc2cd;border-radius:6px;background:white;color:#142d42}
.filters{margin:12px 0}#counter{margin-left:auto}details{margin:12px 0}summary{cursor:pointer;font-weight:600}
@media(max-width:600px){main{padding:12px}section{padding:12px}#counter{margin:0}}
</style></head><body>
<header><main><small>MOLGENESIS &nbsp; / &nbsp; SYNTHETIC HR-AFM</small>
<h1>Matched side groups</h1>
<p>$stats</p><p>Flexible CO probe · 16 heights · 0.18 Å pixels · 0.10 Å height step · Raw Δf in Hz</p>
</main></header><main>
<nav><a href="README.md">Training guide</a><a href="catalog.csv">Stack catalog</a>
<a href="matched_pairs.csv">Matched groups</a><a href="swap_pairs.csv">Positional isomers</a>
<a href="depth_pairs.csv">Tilt pairs</a><a href="batches.csv">Checksums and timing</a></nav>
<section><h2>One carbon, eight labels</h2>
<p>Each archive has 80 matched scans, 16 tip controls and four distinct rotamer controls.
Use the full ZIP for the standard dataset or open the 28 × 28 patches for known-site experiments.</p>
<details open><summary>Compare the pentacene series across heights</summary>
<a href="panel_004_00.png"><img alt="Eight matched pentacene groups and local height slices" src="panel_004_00.png"></a>
</details></section>
$probe
<section><h2>Batch directory</h2>
<div class="filters"><label>Find <input id="query" placeholder="Core or batch number"></label>
<label>Split <select id="split"><option value="">All splits</option><option>train</option><option>val</option>
<option>test</option><option>challenge</option></select></label><span id="counter"></span></div>
<table id="list"><thead><tr><th>Batch</th><th>Core</th><th>Split</th><th>Graphs</th><th>View</th>
<th>Training files</th><th>Full data</th><th>SHA-256</th></tr></thead><tbody>$rows</tbody></table>
</section></main>
<script>
const query=document.querySelector('#query'),split=document.querySelector('#split');
const rows=Array.from(document.querySelectorAll('#list tbody tr'));
function filter(){
  let count=0;
  for(const row of rows){
    row.hidden=!(row.dataset.key.includes(query.value.trim().toLowerCase()) &&
      (!split.value || row.dataset.split===split.value));
    if(!row.hidden) count++;
  }
  document.querySelector('#counter').textContent=count+' of '+rows.length+' batches';
}
query.addEventListener('input',filter);split.addEventListener('change',filter);filter();
</script></body></html>""")


def probe_summary(root, size):
    summary, table = [], []
    for split, subset in (("val", "base"), ("test", "pentacene"), ("test", "base"), ("challenge", "base")):
        folder = root / ("probe_" + split)
        if not (folder / "settings.json").exists():
            continue
        if json.loads((folder / "settings.json").read_text())["stacks"] != size:
            continue
        scores = {r["experiment"]: r for r in read_csv(folder / "scores.csv") if r["subset"] == subset}
        if "all" not in scores:
            continue
        name = "Pentacene only" if subset == "pentacene" else split.capitalize()
        numbers = [f"{float(scores[k]['accuracy']):.1%}" for k in ("one", "three", "all", "all_with_controls")]
        summary.append(f"- [{name}](probe_{split}/scores.csv) · {scores['all']['n']} sites · " + " / ".join(numbers))
        table.append(f'<tr><td><a href="probe_{split}/scores.csv">{name}</a></td><td>{scores["all"]["n"]}</td>'
                     + "".join(f"<td>{value}</td>" for value in numbers) + "</tr>")
    if not table:
        return "", ""
    note = ("Six classes on noisy synthetic patches at known positions. The same held-out base scans are used "
            "in each column. The final column adds tip and rotamer controls to training. Pentacene is a "
            "subset of the test split. These results belong to a separate ExtraTrees classifier. "
            "ResolveFusion and experimental transfer remain unevaluated.")
    block = ('<section><h2>Independent site classification</h2><p>' + note + '</p><table><thead>'
             '<tr><th>Split</th><th>Sites</th><th>Closest</th><th>Three heights</th><th>All heights</th>'
             '<th>All + controls</th></tr></thead><tbody>' + "".join(table) + '</tbody></table></section>')
    return block, "\n## Independent site classification\n\n" + note + (
        "\n\nAccuracy in order of closest / three / all heights / all with training controls\n\n"
    ) + "\n".join(summary) + "\n"


def report(root):
    batches = read_csv(root / "batches.csv")
    samples = read_csv(root / "catalog.csv")
    if len(samples) != 100 * len(batches):
        raise ValueError("Incomplete index")
    splits = Counter(r["split"] for r in samples)
    graphs = len({r["mol_id"] for r in samples})
    ncores = len({r["core"] for r in samples})
    stress = sum(int(r["registration_stress"]) for r in samples)
    duplicates = sum(bool(r["duplicate_of"]) for r in samples)
    volume = sum(int(b["bytes"]) for b in batches) / 2**30
    stats = (f"{len(batches):,} archives · {len(samples):,} stacks · {graphs:,} molecular graphs · "
             f"{ncores} cores · {volume:.1f} GiB in ZIPs")
    table = []
    for batch in batches:
        num = f"{int(batch['batch']):03d}"
        name = "MolGenesis_complex_" + num
        folder = "index/" + name
        archive = root / (name + ".zip")
        checksum = (root / (name + ".zip.sha256")).read_text().split()[0]
        if archive.stat().st_size != int(batch["bytes"]) or checksum != batch["sha256"]:
            raise ValueError(f"{name}: missing or changed archive")
        for file in ("site_labels.csv", "manifest.csv", "patches.npz", "overview.png", "audit.json"):
            if not (root / folder / file).is_file():
                raise FileNotFoundError(file)
        core = html.escape(batch["core"])
        split = html.escape(batch["split"])
        table.append(f'<tr data-key="{num} {core.lower()}" data-split="{split}"><td>{num}</td>'
                     f'<td>{core}</td><td>{split}</td><td>{batch["graphs"]}</td>'
                     f'<td><a href="{folder}/overview.png">Overview</a></td>'
                     f'<td><a href="{folder}/patches.npz">Patches</a> · '
                     f'<a href="{folder}/site_labels.csv">Labels</a> · <a href="{folder}/manifest.csv">Manifest</a></td>'
                     f'<td><a href="{name}.zip">ZIP · {int(batch["bytes"])/2**20:.0f} MiB</a></td>'
                     f'<td><a href="{name}.zip.sha256">Verify</a></td></tr>')
    probe, scores = probe_summary(root, len(samples))
    (root / "index.html").write_text(PAGE.substitute(stats=stats, probe=probe, rows="\n".join(table)), encoding="utf-8")
    guide = f"""# MolGenesis | Side-group training data

{stats}

Open [the local browser](index.html) or [compare the pentacene scans](panel_004_00.png). Batch 004 is already unpacked. The other full scans are in their ZIPs. Every archive has a SHA-256 file and a [format guide](index/MolGenesis_complex_004/README.md).

- Start with [catalog.csv](catalog.csv). Use site_group for the target carbon. group includes spectator groups. The scaffold splits contain {splits['train']:,} training, {splits['val']:,} validation, {splits['test']:,} test and {splits['challenge']:,} challenge scans before filtering.
- Keep split fixed across batches. Filter out registration_stress = 1 for the standard known-site task ({stress:,} scans) and any nonempty duplicate_of ({duplicates:,} scans). Check prior_batches before mixing in older data. Shuffle training records and keep labels, paths, atom coordinates and row indices out of the model inputs.
- Train on the balanced base panels first. Use [matched pairs](matched_pairs.csv) for NH2 vs OH, ethyl vs NH2 and COOH vs OH or ethyl. Then test [positional swaps](swap_pairs.csv) and [tilt pairs](depth_pairs.csv). Site heights are evaluation annotations.
- Raw df_clean.npy is float32 in Hz with axes (+z, +y, +x). df_exp.npy contains independent synthetic noise. The normalized atomic disks are a separate target. There is no explicit substrate.
- For local classification each index folder includes patches.npz. Keys are sample_id, clean_hz, noisy_hz and valid. Array shape is (100, 16, 28, 28) for both signals. Columns point outward. Join site_labels.csv on sample_id. The patch frame assumes a known site and orientation.
{scores}"""
    (root / "README.md").write_text(guide, encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA / "MolGenesis_site_run")
    report(parser.parse_args().root)
