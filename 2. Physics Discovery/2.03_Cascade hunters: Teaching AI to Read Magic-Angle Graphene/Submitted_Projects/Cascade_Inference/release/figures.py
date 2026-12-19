"""Reproduce the Phase 4 figures from plotted quantities, without raw inputs."""
from pathlib import Path

from approaches.phase4.evidence import PANEL_ORDER
from approaches.phase4.figures import render
from approaches.phase4.ledger import load, plain, sha

DATA = Path("results/curated/phase4")
PLOTS = DATA / "plot_data.json"


def render_phase4(folder):
    data = load(PLOTS)
    controls = load(DATA / "provenance.json")["controls"]
    panels = {}
    for name in PANEL_ORDER:
        p = data["panels"][name]
        primary = {key: p[key] for key in ("rho", "dynamic")}
        ridges = {source: {side: dict(t=data["filling"], ridge=values)
                           for side, values in rows.items()} for source, rows in p["ridges"].items()}
        panels[name] = {"matching": {"primary": primary, "physical": {"primary": ridges}}}

    # The original renderer uses a shared key to pair scan scores and place arrows.
    # Here that key is a plot index only. No alternative material triples are needed.
    for column, name in enumerate(PANEL_ORDER[:2]):
        p = panels[name]["matching"]["primary"]
        scores = [row[column] for row in data["wong_scatter"]]
        p["material"] = [dict(point=[i], rho=rho) for i, rho in enumerate(scores)]
        p["point"] = [scores.index(p["rho"])]

    qmc = {"2": {setting: {"total": values} for setting, values in data["screening"].items()}}
    folder = plain(folder)
    folder.mkdir(parents=True, exist_ok=False)
    render(folder, {"panels": panels}, controls, qmc)
    for name in ("ridges.png", "agreement.png", "screening.png"):
        if sha(folder / name) != sha(Path("figures/curated/phase4") / name):
            raise ValueError(f"Render mismatch for {name}")
        print("Matched", name)


def main():
    """Create new files only in ignored scratch, then compare to versioned exports."""
    import subprocess
    import sys
    import tempfile

    scratch = plain(Path("scratch"))
    scratch.mkdir(mode=0o700, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="figures-", dir=scratch))
    print("Rendering in", out, flush=True)
    phase2 = out / "phase2"
    subprocess.run([sys.executable, "-m", "notes.phase2.figures", str(phase2)], check=True)
    originals = list(Path("figures/curated/phase2").glob("0*.*"))
    originals.append(Path("results/curated/phase2/comparison.json"))
    if len(originals) != 11 or any(sha(phase2 / p.name) != sha(p) for p in originals):
        raise ValueError("Phase 2 export mismatch")
    print("Matched five Phase 2 PNG/SVG pairs and comparison table")
    render_phase4(out / "phase4")


if __name__ == "__main__":
    main()
