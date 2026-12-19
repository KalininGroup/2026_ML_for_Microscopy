"""Emit a finding in the challenge's REPORT_TEMPLATE.md format with a standalone repro script and a figure."""

from __future__ import annotations

import inspect
import json
import re
import textwrap
from pathlib import Path
from typing import Any

import numpy as np

from mic3 import physics
from mic3.audit.hypothesis import Hypothesis, Registry
from mic3.audit.measures import MEASURES
from mic3.audit.runner import load_sweep
from mic3.instrument import observables as ob
from mic3.instrument.client import BASELINE_SETTINGS, FACTORY_CS_UM, FACTORY_DEFOCUS_NM
from mic3.instrument.paths import REPO_ROOT

FINDINGS_DIR = Path("findings")
DEFAULT_TEAM = "TEAM ONE"


def temview_commit() -> str:
    for p in (REPO_ROOT / "data/vendor/TEM-view-hackathon-2026/TEMVIEW_COMMIT",):
        if p.exists():
            return p.read_text().strip()
    return "54f8bba11a448ea0872020695580ede2923d27b8"


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:48]


def _fmt_args(template: str, args: dict[str, Any]) -> str:
    return template.format(**{k: (repr(v) if isinstance(v, str) else v) for k, v in args.items()})


def _inline_source(names: tuple[str, ...]) -> str:
    import sys

    plugins = [m for k, m in sys.modules.items() if k.startswith("mic3.audit.measures_") and m is not None]
    src = []
    for n in names:
        fn = getattr(ob, n, None) or getattr(physics, n, None) or next(
            (getattr(m, n) for m in plugins if hasattr(m, n)), None)
        if fn is None:
            raise AttributeError(f"inline function '{n}' not found in observables, physics or measures_* plugins")
        src.append(inspect.getsource(fn).rstrip())
    return "\n\n\n".join(src)


def build_repro(h: Hypothesis, point_indices: list[int]) -> str:
    m = MEASURES[h.sweep.observable]
    pts = h.sweep.points()
    blocks = []
    for i in point_indices:
        cfg = pts[i]
        args = h.resolved_args(cfg)
        body = _fmt_args(m.repro, args)
        ref = h.sweep.reference_config(cfg)
        lines = [f"# point {i}: predicted {h.predictions[i]:.6g} {h.observable_unit}"]
        if ref is not None:
            lines.append(f"configure(tem, {ref!r})\nref = tem.acquire({h.sweep.steps!r})")
        lines.append(f"configure(tem, {cfg!r})\nacq = tem.acquire({h.sweep.steps!r})\ncal = acq.meta['calibration']")
        lines.append(body)
        lines.append(f"print('point {i}: measured', value, '{h.observable_unit}', '| predicted {h.predictions[i]:.6g}')")
        blocks.append("\n".join(lines))
    header = f'''"""Standalone reproduction of {h.id}: {h.title}

Requires only temview_kit (+ numpy/scipy). Set TEMVIEW_ROOT to the TEM-view checkout (pinned commit
{temview_commit()}) and put the hackathon kit on PYTHONPATH, or run from the audit repo root.
Prediction: {h.prediction_expression}
Source: {h.citation.title} ({h.citation.url})
"""
import math, os, sys
import numpy as np
from scipy import ndimage, optimize, signal

for _p in ("data/vendor/TEM-view-hackathon-2026/kit", "kit", "../kit"):
    if os.path.isdir(os.path.join(_p, "temview_kit")):
        sys.path.insert(0, os.path.abspath(_p))
        break
for _p in ("data/vendor/TEM-view", "TEM-view", "../TEM-view"):
    if os.path.isdir(os.path.join(_p, "js")):
        os.environ.setdefault("TEMVIEW_ROOT", os.path.abspath(_p))
        break
import temview_kit as tk

H = 6.62607015e-34; M0 = 9.1093837015e-31; E_CHARGE = 1.602176634e-19; C_LIGHT = 2.99792458e8


def configure(tem, cfg):
    """Deterministic baseline, then profile overrides, mode, settings and residual aberrations."""
    tem.set(corrector=True); tem.aberrations(Cs_um={FACTORY_CS_UM!r})
    for _m, _df in {FACTORY_DEFOCUS_NM!r}.items():
        tem.set(mode=_m, defocus_nm=_df)
    tem.use_preset(cfg.get("preset", "generic200")); tem.fresh_specimen()
    tem.set(**{BASELINE_SETTINGS!r})
    tem.aberrations(A1=(0, 0), B2=(0, 0), A2=(0, 0), A3=(0, 0))
    prof = {{k[8:]: v for k, v in cfg.items() if k.startswith("profile.")}}
    if prof:
        tem.set_profile({{**tem.profile(), **prof}})
    st = {{k: v for k, v in cfg.items() if "." not in k and k != "preset"}}
    if "mode" in st:
        tem.set(mode=st.pop("mode"))
    if st:
        tem.set(**st)
    ab = {{k[3:]: tuple(v) if isinstance(v, (list, tuple)) else v for k, v in cfg.items() if k.startswith("ab.")}}
    if ab:
        tem.aberrations(**ab)
'''
    inl = _inline_source(m.inline) if m.inline else ""
    main = "\n\ntem = tk.connect()\n\n" + "\n\n".join(blocks) + "\n"
    return header + "\n\n" + inl + "\n" + main


def make_figure(h: Hypothesis, sweeps: dict[str, dict], path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = h.sweep.points()
    keys = list(h.sweep.grid)
    xkey = next((k for k in keys if all(isinstance(p[k], (int, float)) for p in pts)), None)
    x = np.array([p[xkey] for p in pts], float) if xkey else np.arange(len(pts), dtype=float)
    pred = np.array(h.predictions, float)
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    order = np.argsort(x)
    ax.plot(x[order], pred[order], "-", color="0.15", lw=1.6, label="theory (pre-registered)")
    styles = {"temview": ("o", "#c0392b", "TEM-view"), "abtem": ("s", "#2471a3", "abTEM multislice")}
    for src, sw in sweeps.items():
        mk, col, lab = styles.get(src, ("^", "#7d3c98", src))
        P = sw["points"]
        xi = np.array([x[p["index"]] for p in P])
        mv = np.array([np.nan if p["measured"] is None else p["measured"] for p in P], float)
        ev = np.array([0 if not p.get("uncertainty") else p["uncertainty"] for p in P], float)
        exc = np.array([bool(p["excluded"]) for p in P])
        ax.errorbar(xi[~exc], mv[~exc], yerr=ev[~exc], fmt=mk, color=col, ms=5, capsize=2, label=lab)
        if exc.any():
            ax.plot(xi[exc], mv[exc], mk, mfc="none", color="0.6", ms=5, label=f"{lab} (excluded: sampling)")
        res = mv - pred[[p["index"] for p in P]]
        axr.errorbar(xi[~exc], res[~exc], yerr=ev[~exc], fmt=mk, color=col, ms=4, capsize=2)
    t = h.tolerance
    if t.kind == "rel":
        axr.fill_between(x[order], -t.value * np.abs(pred[order]), t.value * np.abs(pred[order]), color="0.88",
                         label=f"±{t.value:g} rel. tolerance")
    elif t.kind == "abs":
        axr.axhspan(-t.value, t.value, color="0.88")
    axr.axhline(0, color="0.15", lw=0.8)
    for a in (ax, axr):
        a.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel(f"{h.sweep.observable} [{h.observable_unit}]")
    axr.set_ylabel(f"residual [{h.observable_unit}]")
    axr.set_xlabel(xkey or "sweep point")
    ax.set_title(textwrap.fill(h.title, 70), fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _table(h: Hypothesis, sweeps: dict[str, dict]) -> str:
    pts = h.sweep.points()
    keys = list(h.sweep.grid) or ["(base)"]
    srcs = list(sweeps)
    absolute = h.tolerance.kind == "abs"
    label = f"TEM-view residual [{h.observable_unit}]" if absolute else "TEM-view rel. error"
    head = "| " + " | ".join(keys) + f" | theory [{h.observable_unit}] | " + " | ".join(
        f"{s} [{h.observable_unit}]" for s in srcs) + f" | {label} |"
    sep = "|" + "---|" * (len(keys) + 2 + len(srcs))
    rows = [head, sep]
    by = {s: {p["index"]: p for p in sw["points"]} for s, sw in sweeps.items()}
    for i, p in enumerate(pts):
        vals = [str(p.get(k, "")) for k in keys] if h.sweep.grid else ["base"]
        cells = []
        for s in srcs:
            q = by[s].get(i)
            if q is None or q["measured"] is None:
                cells.append("—")
            else:
                u = f" ± {q['uncertainty']:.3g}" if q.get("uncertainty") else ""
                cells.append(f"{q['measured']:.5g}{u}" + (" (excl.)" if q["excluded"] else ""))
        tv = by.get("temview", {}).get(i)
        rel = f"{100 * tv['rel_residual']:+.1f} %" if tv and tv.get("rel_residual") is not None else "—"
        if absolute:
            rel = f"{tv['residual']:+.5g}" if tv and tv.get("residual") is not None else "—"
        rows.append("| " + " | ".join(vals) + f" | {h.predictions[i]:.5g} | " + " | ".join(cells) + f" | {rel} |")
    return "\n".join(rows)


def emit_finding_report(registry: Registry, hypothesis_id: str, title: str, impact: str,
                        suggested_fix: str = "", team: str = DEFAULT_TEAM, sweep_id: str | None = None,
                        include_abtem: bool = True, repro_points: list[int] | None = None,
                        extra_evidence: str = "", out_dir: Path = FINDINGS_DIR) -> dict[str, str]:
    h = registry.require(hypothesis_id)
    sweeps = {"temview": load_sweep(registry, h.id, sweep_id, source="temview")}
    if include_abtem:
        try:
            sweeps["abtem"] = load_sweep(registry, h.id, source="abtem")
        except FileNotFoundError:
            pass
    tv = sweeps["temview"]
    if repro_points is None:
        failing = [p["index"] for p in tv["points"] if p["passed"] is False]
        valid = [p["index"] for p in tv["points"] if p["passed"] is not None]
        repro_points = (failing[:1] + failing[-1:]) if failing else valid[:1]
        repro_points = sorted(set(repro_points)) or [0]
    existing = sorted(out_dir.glob("[0-9][0-9]-*")) if out_dir.exists() else []
    match = [d for d in existing if d.name[3:] == _slug(title)]
    d = match[0] if match else out_dir / f"{len(existing) + 1:02d}-{_slug(title)}"
    d.mkdir(parents=True, exist_ok=True)
    repro = build_repro(h, repro_points)
    (d / "repro.py").write_text(repro, encoding="utf-8")
    fig = make_figure(h, sweeps, d / "figure.png")
    (d / "data.json").write_text(json.dumps({"hypothesis": h.to_dict(), "sweeps": sweeps}, indent=2, default=str),
                                 encoding="utf-8")
    m = MEASURES[h.sweep.observable]
    s = tv.get("summary", {})
    core = "\n".join(l for l in repro.split("tem = tk.connect()\n", 1)[1].splitlines())
    ctrl = "\n".join(f"- **{c.kind}:** {c.statement}" for c in h.controls)
    excluded = [p for p in tv["points"] if p["excluded"]]
    exc_txt = ("\n".join(f"- point {p['index']}: {p['excluded']}" for p in excluded)
               if excluded else "- none (all points inside the pre-registered sampling window)")
    cit = h.citation
    md = f"""# Finding: {title}

**Team:** {team}
**TEM-view commit:** `{temview_commit()}` (see TEMVIEW_COMMIT)
**Hypothesis:** `{h.id}` (pre-registered {h.registered_at}, sha256 `{h.content_hash[:16]}`) — verdict
**{tv['verdict'].upper()}** ({tv['n_pass']}/{tv['n_valid']} valid points within tolerance)

## Reproduce

```python
import temview_kit as tk
tem = tk.connect()
# `configure` = use_preset + fresh_specimen + the settings below; `{m.name}` = {m.description}.
# Full standalone script (helpers inlined): repro.py
{core}
```

## What should happen

**Law under test.** {h.claim}

$$ {h.equation} $$

**Source (retrieved via Valency MCP, logged in `provenance/provenance.jsonl`):** [{cit.title}]({cit.url}) —
{', '.join(cit.authors[:6])}{f' ({cit.year})' if cit.year else ''}{f', doi:{cit.doi}' if cit.doi else ''}.
> {h.passage}

{('Supporting references: ' + '; '.join(h.supporting_refs)) if h.supporting_refs else ''}

Pre-registered prediction `{h.prediction_expression}`, tolerance **{h.tolerance.kind} = {h.tolerance.value}**
({h.tolerance.combine}). Observable `{m.name}` [{h.observable_unit}].

{_table(h, sweeps)}

![theory vs TEM-view vs abTEM](figure.png)

**Controls (pre-registered):**
{ctrl}

**Points excluded by the automatic sampling controls:**
{exc_txt}

{extra_evidence}

## How much it matters

{impact}

Largest absolute deviation: {s.get('max_abs_residual', float('nan')):.4g} {h.observable_unit}.

## Suggested fix (optional)

{suggested_fix or '_Stage B (source inspection) not yet performed for this finding._'}
"""
    (d / "REPORT.md").write_text(md, encoding="utf-8")
    return {"dir": str(d), "report": str(d / "REPORT.md"), "repro": str(d / "repro.py"), "figure": str(fig)}
