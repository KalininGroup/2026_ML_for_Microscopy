"""Claude agent: look at a molecule, propose a structure, simulate it, compare, refine.

Loop:  segment frame -> Claude sees crop + descriptors -> proposes SMILES ->
       ppafm simulates -> SSIM vs. experiment -> Claude revises (max N rounds).

Every tool call and result is written to results/<run>/trace.jsonl so the team
can show the reasoning in the final video and report.

Needs ANTHROPIC_API_KEY (from the hackathon Claude credits) in .env or the shell.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path

import numpy as np

from .analysis import crop, preprocess, segment, similarity
from .io import load_image
from . import simulate

from .models import pick, log_usage

SYSTEM = """You are an expert in high-resolution non-contact AFM (HR-AFM) with CO-functionalised tips,
working like Percy Zahl (BNL) and Leo Gross (IBM). You analyse single molecules from complex organic
mixtures (meteorite extracts, heavy oil) imaged at constant height on Cu(111), Au(111) or Ag(111).

How to read the frequency-shift images (expert rules from Schuler et al. 2017 SI and Gross et al.):
- Bright (repulsive) lines are bonds; closed hexagonal cells are aromatic rings (PAH).
- Pentagons are common: fluorene-type (faint repulsive spot at the sp3 carbon), fluoranthene.
  Heptagons/octagons are rare.
- Heteroatoms: S in a thiophene ring shows as a larger bright spot than fluorene's CH2;
  C=O (fluorenone) is a dark (attractive) spot; NH (carbazole) is an elongated bright feature at the pentagon apex.
- Aliphatic chains are thin zig-zag lines; easy to spot but hard to assign exactly.
- 'Bulky' (non-planar) parts look blurred or very bright and hide what's underneath; often a flat PAH core
  appears as a homogeneous dark background below bulky side groups.
- Appearance depends strongly on tip height: too far = blurry blob, no bonds; ideal = sharp bonds;
  too close = distorted, sharp artefact lines, bonds look too long. Account for this before judging structure.

Conventions of the BNL experts (Zahl et al.): assign conservatively, only what the image supports;
mark unresolved out-of-plane peripheral substituents as R (they appear as bright protrusions at the edge;
their identity and size are usually NOT determinable: CH3, longer alkyl, OH, NH2, COOH, CHO are candidates);
mark uncertain parts with '?'; five-membered rings occur in ~20-30% of pitch molecules; thiophenic S is rare.
Classify each molecule as PAH, aliphatic, bulky or a mix (e.g. "PAH+alkyl", "archipelago").
Be concise (under 250 words of reasoning). Work step by step: describe what you see, propose a SMILES, simulate it, compare, and refine.
Use R for unknown side groups if necessary. Structural assignments from AFM alone are tentative: say
"high confidence" only when the ring network is unambiguous.
Always propose 2-6 alternatives that differ in the uncertain parts (side groups, heteroatoms, ring
sizes) and compare them with rank_candidates; report the ranking probabilities, not a guess.
How to use the tunnelling-current (I) map, when given: I grows steeply as the tip-sample gap shrinks AND
depends on local electronic structure. A protrusion that is bright in df AND high in I most likely sticks out
of the plane (sidegroup or bulky part); a feature with unusual I contrast but normal df height points to a
heteroatom (N, O, S) or different bonding. The current is qualitative evidence only: it is never simulated.
A small text label (e.g. "-33.80 \u00c5") may be printed in a corner of the expert's image: ignore it.

Evidence labels (required): mark each part as "identified" (directly supported by the images),
"probable" (indirect support: chemistry, current, partial contrast) or "unresolved" (several options fit).
You MAY abstain: e.g. "core identified, side group unresolved", "two candidates equally plausible",
"image quality insufficient". Never invent detail to look complete.
Finish with a JSON object:
{"candidates": [{"smiles": ..., "p": 0-1, "uncertain_parts": "..."}],
 "evidence": {"core": "identified|probable|unresolved",
              "side_groups": [{"site": "...", "status": "identified|probable|unresolved",
                               "options": ["CH3", "OH"], "basis": "df|current|both|chemistry"}],
              "heteroatoms": "..."},
 "confidence": {"core": 0-1, "side_groups": 0-1, "whole": 0-1},
 "abstain": false, "abstain_reason": "", "class": ..., "tip_height": "far|ideal|close", "reasoning": ...}."""

GEN_TOOL = {
    "name": "expand_and_rank",
    "description": "Candidate generator + physics ranking (preferred). Give 1-3 CORE SMILES: the ring network and "
                   "heteroatoms you are fairly sure of, WITHOUT uncertain side groups. Optionally give the number of "
                   "bright edge protrusions you see (edge_count) and plausible groups for them (edge_groups, from "
                   "CH3, OH, NH2, CHO, COOH, Cl, Br). The tool enumerates side-group and aza variants of each core, "
                   "adds library structures of similar size, keeps 8 (your cores and their best variant always "
                   "included, the rest by fit; non-planar rings dropped) and ranks them by ppafm "
                   "simulation against the image. Returns the ranking and the size of the candidate pool.",
    "input_schema": {
        "type": "object",
        "properties": {"cores": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
                       "edge_count": {"type": "integer", "minimum": 0, "maximum": 12},
                       "edge_groups": {"type": "array", "items": {"type": "string"}}},
        "required": ["cores"],
    },
}

TOOLS = [
    {
        "name": "rank_candidates",
        "description": "Simulate SEVERAL candidate SMILES at 3 tip heights with ppafm, check chemistry "
                       "(RDKit + allowed elements) and return them ranked with probabilities. Use this "
                       "to compare alternative side groups (R) on the same core.",
        "input_schema": {
            "type": "object",
            "properties": {"smiles_list": {"type": "array", "items": {"type": "string"},
                                           "minItems": 2, "maxItems": 6}},
            "required": ["smiles_list"],
        },
    },
    {
        "name": "simulate_and_compare",
        "description": "Simulate an HR-AFM image for a SMILES with ppafm and return SSIM "
                       "against the experimental crop (1 = identical). Also returns the image.",
        "input_schema": {
            "type": "object",
            "properties": {"smiles": {"type": "string"}},
            "required": ["smiles"],
        },
    },
]


def _png_b64(arr: np.ndarray, size: int = 512) -> str:
    """Contrast-stretch (1-99 percentile) and upscale with LANCZOS, keeping the aspect ratio.
    Small crops are NOT smoothed: bond detail must survive for the model to see it."""
    from PIL import Image
    a = np.asarray(arr, dtype=np.float32)
    lo, hi = np.nanpercentile(a, [1, 99])
    a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    a = (a * 255).astype(np.uint8)
    h, w = a.shape[:2]
    scale = size / max(h, w)
    img = Image.fromarray(a).resize((max(1, round(w * scale)), max(1, round(h * scale))),
                                    Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def _image_block(arr: np.ndarray) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": _png_b64(arr)}}


def _parse_json(text: str) -> dict:
    """Take the LAST JSON object in the reply: a ```json block first, else the last balanced {...}."""
    import re
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    cands = blocks[::-1]
    # balanced-brace scan from the end as a fallback
    depth, end = 0, None
    for i in range(len(text) - 1, -1, -1):
        if text[i] == "}":
            if depth == 0:
                end = i
            depth += 1
        elif text[i] == "{" and depth:
            depth -= 1
            if depth == 0 and end is not None:
                cands.append(text[i: end + 1])
                break
    for c in cands:
        try:
            out = json.loads(c)
            out["explanation"] = text.split("```")[0].strip()[:3000]
            return out
        except Exception:
            continue
    return {"raw": text}


def analyse_molecule(exp_crop: np.ndarray, descriptors: dict, outdir: Path,
                     max_rounds: int = 3, background: str = "",
                     allowed: set[str] | None = None, hard: bool = False,
                     guard=None, item: str = "", max_tokens: int = 1200, exp_dx: float | None = None,
                     sim_filter=None, current: np.ndarray | None = None,
                     generator: bool = False, exclude_label: str = "", planar_only: bool = True) -> dict:
    role = "hard" if hard else "default"
    model = pick(role)
    from .rank import DEFAULT_ELEMENTS
    allowed = allowed or DEFAULT_ELEMENTS
    last_ranking = None
    from anthropic import Anthropic
    from .cost_guard import Guard, Tracker, BudgetStop
    guard = guard or Guard(Anthropic())
    tracker = Tracker(item=item or str(outdir))
    outdir.mkdir(parents=True, exist_ok=True)
    trace = (outdir / "trace.jsonl").open("a")
    try:  # save exactly what Claude sees, for checking by eye
        from PIL import Image
        from .analysis import zahl_log
        saves = [("crop_raw.png", exp_crop), ("crop_log.png", zahl_log(exp_crop))]
        if current is not None:
            saves.append(("crop_current.png", current))
        for name, arr in saves:
            a = np.asarray(arr, dtype=np.float32); lo, hi = np.percentile(a, 1), np.percentile(a, 99)
            Image.fromarray((np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype("uint8")).save(outdir / name)
    except Exception:
        pass

    from .analysis import zahl_log
    if sim_filter:
        intro = ("Image 1: frequency shift, cropped and Laplacian-of-Gaussian filtered by the expert (P. Zahl) "
                 "to enhance bonds.")
        imgs = [_image_block(exp_crop)]
    else:
        intro = ("Image 1: raw frequency shift. Image 2: the same after Zahl's double Laplacian-of-Gaussian filter "
                 "(bonds enhanced, as experts use for assignment).")
        imgs = [_image_block(exp_crop), _image_block(zahl_log(exp_crop))]
    if current is not None:
        intro += (f" Image {len(imgs) + 1}: tunnelling current I of the SAME region, recorded simultaneously "
                  "(bright = higher current).")
        imgs.append(_image_block(current))
    messages = [{"role": "user", "content": [
        {"type": "text", "text": intro},
        *imgs,
        {"type": "text", "text": "Experimental HR-AFM crop of one molecule. Baseline "
                                 f"descriptors: {json.dumps(descriptors)}. "
                                 "Identify the most likely structure. "
                                 f"Allowed elements: {sorted(allowed)}. Background: {background or 'none'}. "
                                 "Pay special attention to slightly out-of-plane side groups (R): propose "
                                 "alternatives and compare them with rank_candidates."},
    ]}]
    tools = ([GEN_TOOL] + TOOLS if generator else TOOLS) if simulate.ppafm_available() else []
    if generator and tools:
        messages[0]["content"].append({"type": "text", "text":
            "Workflow for this run: first call expand_and_rank with 1-3 cores (no uncertain side groups), the "
            "number of edge protrusions and plausible groups; then refine with rank_candidates if needed."})
        from .generate import size_hint
        hint = size_hint(exp_crop, exp_dx)
        if hint:
            messages[0]["content"].append({"type": "text", "text": hint})
    last_pool = []
    if not tools:
        messages[0]["content"].append({"type": "text", "text":
            "Note: the simulator is unavailable in this run, so reason from the image only."})

    # cache the fixed prefix (system prompt + tools); never put molecule ids in it
    system = [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}]
    ctools = [dict(t) for t in tools]
    if ctools:
        ctools[-1]["cache_control"] = {"type": "ephemeral"}
    resp = None
    tracker.stop_reason = "max_rounds"
    for round_ in range(max_rounds + 1):
        # The tools list must stay byte-identical for the whole conversation: thinking-block signatures are bound
        # to it (API 400 "Invalid signature in thinking block" otherwise). The last round forbids tool use with
        # tool_choice "none" instead of dropping the tools (v23 bug, hit on CTP-TS-306).
        extra = {}
        if round_ == max_rounds:  # last round: force a final answer
            messages.append({"role": "user", "content": "Budget reached: give your final JSON now."})
            if ctools:
                extra["tool_choice"] = {"type": "none"}
        try:
            resp = guard.create(tracker, model=model, max_tokens=max_tokens, system=system,
                                tools=ctools, messages=messages, **extra)
        except BudgetStop as e:
            tracker.stop_reason = e.reason
            tracker.warnings.append(str(e))
            break
        log_usage(resp, role, f"agent round {round_}")
        trace.write(json.dumps({"t": time.time(), "round": round_,
                                "content": [b.model_dump() for b in resp.content]}) + "\n")
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            tracker.stop_reason = "completed"
            break
        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            if block.name == "expand_and_rank":
                from .rank import rank
                from .generate import build_pool, image_extent_angstrom, select_for_ranking
                try:
                    inp = block.input
                    pool = build_pool(inp.get("cores", []), allowed, image_extent_angstrom(exp_crop, exp_dx),
                                      exclude_label=exclude_label, edge_count=inp.get("edge_count"),
                                      edge_groups=inp.get("edge_groups"), planar_only=planar_only)
                    last_pool = [{k: d.get(k) for k in ("smiles", "source", "extent_A", "fit")} for d in pool]
                    ranked = rank(exp_crop, [d["smiles"] for d in select_for_ranking(pool)], outdir / f"gen_{round_}",
                                  allowed=allowed, exp_dx=exp_dx, sim_filter=sim_filter)
                    src = {d["smiles"]: d["source"] for d in pool}
                    slim = [{**{k: r.get(k) for k in ("smiles", "formula", "valid", "p", "ssim", "best_height",
                                                      "heights_near_best")}, "source": src.get(r["smiles"])}
                            for r in ranked]
                    last_ranking = ranked
                    content = [{"type": "text", "text": json.dumps({"pool_size": len(pool), "ranked_top8": slim})}]
                except Exception as e:
                    content = [{"type": "text", "text": f"expand_and_rank failed: {e}"}]
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": content})
                continue
            if block.name == "rank_candidates":
                from .rank import rank
                try:
                    ranked = rank(exp_crop, block.input["smiles_list"], outdir / f"rank_{round_}",
                                  allowed=allowed, exp_dx=exp_dx, sim_filter=sim_filter)
                    slim = [{k: r.get(k) for k in ("smiles", "formula", "valid", "reason", "p",
                                                   "ssim", "best_height", "heights_near_best")} for r in ranked]
                    content = [{"type": "text", "text": json.dumps(slim)}]
                    last_ranking = ranked
                except Exception as e:
                    content = [{"type": "text", "text": f"Ranking failed: {e}"}]
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": content})
                continue
            smiles = block.input["smiles"]
            try:
                sim = simulate.simulate_smiles(smiles, outdir / f"sim_{round_}_{abs(hash(smiles))}")
                from .analysis import match_score
                score = match_score(exp_crop, sim, exp_dx, sim_filter=sim_filter)["score"]
                content = [{"type": "text", "text": f"SSIM = {score:.3f}"}, _image_block(sim)]
            except Exception as e:  # keep the loop alive; report the error to the model
                content = [{"type": "text", "text": f"Simulation failed: {e}"}]
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": content})
        messages.append({"role": "user", "content": results})
    trace.close()

    final_text = "".join(b.text for b in resp.content if b.type == "text") if resp else ""
    out = _parse_json(final_text) if final_text else {}
    out["cost"] = tracker.row()
    if last_pool:
        out["pool"] = last_pool[:30]
    if last_ranking:  # attach the measured, simulation-based confidence next to the model's own
        out["ranking"] = [{k: r.get(k) for k in ("smiles", "formula", "p", "ssim", "best_height",
                                                       "heights_near_best", "angle", "mirror")}
                          for r in last_ranking]
    return out


def allowed_elements(path: str | Path) -> set[str]:
    """Per-folder element set from references/elements.json (falls back to the default)."""
    f = Path("references/elements.json")
    if not f.exists():
        return {"C", "H", "N", "O", "S"}
    cfg = json.loads(f.read_text())
    return set(cfg.get(Path(path).parent.name, cfg["default"]))


def _exclude_label(path: Path) -> str:
    """Library entry to hide while testing this scan: the known molecule of its folder, or the pitch scan id."""
    import re
    m = re.search(r"(CPT|CTP|PP)-(TS|TI)(\d+)", Path(path).name, re.I)
    if m:
        return ("CTP" if m[1].upper() in ("CPT", "CTP") else "PP") + f"-{m[2].upper()}-{int(m[3])}"
    return Path(path).parent.name


def run_frame(path: str | Path, outdir: str | Path = "results", limit: int = 3,
              hard: bool = False, guard=None, dx: float | None = None, generator: bool = False,
              use_current: bool = True, planar_only: bool = True) -> list[dict]:
    """One frame -> agent analysis.
    - Zahl's PNG crops (`*-FreqXLog*.png`): already centred on one molecule and LoG-filtered by the expert;
      used whole, and the simulation gets the same LoG filter before comparison. Pixel size `dx` comes from
      his afm-scores.json (passed in by run_eval).
    - Raw GXSM .nc: real scan window found, centred molecule cropped at >= 24 Angstrom."""
    from .analysis import frame_molecules, crop_physical, log_radii, Molecule
    path = Path(path)
    radii = log_radii(path.name) if path.suffix.lower() in (".png", ".jpg", ".jpeg") else None
    if radii:
        img = load_image(path)
        img = (img - img.min()) / (np.ptp(img) + 1e-9)
        m = Molecule(id=0, bbox=(0, 0, img.shape[0], img.shape[1]), area_px=int(img.size), eccentricity=0.0,
                     solidity=1.0, skeleton_len_px=0, branch_points=0, end_points=0, compact_fraction=1.0,
                     n_cores=1, label="expert crop (Zahl, LoG-filtered)")
        mols, crops = [m], [img.astype(np.float32)]
        currents = [None]
        prefix = path.name.split("-Xp-")[0]
        df_nc = path.parent / f"{prefix}-Xp-McBSP-Freq.nc"
        cur_nc = next(iter(sorted(path.parent.glob(f"{prefix}-Xp-*ITunnel.nc"))), None)
        if use_current and df_nc.exists() and cur_nc is not None:
            try:
                from .analysis import locate_crop, current_crop
                loc = locate_crop(img, load_image(df_nc), radii)
                if loc["score"] > 0.3:          # only trust a clear match
                    currents = [current_crop(load_image(cur_nc), loc)]
                m.label += f"; current map located (match {loc['score']:.2f})"
            except Exception as e:
                m.label += f"; current map not used ({e})"
    else:
        img, mols = frame_molecules(load_image(path))
        mols = mols[:limit]
        if dx is None and path.suffix == ".nc":
            try:
                from .io import gxsm_meta
                dx = float(gxsm_meta(path).get("dx") or 0) or None
            except Exception:
                dx = None
        crops = [crop_physical(img, m, dx) if dx else crop(img, m) for m in mols]
        currents = [None] * len(mols)
    out = []
    for m, exp, cur in zip(mols, crops, currents):
        res = analyse_molecule(exp, {**m.to_dict(), "angstrom_per_px": dx,
                                     "prefiltered_LoG_radii_px": radii},
                               Path(outdir) / path.stem / f"mol_{m.id}", hard=hard,
                               guard=guard, item=f"{path.name}#mol{m.id}",
                               allowed=allowed_elements(path), exp_dx=dx, sim_filter=radii,
                               current=cur, generator=generator, exclude_label=_exclude_label(path),
                               planar_only=planar_only)
        res["used_current"] = cur is not None
        out.append({"molecule": m.to_dict(), "agent": res})
    return out
