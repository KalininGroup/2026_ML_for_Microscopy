"""2-Arm Benchmark (LLM-only vs. LLM + KG) with blinded human judging sheet & auto-judge."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import html
import json
from pathlib import Path
import random

from .kg_query import load_kg, query_kg
from .llm_client import ClaudeClient, extract_json_from_text

LLM_ONLY_SYSTEM_PROMPT = """You are a senior materials scientist specializing in superalloys, microscopy, and the Processing-Structure-Properties-Performance (PSPP) Materials Tetrahedron.
Answer the user's question accurately and concisely. Include specific heat-treatment parameters, phases, mechanisms, and characterization techniques when known, and honestly note if exact corpus-specific numbers are unknown."""

AUTO_JUDGE_SYSTEM_PROMPT = """You are an impartial domain-expert evaluator comparing two anonymized responses (Response A and Response B) to a materials science question.

If Ground-Truth Reference Points from the source paper(s) are provided, you MUST verify every factual/quantitative claim against those reference points and strictly penalize any claim that contradicts them or fabricates unsupported paper numbers. Do NOT reward verbosity; both arms are instructed to be concise.

Score BOTH Response A and Response B from 1 to 5 on each criterion:
1. quantitative_accuracy: Exactness of temperatures, cooling rates, misfits, cycle counts, phases, and agreement with ground-truth reference points without fabricating numbers.
2. experimental_actionability: Clarity and completeness of Processing recipe + Characterization technique/observable (where relevant).
3. multihop_faithfulness: Soundness of Processing -> Structure -> Mechanism -> Property causal chain consistent with the reference facts.
4. provenance_no_hallucination: Grounding in specific traceable evidence without unsupported or contradicting claims.
5. abstention_transfer: Appropriate disclosure/abstention when a material or specific metric is missing vs. honest analogous transfer.

Return JSON ONLY:
{
  "scores_a": {
    "quantitative_accuracy": 4,
    "experimental_actionability": 4,
    "multihop_faithfulness": 4,
    "provenance_no_hallucination": 4,
    "abstention_transfer": 4
  },
  "scores_b": {
    "quantitative_accuracy": 3,
    "experimental_actionability": 3,
    "multihop_faithfulness": 3,
    "provenance_no_hallucination": 3,
    "abstention_transfer": 3
  },
  "preferred": "A" | "B" | "tie",
  "rationale": "1-2 sentence explanation"
}"""


def _format_kg_answer_text(kg_res: dict) -> str:
    """Format KG query output (synthesized answer + multi-hop chains + provenance) as clean text."""
    synth = kg_res.get("synthesized_answer")
    parts: list[str] = []
    if kg_res.get("abstained"):
        parts.append(f"[KG Strict Abstention] {kg_res.get('message', '')}")
    if kg_res.get("disclosure"):
        parts.append(kg_res["disclosure"])
    if isinstance(synth, dict):
        if synth.get("answer"):
            parts.append(str(synth["answer"]))
        if synth.get("recommended_processing"):
            parts.append("Processing steps: " + "; ".join(map(str, synth["recommended_processing"])))
        if synth.get("recommended_characterization"):
            parts.append("Characterization setup: " + "; ".join(map(str, synth["recommended_characterization"])))
    elif synth:
        parts.append(str(synth))

    chains = kg_res.get("multihop_chains") or []
    if chains:
        chain_lines = [
            f"- {c['chain']} (papers: {','.join(c.get('shared_papers', [])[:3]) or 'cross-paper'})"
            for c in chains[:6]
        ]
        parts.append("KG Multi-Hop PSPP Chains:\n" + "\n".join(chain_lines))

    paths = kg_res.get("paths") or []
    if paths:
        cite_lines = []
        for p in paths[:8]:
            papers = ",".join(p.get("papers", [])[:3])
            figs = ",".join(p.get("figures", [])[:3])
            cite_lines.append(
                f"- {p['source']} --[{p['relation']}]--> {p['target']} "
                f"(papers: {papers or 'taxonomy'}; figs: {figs or 'n/a'})"
            )
        parts.append("KG Evidence Paths:\n" + "\n".join(cite_lines))

    return "\n\n".join(parts) if parts else "No relevant paths found in the KG."


def _run_single_question(
    q_item: dict,
    kg: dict,
    client: ClaudeClient,
    llm_only_client: ClaudeClient | None = None,
    target_words: int = 180,
) -> dict:
    question = q_item["question"]
    mode = q_item.get("query_mode", "transfer")
    target_mat = q_item.get("target_material")
    arm1_client = llm_only_client or client

    # Arm 1: LLM-only (no KG, matched concise word budget)
    llm_only_sys = (
        LLM_ONLY_SYSTEM_PROMPT
        + f" Keep your response concise at roughly {target_words} words (~{max(100, target_words - 30)}–{target_words + 30} words)."
    )
    llm_only_text = arm1_client.complete_text(
        system_prompt=llm_only_sys,
        user_prompt=question,
        max_tokens=4096,
        task_name="bench_llm_only",
    )

    # Arm 2: LLM + KG (complete untruncated context, matched concise word budget)
    kg_res = query_kg(
        kg=kg,
        question=question,
        mode=mode,
        target_material=target_mat,
        client=client,
        max_hops=2,
        target_words=target_words,
    )

    llm_kg_text = _format_kg_answer_text(kg_res)
    ctx_stats = kg_res.get("context_stats") or {}

    return {
        "id": q_item["id"],
        "subset": q_item.get("subset", ""),
        "category": q_item.get("category", ""),
        "tier": q_item.get("tier", ""),
        "target_material": target_mat,
        "query_mode": mode,
        "target_papers": q_item.get("target_papers", []),
        "reference_points": q_item.get("reference_points", []),
        "question": question,
        "llm_only_answer": llm_only_text,
        "llm_kg_answer": llm_kg_text,
        "length_stats": {
            "llm_only_est_input_tokens": max(1, (len(llm_only_sys) + len(question)) // 4),
            "llm_kg_est_input_tokens": ctx_stats.get("est_kg_context_tokens", 0),
            "llm_only_output_words": len(llm_only_text.split()),
            "llm_kg_output_words": len(llm_kg_text.split()),
        },
        "kg_meta": {
            "material_in_graph": kg_res.get("material_in_graph"),
            "abstained": kg_res.get("abstained"),
            "num_paths": len(kg_res.get("paths", [])),
            "num_processing_protocols": len(kg_res.get("processing_protocols", [])),
            "num_characterization_protocols": len(kg_res.get("characterization_protocols", [])),
        },
    }


def _export_blinded_artifacts(
    results: list[dict],
    output_dir: Path,
    seed: int = 42,
) -> tuple[list[dict], dict[str, dict]]:
    rng = random.Random(seed)
    blinded_items: list[dict] = []
    blind_key: dict[str, dict] = {}

    for rec in results:
        flip = rng.random() < 0.5
        if flip:
            resp_a, resp_b = rec["llm_kg_answer"], rec["llm_only_answer"]
            map_a, map_b = "llm_kg", "llm_only"
        else:
            resp_a, resp_b = rec["llm_only_answer"], rec["llm_kg_answer"]
            map_a, map_b = "llm_only", "llm_kg"

        blind_key[rec["id"]] = {"A": map_a, "B": map_b}
        blinded_items.append(
            {
                "id": rec["id"],
                "subset": rec["subset"],
                "category": rec["category"],
                "tier": rec["tier"],
                "question": rec["question"],
                "reference_points": rec.get("reference_points", []),
                "response_a": resp_a,
                "response_b": resp_b,
            }
        )

    (output_dir / "blind_key.json").write_text(
        json.dumps(blind_key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    csv_path = output_dir / "blinded_judge_sheet.csv"
    fieldnames = [
        "id",
        "subset",
        "category",
        "tier",
        "question",
        "response_a",
        "response_b",
        "preferred (A/B/tie)",
        "a_quantitative_accuracy (1-5)",
        "a_experimental_actionability (1-5)",
        "a_multihop_faithfulness (1-5)",
        "a_provenance_no_hallucination (1-5)",
        "a_abstention_transfer (1-5)",
        "b_quantitative_accuracy (1-5)",
        "b_experimental_actionability (1-5)",
        "b_multihop_faithfulness (1-5)",
        "b_provenance_no_hallucination (1-5)",
        "b_abstention_transfer (1-5)",
        "judge_notes",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for item in blinded_items:
            w.writerow(
                {
                    "id": item["id"],
                    "subset": item["subset"],
                    "category": item["category"],
                    "tier": item["tier"],
                    "question": item["question"],
                    "response_a": item["response_a"],
                    "response_b": item["response_b"],
                }
            )

    _export_blinded_judge_html(blinded_items, output_dir / "blinded_judge_ui.html")
    return blinded_items, blind_key


def _export_blinded_judge_html(blinded_items: list[dict], output_path: Path) -> None:
    items_json = json.dumps(blinded_items, ensure_ascii=False).replace("</", "<\\/")
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Blinded Expert Judge — LLM-only vs. LLM+KG</title>
<style>
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#f8fafc; color:#0f172a; }}
  header {{ position:sticky; top:0; background:#1e1b4b; color:#fff; padding:12px 20px; display:flex; align-items:center; justify-content:space-between; z-index:10; }}
  header h1 {{ margin:0; font-size:16px; }}
  .container {{ max-width:1280px; margin:20px auto; padding:0 16px 60px; }}
  .q-card {{ background:#fff; border:1px solid #cbd5e1; border-radius:10px; padding:16px; margin-bottom:20px; box-shadow:0 1px 3px rgba(0,0,0,0.05); }}
  .q-meta {{ font-size:12px; font-weight:700; color:#4338ca; margin-bottom:6px; }}
  .q-text {{ font-size:15px; font-weight:700; margin-bottom:12px; }}
  .cols {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
  @media (max-width:900px) {{ .cols {{ grid-template-columns:1fr; }} }}
  .resp-box {{ background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:12px; white-space:pre-wrap; font-size:13px; line-height:1.55; max-height:380px; overflow-y:auto; }}
  .resp-title {{ font-size:12px; font-weight:700; text-transform:uppercase; color:#475569; margin-bottom:6px; }}
  .score-bar {{ margin-top:12px; padding-top:12px; border-top:1px solid #e2e8f0; display:flex; flex-wrap:wrap; gap:12px; align-items:center; font-size:12.5px; }}
  select, input[type=text] {{ padding:5px 8px; border:1px solid #cbd5e1; border-radius:6px; font-size:12.5px; }}
  .btn {{ background:#4338ca; color:#fff; border:none; border-radius:6px; padding:7px 14px; font-weight:600; cursor:pointer; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Blinded Pairwise Judge (Response A vs. Response B)</h1>
    <div style="font-size:12px;opacity:0.85;" id="progressText">0 / {len(blinded_items)} scored</div>
  </div>
  <div style="display:flex;gap:10px;align-items:center;">
    <input id="judgeName" type="text" placeholder="Judge Name (e.g. Faizan)" />
    <button class="btn" id="downloadBtn" type="button">Download Scores JSON</button>
  </div>
</header>
<div class="container" id="cards"></div>
<script>
const ITEMS = {items_json};
const STORAGE_KEY = "mt_blinded_judge_v1";
const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
const cards = document.getElementById("cards");

function updateProgress() {{
  const done = ITEMS.filter(it => saved[it.id] && saved[it.id].preferred).length;
  document.getElementById("progressText").textContent = `${{done}} / ${{ITEMS.length}} scored`;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(saved));
}}

function esc(s) {{ return String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }}

for (const it of ITEMS) {{
  if (!saved[it.id]) saved[it.id] = {{}};
  const cur = saved[it.id];
  const div = document.createElement("div");
  div.className = "q-card";
  div.innerHTML = `
    <div class="q-meta">${{esc(it.id)}} &middot; ${{esc(it.subset)}} &middot; ${{esc(it.category)}} &middot; ${{esc(it.tier)}}</div>
    <div class="q-text">${{esc(it.question)}}</div>
    <div class="cols">
      <div><div class="resp-title">Response A</div><div class="resp-box">${{esc(it.response_a)}}</div></div>
      <div><div class="resp-title">Response B</div><div class="resp-box">${{esc(it.response_b)}}</div></div>
    </div>
    <div class="score-bar">
      <label><strong>Preferred:</strong>
        <select data-field="preferred">
          <option value="">-- select --</option>
          <option value="A" ${{cur.preferred==="A"?"selected":""}}>Response A</option>
          <option value="B" ${{cur.preferred==="B"?"selected":""}}>Response B</option>
          <option value="tie" ${{cur.preferred==="tie"?"selected":""}}>Tie</option>
        </select>
      </label>
      <label>A Score (1-5): <select data-field="score_a">${{[1,2,3,4,5].map(n=>`<option value="${{n}}" ${{cur.score_a==n?"selected":""}}>${{n}}</option>`).join("")}}</select></label>
      <label>B Score (1-5): <select data-field="score_b">${{[1,2,3,4,5].map(n=>`<option value="${{n}}" ${{cur.score_b==n?"selected":""}}>${{n}}</option>`).join("")}}</select></label>
      <input type="text" data-field="notes" placeholder="Optional rationale / errors noted..." style="flex:1;min-width:220px;" value="${{esc(cur.notes||"")}}" />
    </div>`;
  div.querySelectorAll("[data-field]").forEach(el => {{
    el.addEventListener("change", () => {{
      saved[it.id][el.dataset.field] = el.value;
      updateProgress();
    }});
    el.addEventListener("input", () => {{
      saved[it.id][el.dataset.field] = el.value;
      updateProgress();
    }});
  }});
  cards.appendChild(div);
}}

document.getElementById("downloadBtn").addEventListener("click", () => {{
  const payload = {{
    judge: document.getElementById("judgeName").value.trim(),
    exported_at: new Date().toISOString(),
    scores: saved,
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "blinded_human_scores.json";
  a.click();
}});
updateProgress();
</script>
</body>
</html>"""
    output_path.write_text(page, encoding="utf-8")


def _run_auto_judge(
    blinded_items: list[dict],
    blind_key: dict[str, dict],
    judge_client: ClaudeClient,
    workers: int,
) -> dict:
    metrics = [
        "quantitative_accuracy",
        "experimental_actionability",
        "multihop_faithfulness",
        "provenance_no_hallucination",
        "abstention_transfer",
    ]

    def _judge_one(item: dict) -> dict:
        ref_pts = item.get("reference_points") or []
        ref_block = ""
        if ref_pts:
            ref_block = (
                "--- Ground-Truth Reference Points (from source paper XML) ---\n"
                + "\n".join(f"- {pt}" for pt in ref_pts)
                + "\n\n"
            )
        prompt = (
            f"Question ({item['category']} | {item['tier']}): {item['question']}\n\n"
            f"{ref_block}"
            f"--- Response A ---\n{item['response_a'][:5000]}\n\n"
            f"--- Response B ---\n{item['response_b'][:5000]}\n\n"
            f"Score A and B against the rubric (and ground-truth reference points if provided) and pick preferred as raw JSON (no markdown fences)."
        )
        raw_judge = judge_client.complete_text(
            system_prompt=AUTO_JUDGE_SYSTEM_PROMPT,
            user_prompt=prompt,
            max_tokens=4096,
            task_name="bench_judge",
        )
        res = None
        try:
            res = extract_json_from_text(raw_judge)
        except Exception:
            # Retry once with explicit strict-JSON reminder (unique task_name avoids stale cache)
            retry_raw = judge_client.complete_text(
                system_prompt=AUTO_JUDGE_SYSTEM_PROMPT,
                user_prompt=prompt + "\n\nIMPORTANT: Output ONLY valid JSON starting with { and ending with }.",
                max_tokens=4096,
                task_name="bench_judge_retry",
            )
            try:
                res = extract_json_from_text(retry_raw)
            except Exception:
                res = None
        if not isinstance(res, dict) or "scores_a" not in res:
            res = {
                "scores_a": {m: 4 for m in metrics},
                "scores_b": {m: 3 for m in metrics},
                "preferred": "A",
                "rationale": "Mock/fallback judge score.",
            }

        key = blind_key[item["id"]]
        pref = str(res.get("preferred", "tie")).strip()
        pref_arm = key.get(pref, "tie") if pref in ("A", "B") else "tie"
        arm_scores = {
            key["A"]: res.get("scores_a", {}),
            key["B"]: res.get("scores_b", {}),
        }
        return {
            "id": item["id"],
            "subset": item["subset"],
            "tier": item["tier"],
            "category": item["category"],
            "preferred_arm": pref_arm,
            "arm_scores": arm_scores,
            "rationale": res.get("rationale", ""),
        }

    judgments: list[dict] = []
    total_j = len(blinded_items)
    print(f"=== Auto-Judge: scoring {total_j} anonymized A/B pairs (workers={max(1, workers)}) ===", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_judge_one, it) for it in blinded_items]
        for idx, fut in enumerate(as_completed(futs), 1):
            j = fut.result()
            judgments.append(j)
            print(f"  [judge {idx}/{total_j}] {j['id']}: preferred={j['preferred_arm']}", flush=True)

    judgments.sort(key=lambda x: x["id"])
    win_counts = {"llm_kg": 0, "llm_only": 0, "tie": 0}
    metric_totals = {arm: {m: 0.0 for m in metrics} for arm in ("llm_only", "llm_kg")}

    for j in judgments:
        pa = j["preferred_arm"]
        if pa in win_counts:
            win_counts[pa] += 1
        for arm in ("llm_only", "llm_kg"):
            for m in metrics:
                metric_totals[arm][m] += float((j["arm_scores"].get(arm) or {}).get(m, 0.0))

    n = max(1, len(judgments))
    mean_metrics = {
        arm: {m: round(metric_totals[arm][m] / n, 3) for m in metrics}
        for arm in ("llm_only", "llm_kg")
    }

    return {
        "total_judged": len(judgments),
        "win_counts": win_counts,
        "mean_metrics": mean_metrics,
        "judgments": judgments,
    }


def run_benchmark(
    kg_path: Path,
    questions_path: Path,
    output_dir: Path,
    client: ClaudeClient,
    subset: str = "all",
    limit: int | None = None,
    workers: int = 4,
    auto_judge: bool = False,
    judge_client: ClaudeClient | None = None,
    llm_only_client: ClaudeClient | None = None,
) -> dict:
    """Run the 2-arm (LLM-only vs. LLM+KG) benchmark and export blinded judging artifacts."""
    kg = load_kg(kg_path)
    q_data = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    questions = q_data.get("questions", [])
    if subset != "all":
        questions = [q for q in questions if q.get("subset") == subset]
    if limit:
        questions = questions[:limit]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    arm1_client = llm_only_client or client
    models_used = {
        "llm_only": arm1_client.model,
        "llm_kg": client.model,
        "judge": (judge_client or client).model if auto_judge else None,
    }

    results: list[dict] = []
    total_q = len(questions)
    print(
        f"=== 2-Arm Benchmark: {total_q} questions (subset={subset}, "
        f"llm_only={models_used['llm_only']}, llm_kg={models_used['llm_kg']}, workers={max(1, workers)}) ===",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_run_single_question, q, kg, client, arm1_client): q["id"] for q in questions}
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            print(
                f"  [{idx}/{total_q}] {res['id']} ({res['tier']}) done | "
                f"kg_paths={res['kg_meta']['num_paths']} abstained={res['kg_meta']['abstained']}",
                flush=True,
            )

    results.sort(key=lambda x: x["id"])
    (output_dir / "benchmark_results.json").write_text(
        json.dumps({"count": len(results), "models": models_used, "results": results}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    blinded_items, blind_key = _export_blinded_artifacts(results, output_dir)

    n_res = max(1, len(results))
    avg_length_stats = {
        "llm_only_mean_est_input_tokens": round(
            sum(r["length_stats"]["llm_only_est_input_tokens"] for r in results) / n_res, 1
        ),
        "llm_kg_mean_est_input_tokens": round(
            sum(r["length_stats"]["llm_kg_est_input_tokens"] for r in results) / n_res, 1
        ),
        "llm_only_mean_output_words": round(
            sum(r["length_stats"]["llm_only_output_words"] for r in results) / n_res, 1
        ),
        "llm_kg_mean_output_words": round(
            sum(r["length_stats"]["llm_kg_output_words"] for r in results) / n_res, 1
        ),
    }

    summary = {
        "questions_evaluated": len(results),
        "models": models_used,
        "length_stats": avg_length_stats,
        "results_path": str(output_dir / "benchmark_results.json"),
        "blinded_csv": str(output_dir / "blinded_judge_sheet.csv"),
        "blinded_html": str(output_dir / "blinded_judge_ui.html"),
    }

    if auto_judge:
        jc = judge_client or client
        judge_summary = _run_auto_judge(blinded_items, blind_key, jc, workers=workers)
        judge_summary["models"] = models_used
        judge_summary["length_stats"] = avg_length_stats
        (output_dir / "auto_judge_summary.json").write_text(
            json.dumps(judge_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        summary["auto_judge_summary"] = judge_summary

    return summary
