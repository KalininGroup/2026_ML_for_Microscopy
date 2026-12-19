#!/usr/bin/env python3
"""Unified CLI for the Materials Tetrahedron automated question-generation and KG pipeline."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import tempfile
import threading

# Allow direct execution via `python3 tetrahedron_kg/run_pipeline.py ...`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tetrahedron_kg.consolidate_kg import consolidate_kg
from tetrahedron_kg.eval_benchmark import run_benchmark
from tetrahedron_kg.eval_lopo import run_lopo_eval
from tetrahedron_kg.figure_triage import evaluate_triage_on_faizan, triage_figure
from tetrahedron_kg.kg_builder import build_kg, save_all_kg_exports
from tetrahedron_kg.kg_extractor import extract_triplets_from_qa
from tetrahedron_kg.kg_query import load_kg, query_kg
from tetrahedron_kg.llm_client import ClaudeClient, DEFAULT_CLAUDE_MODEL
from tetrahedron_kg.prepare_exemplars import build_exemplars
from tetrahedron_kg.qa_answerer import answer_question
from tetrahedron_kg.question_generator import generate_questions_for_paper
from tetrahedron_kg.xml_parser import discover_papers, find_paper_xml, parse_paper_for_kg

PKG_DIR = REPO_ROOT / "tetrahedron_kg"
DEFAULT_ANNOTATIONS = REPO_ROOT / "annotation_dashboard" / "materials_tetrahedron_annotations.json"
DEFAULT_SUPERALLOY = REPO_ROOT / "superalloy"
DEFAULT_EXEMPLARS = PKG_DIR / "data" / "expert_exemplars.json"
DEFAULT_SPLIT = PKG_DIR / "data" / "corpus_split.json"
DEFAULT_BENCHMARK_QS = PKG_DIR / "data" / "benchmark_questions.json"
DEFAULT_CACHE = PKG_DIR / "cache"
DEFAULT_OUTPUT = PKG_DIR / "output"


def cmd_prepare(args: argparse.Namespace) -> None:
    res = build_exemplars(
        annotations_path=args.annotations,
        superalloy_dir=args.superalloy_dir,
        output_path=args.output,
    )
    print(
        f"Built {args.output}: {res['paper_count']} papers, "
        f"{res['figure_count']} figures, {res['question_count']} unique questions."
    )
    print("Archetypes:", res["archetype_counts"])


def cmd_triage(args: argparse.Namespace) -> None:
    if args.eval_on_faizan:
        report = evaluate_triage_on_faizan(args.annotations, args.superalloy_dir)
        print(
            f"Faizan 5-paper triage: TP={report['tp']} FP={report['fp']} "
            f"FN={report['fn']} TN={report['tn']} | "
            f"Precision={report['precision']:.3f} Recall={report['recall']:.3f} F1={report['f1']:.3f}"
        )
        for p in report["per_paper"]:
            print(
                f"  {p['paper_id']}: total={p['total_figures']} "
                f"expert={p['expert_selected']} triage={p['triage_selected']} "
                f"(TP={p['tp']} FP={p['fp']} FN={p['fn']} TN={p['tn']})"
            )
        if report["false_negatives"]:
            print("False Negatives:")
            for fn in report["false_negatives"]:
                print(f"  - {fn['paper_id']} {fn['label']} ({fn['reason']}): {fn['caption']}")
    if args.all_corpus:
        papers = discover_papers(args.superalloy_dir)
        total_figs = kept = 0
        cats: dict[str, int] = {}
        for p in papers:
            parsed = parse_paper_for_kg(Path(p["xml_path"]))
            for fig in parsed["figures"]:
                total_figs += 1
                res = triage_figure(fig)
                if res["keep"]:
                    kept += 1
                cats[res["category"]] = cats.get(res["category"], 0) + 1
        print(f"Full corpus ({len(papers)} papers): kept {kept}/{total_figs} figures ({kept/max(1,total_figs)*100:.1f}%)")
        print("Categories:", cats)


def _load_per_paper_triplets(per_paper_dir: Path) -> list[dict]:
    triplets: list[dict] = []
    if not per_paper_dir.is_dir():
        return triplets
    for pfile in sorted(per_paper_dir.glob("*.json")):
        rec = json.loads(pfile.read_text(encoding="utf-8"))
        triplets.extend(rec.get("triplets", []))
    return triplets


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
            json.dump(payload, tmp_f, indent=2, ensure_ascii=False)
            tmp_f.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _process_seed_paper(
    pid: str,
    fig_exs: list[dict],
    args: argparse.Namespace,
    client: ClaudeClient,
    per_paper_dir: Path,
) -> dict:
    ckpt = per_paper_dir / f"{pid}.json"
    if ckpt.is_file() and not args.force and not args.dry_run:
        prev = json.loads(ckpt.read_text(encoding="utf-8"))
        return {
            "paper_id": pid,
            "status": "cached",
            "questions": len(prev.get("qa_records", [])),
            "triplets": len(prev.get("triplets", [])),
        }

    xml_path = find_paper_xml(args.superalloy_dir, pid)
    if xml_path is None:
        return {"paper_id": pid, "status": "missing_xml", "questions": 0, "triplets": 0}

    parsed = parse_paper_for_kg(xml_path)
    fig_map = {f["id"]: f for f in parsed["figures"]}
    paper_triplets: list[dict] = []
    paper_qa: list[dict] = []
    warnings: list[str] = []

    tasks: list[tuple[dict, dict]] = []
    for ex in fig_exs:
        fig = fig_map.get(ex["figure_id"])
        if not fig:
            continue
        for q_item in ex["questions"]:
            tasks.append((fig, q_item))

    def _run_seed_q(fig: dict, q_item: dict) -> tuple[dict, list[dict]]:
        qa = answer_question(
            parsed_paper=parsed,
            figure=fig,
            question=q_item["question"],
            client=client,
            hint=q_item.get("hint", ""),
        )
        qa_rec = {
            "paper_id": pid,
            "figure_id": fig["id"],
            "figure_label": fig["label"],
            "question": q_item["question"],
            "qa": qa,
        }
        triplets = extract_triplets_from_qa(
            paper_meta=parsed["metadata"],
            figure=fig,
            question=q_item["question"],
            qa_result=qa,
            client=client,
            question_source="expert",
            refine=not args.no_refine,
        )
        return qa_rec, triplets

    q_workers = max(1, args.q_workers)
    with ThreadPoolExecutor(max_workers=q_workers) as q_pool:
        futs = {q_pool.submit(_run_seed_q, fig, q_item): fig for fig, q_item in tasks}
        for fut in as_completed(futs):
            fig = futs[fut]
            try:
                qa_rec, triplets = fut.result()
                paper_qa.append(qa_rec)
                paper_triplets.extend(triplets)
            except Exception as exc:
                warnings.append(f"{fig['label']}: {exc}")

    _write_json_atomic(
        ckpt,
        {"paper_id": pid, "qa_records": paper_qa, "triplets": paper_triplets},
    )
    return {
        "paper_id": pid,
        "status": "done",
        "questions": len(paper_qa),
        "triplets": len(paper_triplets),
        "warnings": warnings,
    }


def cmd_seed_kg(args: argparse.Namespace) -> None:
    if not args.exemplars.is_file():
        build_exemplars(args.annotations, args.superalloy_dir, args.exemplars)
    ex_data = json.loads(args.exemplars.read_text(encoding="utf-8"))
    client = ClaudeClient(
        model=args.model,
        workspace_id=args.workspace_id,
        cache_dir=args.cache_dir,
        dry_run=args.dry_run,
    )

    by_paper: dict[str, list[dict]] = {}
    for ex in ex_data.get("exemplars", []):
        by_paper.setdefault(ex["paper_id"], []).append(ex)

    target_pids = [pid for pid in by_paper if (not args.papers or pid in args.papers)]
    out_dir = args.output_dir / "seed_kg"
    per_paper_dir = out_dir / "per_paper"
    per_paper_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, args.workers)

    print(
        f"=== Seed KG: {len(target_pids)} expert-annotated paper(s) "
        f"(model={args.model}, workers={workers}, q_workers={max(1, args.q_workers)}) ===",
        flush=True,
    )

    export_lock = threading.Lock()
    completed = 0
    total = len(target_pids)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_process_seed_paper, pid, by_paper[pid], args, client, per_paper_dir): pid
            for pid in target_pids
        }
        for fut in as_completed(futures):
            res = fut.result()
            with export_lock:
                completed += 1
                pid = res["paper_id"]
                for w in res.get("warnings", []):
                    print(f"  WARN {pid} {w}", flush=True)
                if res["status"] == "cached":
                    print(
                        f"[{completed}/{total}] {pid}: CACHED checkpoint "
                        f"({res['questions']} Qs, {res['triplets']} triplets)",
                        flush=True,
                    )
                elif res["status"] == "missing_xml":
                    print(f"[{completed}/{total}] {pid}: MISSING XML, skipping", flush=True)
                else:
                    all_triplets = _load_per_paper_triplets(per_paper_dir)
                    kg = build_kg(all_triplets)
                    save_all_kg_exports(kg, out_dir)
                    print(
                        f"[{completed}/{total}] {pid} done: {res['questions']} Qs, +{res['triplets']} triplets | "
                        f"Cumulative KG: {kg['stats']['num_nodes']} nodes, {kg['stats']['num_edges']} edges, "
                        f"{kg['stats']['num_papers']} papers",
                        flush=True,
                    )

    all_triplets = _load_per_paper_triplets(per_paper_dir)
    kg = build_kg(all_triplets)
    paths = save_all_kg_exports(kg, out_dir)
    print(f"Seed KG complete: {kg['stats']}", flush=True)
    print("Exports:", paths, flush=True)


def _process_auto_paper(
    pid: str,
    exemplars: list[dict],
    args: argparse.Namespace,
    client: ClaudeClient,
    per_paper_dir: Path,
) -> dict:
    ckpt = per_paper_dir / f"{pid}.json"
    if ckpt.is_file() and not args.force and not args.dry_run:
        prev = json.loads(ckpt.read_text(encoding="utf-8"))
        return {
            "paper_id": pid,
            "status": "cached",
            "triaged_in_figures": prev.get("triaged_in_figures", 0),
            "total_figures": prev.get("total_figures", 0),
            "questions": prev.get("generated_question_count", 0),
            "triplets": len(prev.get("triplets", [])),
        }

    xml_path = find_paper_xml(args.superalloy_dir, pid)
    if xml_path is None:
        return {"paper_id": pid, "status": "missing_xml", "questions": 0, "triplets": 0}

    parsed = parse_paper_for_kg(xml_path)
    fig_map = {f["id"]: f for f in parsed["figures"]}
    q_workers = max(1, args.q_workers)

    q_out = generate_questions_for_paper(
        parsed_paper=parsed,
        exemplars=exemplars,
        client=client,
        include_all_figures=args.include_all_figures,
        q_workers=q_workers,
    )
    warnings: list[str] = list(q_out.get("warnings", []))
    print(
        f"  [{pid}] generated {q_out['generated_question_count']} Qs across "
        f"{q_out['triaged_in_figures']}/{q_out['total_figures']} figs -> extracting QA & KG...",
        flush=True,
    )

    tasks: list[tuple[dict, dict]] = []
    for fig_rec in q_out["figures"]:
        fig = fig_map.get(fig_rec["figure_id"])
        if not fig:
            continue
        for q_item in fig_rec["questions"]:
            tasks.append((fig, q_item))

    def _run_auto_q(fig: dict, q_item: dict) -> list[dict]:
        qa = answer_question(
            parsed_paper=parsed,
            figure=fig,
            question=q_item["question"],
            client=client,
            hint=q_item.get("answer_hint", ""),
        )
        return extract_triplets_from_qa(
            paper_meta=parsed["metadata"],
            figure=fig,
            question=q_item["question"],
            qa_result=qa,
            client=client,
            question_source="auto",
            refine=not args.no_refine,
        )

    paper_triplets: list[dict] = []
    if tasks:
        with ThreadPoolExecutor(max_workers=q_workers) as q_pool:
            futs = {q_pool.submit(_run_auto_q, fig, q_item): fig for fig, q_item in tasks}
            for fut in as_completed(futs):
                fig = futs[fut]
                try:
                    paper_triplets.extend(fut.result())
                except Exception as exc:
                    warnings.append(f"{fig['label']}: {exc}")

    _write_json_atomic(
        ckpt,
        {
            "paper_id": pid,
            "triaged_in_figures": q_out["triaged_in_figures"],
            "total_figures": q_out["total_figures"],
            "generated_question_count": q_out["generated_question_count"],
            "questions": q_out,
            "triplets": paper_triplets,
        },
    )

    return {
        "paper_id": pid,
        "status": "done",
        "title": parsed["metadata"]["title"][:65],
        "triaged_in_figures": q_out["triaged_in_figures"],
        "total_figures": q_out["total_figures"],
        "questions": q_out["generated_question_count"],
        "triplets": len(paper_triplets),
        "warnings": warnings,
    }


def cmd_auto_kg(args: argparse.Namespace) -> None:
    if not args.exemplars.is_file():
        build_exemplars(args.annotations, args.superalloy_dir, args.exemplars)
    ex_data = json.loads(args.exemplars.read_text(encoding="utf-8"))
    exemplars = ex_data.get("exemplars", [])
    client = ClaudeClient(
        model=args.model,
        workspace_id=args.workspace_id,
        cache_dir=args.cache_dir,
        dry_run=args.dry_run,
    )

    target_pids: list[str] = []
    if args.papers:
        target_pids = list(args.papers)
    elif args.split_file.is_file():
        split = json.loads(args.split_file.read_text(encoding="utf-8"))
        target_pids = [p["paper_id"] for p in split.get("kg_build", [])]
    else:
        target_pids = [p["paper_id"] for p in discover_papers(args.superalloy_dir)]

    if args.limit:
        target_pids = target_pids[: args.limit]

    out_dir = args.output_dir / "auto_kg"
    per_paper_dir = out_dir / "per_paper"
    per_paper_dir.mkdir(parents=True, exist_ok=True)
    seed_per_paper_dir = args.output_dir / "seed_kg" / "per_paper"
    workers = max(1, args.workers)

    print(
        f"=== Auto KG: {len(target_pids)} paper(s) from kg_build split "
        f"(model={args.model}, workers={workers}, q_workers={max(1, args.q_workers)}, include_seed={args.include_seed}) ===",
        flush=True,
    )

    export_lock = threading.Lock()
    completed = 0
    total = len(target_pids)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_process_auto_paper, pid, exemplars, args, client, per_paper_dir): pid
            for pid in target_pids
        }
        for fut in as_completed(futures):
            pid = futures[fut]
            try:
                res = fut.result()
            except Exception as exc:
                with export_lock:
                    completed += 1
                    print(f"[{completed}/{total}] {pid} FAILED: {exc}", flush=True)
                continue

            with export_lock:
                completed += 1
                for w in res.get("warnings", []):
                    print(f"  WARN {pid} {w}", flush=True)
                if res["status"] == "cached":
                    print(
                        f"[{completed}/{total}] {pid}: CACHED checkpoint "
                        f"({res['questions']} Qs, {res['triplets']} triplets)",
                        flush=True,
                    )
                elif res["status"] == "missing_xml":
                    print(f"[{completed}/{total}] {pid}: MISSING XML, skipping", flush=True)
                else:
                    all_triplets = _load_per_paper_triplets(per_paper_dir)
                    if args.include_seed:
                        all_triplets = _load_per_paper_triplets(seed_per_paper_dir) + all_triplets
                    kg = build_kg(all_triplets)
                    save_all_kg_exports(kg, out_dir)
                    print(
                        f"[{completed}/{total}] {pid} done ({res.get('title', '')}...): "
                        f"triaged {res['triaged_in_figures']}/{res['total_figures']} figs, "
                        f"{res['questions']} Qs, +{res['triplets']} triplets | "
                        f"Cumulative KG: {kg['stats']['num_nodes']} nodes, {kg['stats']['num_edges']} edges, "
                        f"{kg['stats']['num_papers']} papers",
                        flush=True,
                    )

    all_triplets = _load_per_paper_triplets(per_paper_dir)
    if args.include_seed:
        all_triplets = _load_per_paper_triplets(seed_per_paper_dir) + all_triplets
    kg = build_kg(all_triplets)
    paths = save_all_kg_exports(kg, out_dir)
    print(f"Auto KG complete: {kg['stats']}", flush=True)
    print("Exports:", paths, flush=True)


def cmd_eval_lopo(args: argparse.Namespace) -> None:
    if not args.exemplars.is_file():
        build_exemplars(args.annotations, args.superalloy_dir, args.exemplars)
    client = ClaudeClient(
        model=args.model,
        workspace_id=args.workspace_id,
        cache_dir=args.cache_dir,
        dry_run=args.dry_run,
    )
    report = run_lopo_eval(
        exemplars_path=args.exemplars,
        superalloy_dir=args.superalloy_dir,
        output_path=args.output_dir / "lopo_eval.json",
        client=client,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


def cmd_query(args: argparse.Namespace) -> None:
    kg = load_kg(args.kg_path)
    client = (
        ClaudeClient(
            model=args.model,
            workspace_id=args.workspace_id,
            cache_dir=args.cache_dir,
            dry_run=args.dry_run,
        )
        if args.synthesize
        else None
    )
    res = query_kg(
        kg=kg,
        question=args.question,
        mode=args.mode,
        target_material=args.material,
        client=client,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def cmd_consolidate(args: argparse.Namespace) -> None:
    kg = load_kg(args.input_kg)
    consolidated, report = consolidate_kg(kg)
    out_dir = args.out_dir or (args.output_dir / "consolidated_kg")
    paths = save_all_kg_exports(consolidated, out_dir)
    _write_json_atomic(out_dir / "consolidation_report.json", report)
    print("Consolidation report:", json.dumps({k: v for k, v in report.items() if k != "top_merged_groups"}, indent=2))
    print("Consolidated KG exports:", paths)


def cmd_benchmark(args: argparse.Namespace) -> None:
    client = ClaudeClient(
        model=args.model,
        workspace_id=args.workspace_id,
        cache_dir=args.cache_dir,
        dry_run=args.dry_run,
    )
    llm_only_client = (
        ClaudeClient(
            model=args.llm_only_model,
            workspace_id=args.workspace_id,
            cache_dir=args.cache_dir,
            dry_run=args.dry_run,
        )
        if args.llm_only_model
        else None
    )
    judge_client = (
        ClaudeClient(
            model=args.judge_model or args.model,
            workspace_id=args.workspace_id,
            cache_dir=args.cache_dir,
            dry_run=args.dry_run,
        )
        if args.auto_judge
        else None
    )
    out_dir = args.bench_out_dir or (args.output_dir / "benchmark")
    summary = run_benchmark(
        kg_path=args.kg_path,
        questions_path=args.questions,
        output_dir=out_dir,
        client=client,
        subset=args.subset,
        limit=args.limit,
        workers=max(1, args.workers),
        auto_judge=args.auto_judge,
        judge_client=judge_client,
        llm_only_client=llm_only_client,
    )
    print("Benchmark summary:", json.dumps(summary, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Materials Tetrahedron automated QA & KG pipeline")
    p.add_argument("--superalloy-dir", type=Path, default=DEFAULT_SUPERALLOY)
    p.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    p.add_argument("--exemplars", type=Path, default=DEFAULT_EXEMPLARS)
    p.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--model", default=DEFAULT_CLAUDE_MODEL)
    p.add_argument("--workspace-id", default=None, help="Optional Anthropic workspace ID (or set ANTHROPIC_WORKSPACE_ID)")
    p.add_argument("--dry-run", action="store_true", help="Run offline with deterministic mock Claude responses")

    sub = p.add_subparsers(dest="command", required=True)

    sp_prep = sub.add_parser("prepare", help="Clean expert annotations into expert_exemplars.json")
    sp_prep.add_argument("--output", type=Path, default=DEFAULT_EXEMPLARS)
    sp_prep.set_defaults(func=cmd_prepare)

    sp_tri = sub.add_parser("triage", help="Evaluate or run rule-based figure triage")
    sp_tri.add_argument("--eval-on-faizan", action="store_true")
    sp_tri.add_argument("--all-corpus", action="store_true")
    sp_tri.set_defaults(func=cmd_triage)

    sp_seed = sub.add_parser("seed-kg", help="Build seed KG from Faizan's 5 expert-annotated papers")
    sp_seed.add_argument("--papers", nargs="*", help="Optional subset of paper IDs")
    sp_seed.add_argument("--workers", type=int, default=4, help="Number of parallel paper workers (default: 4)")
    sp_seed.add_argument("--q-workers", type=int, default=4, help="Number of parallel figure/question workers per paper (default: 4)")
    sp_seed.add_argument("--no-refine", action="store_true")
    sp_seed.add_argument("--force", action="store_true", help="Re-process papers even if checkpoint exists")
    sp_seed.set_defaults(func=cmd_seed_kg)

    sp_auto = sub.add_parser("auto-kg", help="Run automated triage -> QA -> KG on new papers")
    sp_auto.add_argument("--papers", nargs="*", help="Specific paper IDs to process")
    sp_auto.add_argument("--limit", type=int, default=None, help="Max papers to process")
    sp_auto.add_argument("--workers", type=int, default=4, help="Number of parallel paper workers (default: 4)")
    sp_auto.add_argument("--q-workers", type=int, default=4, help="Number of parallel figure/question workers per paper (default: 4)")
    sp_auto.add_argument("--include-all-figures", action="store_true")
    sp_auto.add_argument("--include-seed", action="store_true", help="Merge seed_kg triplets into the output KG")
    sp_auto.add_argument("--no-refine", action="store_true")
    sp_auto.add_argument("--force", action="store_true", help="Re-process papers even if checkpoint exists")
    sp_auto.set_defaults(func=cmd_auto_kg)

    sp_lopo = sub.add_parser("eval-lopo", help="Leave-One-Paper-Out evaluation on Faizan's 5 papers")
    sp_lopo.set_defaults(func=cmd_eval_lopo)

    sp_q = sub.add_parser("query", help="Query a built KG for PSPP paths and experimental protocols")
    sp_q.add_argument("question", help="Natural language question")
    sp_q.add_argument("--kg-path", type=Path, default=DEFAULT_OUTPUT / "seed_kg" / "kg_nodes_edges.json")
    sp_q.add_argument("--mode", choices=("strict", "transfer"), default="transfer")
    sp_q.add_argument("--material", default=None, help="Optional target material name to check in KG")
    sp_q.add_argument("--synthesize", action="store_true", help="Synthesize protocol answer via Claude")
    sp_q.set_defaults(func=cmd_query)

    sp_con = sub.add_parser("consolidate", help="Apply processing-preserving entity consolidation to a built KG")
    sp_con.add_argument("--input-kg", type=Path, default=DEFAULT_OUTPUT / "auto_kg" / "kg_nodes_edges.json")
    sp_con.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: <output-dir>/consolidated_kg)")
    sp_con.set_defaults(func=cmd_consolidate)

    sp_bench = sub.add_parser("benchmark", help="Run 2-arm (LLM-only vs. LLM+KG) benchmark and generate blinded judging files")
    sp_bench.add_argument("--kg-path", type=Path, default=DEFAULT_OUTPUT / "consolidated_kg" / "kg_nodes_edges.json")
    sp_bench.add_argument("--questions", type=Path, default=DEFAULT_BENCHMARK_QS)
    sp_bench.add_argument("--subset", choices=("all", "in_graph", "holdout"), default="all")
    sp_bench.add_argument("--limit", type=int, default=None)
    sp_bench.add_argument("--workers", type=int, default=4)
    sp_bench.add_argument("--auto-judge", action="store_true", help="Also run an LLM judge on anonymized pairs")
    sp_bench.add_argument("--llm-only-model", default=None, help="Optional Claude model ID for Arm 1 (LLM-only)")
    sp_bench.add_argument("--judge-model", default=None, help="Optional Claude model ID for auto-judge")
    sp_bench.add_argument("--bench-out-dir", type=Path, default=None)
    sp_bench.set_defaults(func=cmd_benchmark)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
