"""Run Cycle 7 (Live Valency MCP Attribution) directly on an existing multimodal_defect_catalog.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spectrotrack.valency_agent import run_valency_attribution_cycle
from spectrotrack.visualize import plot_valency_keyword_trends


def main():
    parser = argparse.ArgumentParser(description="Execute live Valency MCP attribution on existing defect catalog.")
    parser.add_argument("--catalog", type=Path, default=ROOT / "outputs" / "real_run" / "multimodal_defect_catalog.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "real_run" / "valency_mcp")
    parser.add_argument("--material", type=str, default="MoS2")
    args = parser.parse_args()

    df = pd.read_csv(args.catalog)
    cards, audit = run_valency_attribution_cycle(df, args.out_dir, material=args.material, attempt_live_mcp=True)
    plot_valency_keyword_trends(audit, args.out_dir / "fig7_valency_trends.png")
    print("Connection status:", audit.get("connection_status"))
    print("Tools chained:", audit.get("multi_tool_chain", {}).get("tools_invoked", []))
    print("Enriched:", len(audit.get("multi_tool_chain", {}).get("enriched_papers", [])),
          "Similar:", len(audit.get("multi_tool_chain", {}).get("similar_papers", [])),
          "Citing:", len(audit.get("multi_tool_chain", {}).get("citing_papers", [])),
          "BibTeX bytes:", len(audit.get("multi_tool_chain", {}).get("bibtex", "")))
    for c in cards:
        top = c.candidate_identities[0] if c.candidate_identities else {}
        print(f"  {c.uid} -> {top.get('defect_family')} (score={top.get('composite_evidence_score')}, obs={top.get('observable_fit_score')}, lit={top.get('valency_literature_score')})")
    print(f"Report written to: {args.out_dir / 'valency_attribution_report.md'}")


if __name__ == "__main__":
    main()
