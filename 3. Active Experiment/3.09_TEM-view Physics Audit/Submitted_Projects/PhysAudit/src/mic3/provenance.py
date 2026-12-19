"""Verifiable literature-to-decision provenance logger for Valency MCP."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PROVENANCE_PATH = Path("provenance/provenance.jsonl")

_MODEL_LABELS = {
    "sonnet": "Sonnet 5.5",
    "opus": "Opus 5.5",
    "fable": "Fable 5.2",
}


@dataclass(frozen=True)
class ProvenanceRecord:
    """Single paper-grounded scientific or modeling decision."""

    question: str
    citation: str
    passage: str
    conditions: str
    decision_changed: str
    source_url: str = ""
    recorded_at: str = ""

    def normalized(self) -> "ProvenanceRecord":
        ts = self.recorded_at or datetime.now(timezone.utc).isoformat()
        return ProvenanceRecord(
            question=self.question.strip(),
            citation=self.citation.strip(),
            passage=self.passage.strip(),
            conditions=self.conditions.strip(),
            decision_changed=self.decision_changed.strip(),
            source_url=self.source_url.strip(),
            recorded_at=ts,
        )


def log_provenance(
    record: ProvenanceRecord, path: Path | str = DEFAULT_PROVENANCE_PATH
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = record.normalized()
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
    return out


def _clean_question(raw: str) -> tuple[str, str]:
    """Normalize historical record prefixes into a uniform (stage_label, clean_title) pair."""
    q = raw.strip()
    m = re.match(r"^\[Unhobbled\s+[0-9a-f]+\s+(\w+)\s+(H\d+)\]\s*(.+)$", q)
    if m:
        model = _MODEL_LABELS.get(m.group(1), m.group(1))
        return f"v3 · Unhobbled ({model})", m.group(3).strip()

    m = re.match(r"^\[Native\s+[0-9a-f]+\s+(\w+)\s+(H\d+)\]\s*(.+)$", q)
    if m:
        model = _MODEL_LABELS.get(m.group(1), m.group(1))
        return f"v2 · Native Tools ({model})", m.group(3).strip()

    m = re.match(r"^Open audit\s+(\w+)-live\s+(H\d+)\s*·\s*(.+)$", q)
    if m:
        model = _MODEL_LABELS.get(m.group(1), m.group(1))
        return f"v1 · Baseline ({model})", m.group(3).strip()

    m = re.match(r"^\[Independent\s+([^\]]+)\]\s*(.+)$", q)
    if m:
        return f"Independent Verification ({m.group(1)})", m.group(2).strip()

    m = re.match(r"^\[H-[^\]]+\]\s*(.+)$", q)
    if m:
        body = m.group(1).strip()
        first = body.split(". ", 1)[0].rstrip(".")
        title = first if len(first) <= 125 else first[:122].rstrip() + "..."
        return "Physics Control Suite", title

    m = re.match(r"^Sonnet 5\.5 live audit,\s*turn\s*\d+\.\s*(.+)$", q)
    if m:
        return "v1 · Live Exploration (Sonnet 5.5)", m.group(1).strip()

    return "Audit Record", q[:125]


def _clean_text(text: str, limit: int = 380) -> str:
    t = " ".join(text.split())
    return t if len(t) <= limit else t[: limit - 3].rstrip() + "..."


def export_markdown(
    jsonl_path: Path | str = DEFAULT_PROVENANCE_PATH,
    md_path: Path | str = Path("provenance/PROVENANCE.md"),
) -> Path:
    src = Path(jsonl_path)
    dst = Path(md_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if src.exists():
        entries = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        entries = []

    parsed = [(_clean_question(e["question"]), e) for e in entries]
    stage_counts = Counter(stage.split(" (")[0] for (stage, _), _ in parsed)
    valency_ids = set()
    for e in entries:
        valency_ids.update(re.findall(r"\[valency:([^\]]+)\]", e.get("citation", "")))

    lines = [
        "# Literature-Grounded Provenance Log (Valency MCP) — TEAM ONE",
        "",
        "Every entry below links an experimental hypothesis to a retrieved peer-reviewed paper from "
        "**Valency MCP**, its verbatim abstract excerpt, experimental conditions, and the decision informed. "
        "The underlying append-only machine log lives in [`provenance/provenance.jsonl`](provenance.jsonl).",
        "",
        f"- **Total literature-grounded decisions:** {len(entries)}",
        f"- **Distinct Valency records cited:** {len(valency_ids)}",
        "- **Breakdown by stage:** "
        + ", ".join(f"{k}: {v}" for k, v in stage_counts.most_common()),
        "",
        "---",
        "",
    ]

    if not entries:
        lines.append("_No provenance entries recorded yet._")
    else:
        for idx, ((stage, title), item) in enumerate(parsed, start=1):
            cite = item["citation"]
            if item.get("source_url"):
                cite += f" ([link]({item['source_url']}))"
            passage = _clean_text(item.get("passage", ""), 420)
            cond = _clean_text(item.get("conditions", ""), 260)
            dec = _clean_text(item.get("decision_changed", ""), 380)
            ts = item.get("recorded_at", "")[:19].replace("T", " ") + " UTC" if item.get("recorded_at") else ""
            lines.extend(
                [
                    f"### {idx}. [{stage}] {title}",
                    f"- **Citation:** {cite}",
                    f"- **Evidence Passage:** > {passage}",
                    f"- **Conditions / Controls:** {cond}",
                    f"- **Decision Informed:** {dec}",
                    f"- **Recorded:** `{ts}`",
                    "",
                ]
            )
    dst.write_text("\n".join(lines), encoding="utf-8")
    return dst
