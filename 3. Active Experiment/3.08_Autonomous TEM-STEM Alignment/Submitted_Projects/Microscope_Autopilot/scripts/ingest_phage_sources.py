"""Isolated sidecar ingestion & audit script for phage/metagenome reference cohorts.

Queries ENA and NCBI metadata APIs with a hard per-request timeout (default 8 s) and
graceful offline fallback so it never hangs. Optionally analyzes any local FASTA,
FASTQ, or JSON files dropped into ``data/phage_raw/`` (git-ignored) for real GC%,
length distribution, and k-mer/repeat-motif density.

Writes:
  - ``results/phage_datasets_manifest.json`` (auditable metadata & status manifest)
  - ``docs/figures/phage_landscape.png`` (dark-mode multi-panel audit figure, when
    ``--plot`` is set or run via default ``main``)

This script is completely isolated from ``submissions/tem_align.py``.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = ROOT / "data" / "phage_raw"
DEFAULT_MANIFEST = ROOT / "results" / "phage_datasets_manifest.json"
DEFAULT_FIGURE = ROOT / "docs" / "figures" / "phage_landscape.png"

JGI_ACKNOWLEDGMENT = (
    "sequence data were produced by the US Department of Energy Joint Genome Institute, "
    "http://www.jgi.doe.gov/, in collaboration with the user community"
)

COHORTS: list[dict[str, Any]] = [
    {
        "id": "img_vr_v4",
        "label": "IMG/VR v4",
        "modality": "Viral UViG (JGI)",
        "accessions": [
            {"accession": "IMGVR_UViG_3300018494_000083", "kind": "uvig"},
        ],
    },
    {
        "id": "ena_assemblies",
        "label": "ENA assemblies",
        "modality": "Metagenome assemblies (ENA)",
        "accessions": [
            {"accession": "PRJEB103316", "kind": "bioproject"},
            {"accession": "PRJEB103709", "kind": "bioproject"},
        ],
    },
    {
        "id": "spire_assemblies",
        "label": "SPIRE assemblies",
        "modality": "SPIRE MAG/assembly studies (ENA)",
        "accessions": [
            {"accession": "PRJEB94183", "kind": "bioproject"},
            {"accession": "PRJEB91800", "kind": "bioproject"},
            {"accession": "PRJEB91474", "kind": "bioproject"},
        ],
    },
    {
        "id": "goat_deer_short_reads",
        "label": "Goat/deer short reads",
        "modality": "Illumina short reads (SRA/ENA)",
        "accessions": [
            {"accession": "SRR14556454", "kind": "sra_run"},
            {"accession": "SRR14556460", "kind": "sra_run"},
            {"accession": "SRR14556491", "kind": "sra_run"},
            {"accession": "SRR14556495", "kind": "sra_run"},
            {"accession": "SRR14556505", "kind": "sra_run"},
            {"accession": "SRR14556516", "kind": "sra_run"},
            {"accession": "SRR12529367", "kind": "sra_run"},
        ],
    },
    {
        "id": "hanwoo_cattle_nanopore",
        "label": "Hanwoo cattle nanopore",
        "modality": "ONT nanopore reads (NCBI/ENA)",
        "accessions": [
            {"accession": "PRJNA1522089", "kind": "bioproject"},
            {"accession": "SRR40466148", "kind": "sra_run"},
            {"accession": "SRR40466149", "kind": "sra_run"},
            {"accession": "SRR40466150", "kind": "sra_run"},
            {"accession": "SRR40466151", "kind": "sra_run"},
            {"accession": "SRR40466152", "kind": "sra_run"},
        ],
    },
]

ENA_RUN_FIELDS = (
    "run_accession,study_accession,sample_accession,experiment_accession,"
    "instrument_platform,instrument_model,library_strategy,library_layout,"
    "read_count,base_count,fastq_bytes,submitted_bytes,scientific_name,"
    "first_public,study_title"
)

ENA_STUDY_FIELDS = (
    "study_accession,secondary_study_accession,study_title,center_name,"
    "first_public,description"
)

USER_AGENT = "Microscope-Autopilot-PhageAudit/1.0 (https://github.com/francolinx/Microscope-Autopilot)"


def _http_get(url: str, timeout_s: float) -> tuple[str, int | None, bytes, float, str | None]:
    """Perform a single HTTP GET with a hard timeout. Never raises."""
    t0 = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json, text/html;q=0.8"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read()
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return "ok", int(resp.status), body, ms, None
    except urllib.error.HTTPError as exc:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        status = int(exc.code)
        tag = "not_found" if status in (204, 404) else f"http_{status}"
        return tag, status, b"", ms, f"HTTP {status}: {exc.reason}"
    except TimeoutError:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return "timeout", None, b"", ms, f"Timed out after {timeout_s}s"
    except urllib.error.URLError as exc:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        reason = str(exc.reason)
        tag = "timeout" if "timed out" in reason.lower() else "network_error"
        return tag, None, b"", ms, reason
    except Exception as exc:  # pragma: no cover - defensive fallback
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return "error", None, b"", ms, f"{type(exc).__name__}: {exc}"


def _parse_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _sum_semicolon_ints(val: Any) -> int | None:
    if not val:
        return None
    parts = [p.strip() for p in str(val).split(";") if p.strip()]
    nums = [_parse_int(p) for p in parts]
    nums = [n for n in nums if n is not None]
    return sum(nums) if nums else None


def _query_sra_run(acc: str, timeout_s: float) -> dict[str, Any]:
    url = (
        "https://www.ebi.ac.uk/ena/portal/api/filereport?"
        + urllib.parse.urlencode({"accession": acc, "result": "read_run", "fields": ENA_RUN_FIELDS, "format": "json"})
    )
    portal_url = f"https://www.ebi.ac.uk/ena/browser/view/{acc}"
    status, http_code, body, ms, err = _http_get(url, timeout_s)
    rec: dict[str, Any] = {
        "source_url": url,
        "portal_url": portal_url,
        "provider": "ENA Portal API",
        "fetch_status": status,
        "http_status": http_code,
        "latency_ms": ms,
        "error": err,
        "byte_size": None,
        "contig_or_read_count": None,
        "base_count": None,
        "metadata": {},
    }
    if status == "ok":
        try:
            rows = json.loads(body.decode("utf-8", errors="replace")) if body.strip() else []
        except json.JSONDecodeError:
            rows = []
        if rows:
            row = rows[0]
            fq_bytes = _sum_semicolon_ints(row.get("fastq_bytes"))
            sub_bytes = _sum_semicolon_ints(row.get("submitted_bytes"))
            rec["byte_size"] = fq_bytes if fq_bytes is not None else sub_bytes
            rec["contig_or_read_count"] = _parse_int(row.get("read_count"))
            rec["base_count"] = _parse_int(row.get("base_count"))
            rec["metadata"] = {
                "study_accession": row.get("study_accession") or None,
                "sample_accession": row.get("sample_accession") or None,
                "instrument_platform": row.get("instrument_platform") or None,
                "instrument_model": row.get("instrument_model") or None,
                "library_strategy": row.get("library_strategy") or None,
                "library_layout": row.get("library_layout") or None,
                "scientific_name": row.get("scientific_name") or None,
                "first_public": row.get("first_public") or None,
                "study_title": row.get("study_title") or None,
            }
            return rec
        # Empty response from ENA -> try NCBI E-utilities esearch as fallback
        ncbi_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            + urllib.parse.urlencode({"db": "sra", "term": f"{acc}[Accession]", "retmode": "json"})
        )
        n_status, n_code, n_body, n_ms, n_err = _http_get(ncbi_url, timeout_s)
        rec["latency_ms"] = round(ms + n_ms, 1)
        rec["source_url"] = ncbi_url
        rec["portal_url"] = f"https://www.ncbi.nlm.nih.gov/sra/?term={acc}"
        rec["provider"] = "NCBI E-utilities (fallback)"
        rec["http_status"] = n_code
        rec["error"] = n_err
        if n_status == "ok":
            try:
                es = json.loads(n_body.decode("utf-8", errors="replace"))
                idlist = es.get("esearchresult", {}).get("idlist", [])
            except json.JSONDecodeError:
                idlist = []
            if idlist:
                rec["fetch_status"] = "ok"
                rec["metadata"] = {"ncbi_sra_uid": idlist[0]}
            else:
                rec["fetch_status"] = "not_found"
                rec["error"] = "No public record in ENA or NCBI SRA (possibly private/embargoed or unreleased)"
        else:
            rec["fetch_status"] = n_status
    return rec


def _query_bioproject(acc: str, timeout_s: float) -> dict[str, Any]:
    is_ncbi = acc.startswith("PRJNA")
    url = (
        "https://www.ebi.ac.uk/ena/portal/api/filereport?"
        + urllib.parse.urlencode({"accession": acc, "result": "study", "fields": ENA_STUDY_FIELDS, "format": "json"})
    )
    portal_url = (
        f"https://www.ncbi.nlm.nih.gov/bioproject/{acc}"
        if is_ncbi
        else f"https://www.ebi.ac.uk/ena/browser/view/{acc}"
    )
    status, http_code, body, ms, err = _http_get(url, timeout_s)
    rec: dict[str, Any] = {
        "source_url": url,
        "portal_url": portal_url,
        "provider": "ENA Portal API",
        "fetch_status": status,
        "http_status": http_code,
        "latency_ms": ms,
        "error": err,
        "byte_size": None,
        "contig_or_read_count": None,
        "base_count": None,
        "metadata": {},
    }
    if status == "ok":
        try:
            rows = json.loads(body.decode("utf-8", errors="replace")) if body.strip() else []
        except json.JSONDecodeError:
            rows = []
        if rows:
            row = rows[0]
            rec["metadata"] = {
                "study_accession": row.get("study_accession") or acc,
                "secondary_study_accession": row.get("secondary_study_accession") or None,
                "study_title": row.get("study_title") or None,
                "center_name": row.get("center_name") or None,
                "first_public": row.get("first_public") or None,
            }
            # Also probe ENA analysis/assembly or read_run counts for this study (bounded 1 call, 8s)
            run_url = (
                "https://www.ebi.ac.uk/ena/portal/api/filereport?"
                + urllib.parse.urlencode(
                    {
                        "accession": acc,
                        "result": "analysis",
                        "fields": "analysis_accession,analysis_type,submitted_bytes",
                        "limit": "500",
                        "format": "json",
                    }
                )
            )
            a_st, _, a_body, a_ms, _ = _http_get(run_url, timeout_s)
            rec["latency_ms"] = round(ms + a_ms, 1)
            if a_st == "ok" and a_body.strip():
                try:
                    arows = json.loads(a_body.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    arows = []
                if arows:
                    rec["contig_or_read_count"] = len(arows)
                    rec["metadata"]["count_unit"] = "ena_analyses_sampled_max500"
                    tot_b = sum(_sum_semicolon_ints(r.get("submitted_bytes")) or 0 for r in arows)
                    if tot_b > 0:
                        rec["byte_size"] = tot_b
            return rec

        # Fallback: NCBI BioProject esearch
        ncbi_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
            + urllib.parse.urlencode({"db": "bioproject", "term": f"{acc}[Project Accession]", "retmode": "json"})
        )
        n_status, n_code, n_body, n_ms, n_err = _http_get(ncbi_url, timeout_s)
        rec["latency_ms"] = round(ms + n_ms, 1)
        rec["source_url"] = ncbi_url
        rec["provider"] = "NCBI E-utilities (fallback)"
        rec["http_status"] = n_code
        rec["error"] = n_err
        if n_status == "ok":
            try:
                es = json.loads(n_body.decode("utf-8", errors="replace"))
                idlist = es.get("esearchresult", {}).get("idlist", [])
            except json.JSONDecodeError:
                idlist = []
            if idlist:
                rec["fetch_status"] = "ok"
                rec["metadata"] = {"ncbi_bioproject_uid": idlist[0]}
            else:
                rec["fetch_status"] = "not_found"
                rec["error"] = "No public record in ENA or NCBI BioProject (possibly unreleased/embargoed)"
        else:
            rec["fetch_status"] = n_status
    return rec


def _query_uvig(acc: str, timeout_s: float) -> dict[str, Any]:
    # Extract JGI IMG taxon_oid from IMGVR_UViG_<taxon_oid>_<index>
    parts = acc.split("_")
    taxon_oid = parts[2] if len(parts) >= 4 else None
    portal_url = f"https://img.jgi.doe.gov/cgi-bin/vr/main.cgi?section=ViralDetail&page=uvigDetail&uvig_id={acc}"
    # JGI Gold/IMG public landing endpoint probe (respects hard timeout, no auth bypass)
    probe_url = "https://genome.jgi.doe.gov/portal/IMG_VR/IMG_VR.home.html"
    status, http_code, body, ms, err = _http_get(probe_url, timeout_s)
    # IMG/VR v4 bulk metadata requires JGI portal login/bulk TSV; record reachability honestly
    fetch_status = "portal_reachable_bulk_required" if status == "ok" else status
    return {
        "source_url": probe_url,
        "portal_url": portal_url,
        "provider": "JGI IMG/VR v4",
        "fetch_status": fetch_status,
        "http_status": http_code,
        "latency_ms": ms,
        "error": err,
        "byte_size": None,
        "contig_or_read_count": None,
        "base_count": None,
        "metadata": {
            "uvig_id": acc,
            "img_taxon_oid": taxon_oid,
            "portal_html_bytes": len(body) if status == "ok" and body else None,
            "note": "IMG/VR v4 UViG sequence/metadata distributed via JGI Genome Portal bulk download; drop local FASTA in data/phage_raw/ for full sequence metrics.",
        },
    }


def _open_maybe_gz(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _iter_sequences(path: Path) -> tuple[str, list[str]]:
    """Read sequences from a FASTA or FASTQ file (plain or .gz)."""
    name = path.name.lower()
    is_fastq = any(name.endswith(ext) for ext in (".fq", ".fastq", ".fq.gz", ".fastq.gz"))
    seqs: list[str] = []
    with _open_maybe_gz(path) as fh:
        if is_fastq:
            while True:
                h = fh.readline()
                if not h:
                    break
                s = fh.readline().strip()
                fh.readline()
                fh.readline()
                if s:
                    seqs.append(s.upper())
            return "fastq", seqs
        cur: list[str] = []
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur).upper())
                    cur = []
            else:
                cur.append(line)
        if cur:
            seqs.append("".join(cur).upper())
        return "fasta", seqs


def _compute_n50(lengths: list[int]) -> int:
    if not lengths:
        return 0
    s = sorted(lengths, reverse=True)
    half = sum(s) / 2.0
    acc = 0
    for n in s:
        acc += n
        if acc >= half:
            return n
    return s[-1]


def _kmer_and_repeat_metrics(seqs: list[str], k: int = 6) -> dict[str, Any]:
    """Compute canonical k-mer entropy, repeated k-mer fraction, and 12/22 bp repeat-motif density."""
    kmer_counts: collections.Counter[str] = collections.Counter()
    total_kmers = 0
    total_bases = 0
    direct_repeats_12 = 0
    direct_repeats_22 = 0

    for seq in seqs:
        n = len(seq)
        total_bases += n
        if n >= k:
            for i in range(n - k + 1):
                sub = seq[i : i + k]
                if set(sub) <= {"A", "C", "G", "T"}:
                    kmer_counts[sub] += 1
                    total_kmers += 1
        # Exact non-overlapping motif/tandem repeat probe at 12 bp and 22 bp windows
        for period, key in ((12, "r12"), (22, "r22")):
            if n >= 2 * period:
                seen: set[str] = set()
                hits = 0
                for i in range(0, n - period + 1, period):
                    w = seq[i : i + period]
                    if set(w) <= {"A", "C", "G", "T"}:
                        if w in seen:
                            hits += 1
                        else:
                            seen.add(w)
                if key == "r12":
                    direct_repeats_12 += hits
                else:
                    direct_repeats_22 += hits

    entropy = 0.0
    repeated_kmers = 0
    if total_kmers > 0:
        for cnt in kmer_counts.values():
            p = cnt / total_kmers
            entropy -= p * math.log2(p)
            if cnt > 1:
                repeated_kmers += cnt

    kb = max(total_bases / 1000.0, 1e-9)
    return {
        "k": k,
        "total_valid_kmers": total_kmers,
        "distinct_kmers": len(kmer_counts),
        "shannon_entropy_bits": round(entropy, 4),
        "repeated_kmer_fraction": round(repeated_kmers / total_kmers, 4) if total_kmers else 0.0,
        "top_5_kmers": [{"kmer": km, "count": c} for km, c in kmer_counts.most_common(5)],
        "repeat_motif_12bp_per_kb": round(direct_repeats_12 / kb, 4),
        "repeat_motif_22bp_per_kb": round(direct_repeats_22 / kb, 4),
    }


def analyze_local_file(path: Path) -> dict[str, Any]:
    """Compute real GC%, length distribution, and k-mer/repeat-motif density for a local file."""
    size = path.stat().st_size
    lower = path.name.lower()
    if lower.endswith(".json"):
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return {
            "file": path.name,
            "format": "json",
            "byte_size": size,
            "record_count": len(data) if isinstance(data, (list, dict)) else 1,
            "top_keys": list(data.keys())[:12] if isinstance(data, dict) else None,
        }
    fmt, seqs = _iter_sequences(path)
    lengths = [len(s) for s in seqs]
    gc = sum(s.count("G") + s.count("C") for s in seqs)
    acgt = sum(s.count("A") + s.count("C") + s.count("G") + s.count("T") for s in seqs)
    return {
        "file": path.name,
        "format": fmt,
        "byte_size": size,
        "record_count": len(seqs),
        "total_bases": sum(lengths),
        "gc_percent": round(100.0 * gc / acgt, 3) if acgt else None,
        "length_distribution": {
            "min": min(lengths) if lengths else 0,
            "median": round(statistics.median(lengths), 1) if lengths else 0,
            "mean": round(statistics.mean(lengths), 1) if lengths else 0,
            "n50": _compute_n50(lengths),
            "max": max(lengths) if lengths else 0,
        },
        "kmer_repeat_density": _kmer_and_repeat_metrics(seqs),
    }


def scan_local_raw_dir(raw_dir: Path) -> list[dict[str, Any]]:
    if not raw_dir.exists():
        return []
    exts = (".fa", ".fna", ".fasta", ".fa.gz", ".fna.gz", ".fasta.gz", ".fq", ".fastq", ".fq.gz", ".fastq.gz", ".json")
    out: list[dict[str, Any]] = []
    for p in sorted(raw_dir.iterdir()):
        if p.is_file() and any(p.name.lower().endswith(e) for e in exts):
            out.append(analyze_local_file(p))
    return out


def build_manifest(raw_dir: Path, timeout_s: float, offline: bool) -> dict[str, Any]:
    local_files = scan_local_raw_dir(raw_dir)
    records: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for cohort in COHORTS:
        for item in cohort["accessions"]:
            acc = item["accession"]
            kind = item["kind"]
            matched_local = [f for f in local_files if acc.lower() in f["file"].lower()]

            if offline:
                portal_url = (
                    f"https://img.jgi.doe.gov/cgi-bin/vr/main.cgi?section=ViralDetail&page=uvigDetail&uvig_id={acc}"
                    if kind == "uvig"
                    else (
                        f"https://www.ncbi.nlm.nih.gov/bioproject/{acc}"
                        if acc.startswith("PRJNA")
                        else f"https://www.ebi.ac.uk/ena/browser/view/{acc}"
                    )
                )
                entry: dict[str, Any] = {
                    "source_url": portal_url,
                    "portal_url": portal_url,
                    "provider": "offline_fallback",
                    "fetch_status": "offline_fallback",
                    "http_status": None,
                    "latency_ms": 0.0,
                    "error": None,
                    "byte_size": None,
                    "contig_or_read_count": None,
                    "base_count": None,
                    "metadata": {},
                }
            elif kind == "sra_run":
                entry = _query_sra_run(acc, timeout_s)
            elif kind == "bioproject":
                entry = _query_bioproject(acc, timeout_s)
            else:
                entry = _query_uvig(acc, timeout_s)

            if matched_local:
                lf = matched_local[0]
                entry["local_analysis"] = lf
                if entry["byte_size"] is None:
                    entry["byte_size"] = lf.get("byte_size")
                if entry["contig_or_read_count"] is None:
                    entry["contig_or_read_count"] = lf.get("record_count")
                if entry["base_count"] is None and "total_bases" in lf:
                    entry["base_count"] = lf["total_bases"]
            else:
                entry["local_analysis"] = None

            records.append(
                {
                    "cohort_id": cohort["id"],
                    "cohort_label": cohort["label"],
                    "modality": cohort["modality"],
                    "accession": acc,
                    "accession_type": kind,
                    **entry,
                }
            )

    total_wall_s = round(time.perf_counter() - t_start, 2)

    cohort_summaries: list[dict[str, Any]] = []
    for cohort in COHORTS:
        cid = cohort["id"]
        crecs = [r for r in records if r["cohort_id"] == cid]
        status_counts = dict(collections.Counter(r["fetch_status"] for r in crecs))
        total_bytes = sum(r["byte_size"] for r in crecs if r["byte_size"] is not None)
        total_reads = sum(r["contig_or_read_count"] for r in crecs if r["contig_or_read_count"] is not None)
        total_bases = sum(r["base_count"] for r in crecs if r["base_count"] is not None)
        cohort_summaries.append(
            {
                "cohort_id": cid,
                "cohort_label": cohort["label"],
                "modality": cohort["modality"],
                "accession_count": len(crecs),
                "status_counts": status_counts,
                "metadata_resolved": sum(1 for r in crecs if r["fetch_status"] == "ok"),
                "portal_reachable": sum(
                    1 for r in crecs if r["fetch_status"] in ("ok", "portal_reachable_bulk_required")
                ),
                "byte_size_resolved": sum(1 for r in crecs if r["byte_size"] is not None),
                "count_resolved": sum(1 for r in crecs if r["contig_or_read_count"] is not None),
                "local_analyzed": sum(1 for r in crecs if r["local_analysis"] is not None),
                "total_bytes_measured": total_bytes if total_bytes > 0 else None,
                "total_reads_or_analyses_measured": total_reads if total_reads > 0 else None,
                "total_bases_measured": total_bases if total_bases > 0 else None,
            }
        )

    return {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timeout_s": timeout_s,
        "offline_mode": offline,
        "total_wall_s": total_wall_s,
        "raw_dir": raw_dir.relative_to(ROOT).as_posix() if raw_dir.is_relative_to(ROOT) else str(raw_dir),
        "acknowledgment_jgi": JGI_ACKNOWLEDGMENT,
        "totals": {
            "cohorts": len(COHORTS),
            "accessions": len(records),
            "status_counts": dict(collections.Counter(r["fetch_status"] for r in records)),
            "local_files_analyzed": len(local_files),
        },
        "cohort_summaries": cohort_summaries,
        "records": records,
        "local_files": local_files,
    }


def render_landscape_figure(manifest: dict[str, Any], out_path: Path) -> None:
    """Render clean dark-mode 3-panel audit chart from manifest JSON."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#e6edf3",
            "text.color": "#e6edf3",
            "xtick.color": "#9da7b3",
            "ytick.color": "#c9d1d9",
            "grid.color": "#262c36",
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
        }
    )

    summaries = manifest["cohort_summaries"]
    records = manifest["records"]
    labels = [s["cohort_label"] for s in summaries]
    n_cohorts = len(summaries)

    fig = plt.figure(figsize=(15.5, 6.2), dpi=220)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.05, 1.15], wspace=0.34, left=0.13, right=0.97, top=0.82, bottom=0.17)

    # --- Panel A: Source Coverage Matrix ---
    ax_a = fig.add_subplot(gs[0, 0])
    cols = ["URL\nLogged", "Portal\nReach.", "Meta\nOK", "Count\nMeas.", "Bytes\nMeas.", "Local\nRaw"]
    mat = np.zeros((n_cohorts, len(cols)), dtype=float)
    ann: list[list[str]] = []
    for i, s in enumerate(summaries):
        n = max(s["accession_count"], 1)
        vals = [
            s["accession_count"],
            s["portal_reachable"],
            s["metadata_resolved"],
            s["count_resolved"],
            s["byte_size_resolved"],
            s["local_analyzed"],
        ]
        mat[i, :] = [v / n for v in vals]
        ann.append([f"{v}/{s['accession_count']}" for v in vals])

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "dark_teal", ["#1c2128", "#1f4e5f", "#2ea043", "#58d68d"]
    )
    ax_a.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    ax_a.set_xticks(range(len(cols)))
    ax_a.set_xticklabels(cols, fontsize=8.5)
    ax_a.set_yticks(range(n_cohorts))
    ax_a.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
    ax_a.set_title("A. Source Coverage Matrix", fontsize=11, fontweight="bold", pad=10, color="#f0f6fc")
    for i in range(n_cohorts):
        for j in range(len(cols)):
            frac = mat[i, j]
            txt_col = "#0d1117" if frac >= 0.72 else "#e6edf3"
            ax_a.text(j, i, ann[i][j], ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)
    for x in np.arange(-0.5, len(cols), 1):
        ax_a.axvline(x, color="#0d1117", lw=1.4)
    for y in np.arange(-0.5, n_cohorts, 1):
        ax_a.axhline(y, color="#0d1117", lw=1.4)
    ax_a.tick_params(length=0)

    # --- Panel B: Accession Counts & Fetch Status by Cohort ---
    ax_b = fig.add_subplot(gs[0, 1])
    status_palette = [
        ("ok", "Metadata OK", "#3fb950"),
        ("portal_reachable_bulk_required", "Portal OK (Bulk)", "#58a6ff"),
        ("not_found", "Not Public / 404", "#d29922"),
        ("timeout", "Timeout (>8s)", "#f85149"),
        ("network_error", "Network Error", "#ff7b72"),
        ("offline_fallback", "Offline Fallback", "#8b949e"),
    ]
    y_pos = np.arange(n_cohorts)
    left = np.zeros(n_cohorts, dtype=float)
    used_statuses = set()
    for st_key, st_label, color in status_palette:
        counts = np.array([s["status_counts"].get(st_key, 0) for s in summaries], dtype=float)
        if counts.sum() > 0:
            used_statuses.add(st_key)
            ax_b.barh(y_pos, counts, left=left, color=color, height=0.58, edgecolor="#0d1117", linewidth=1.0, label=st_label)
            left += counts

    # Catch any unexpected HTTP status keys
    known = {k for k, _, _ in status_palette}
    other = np.array(
        [sum(v for k, v in s["status_counts"].items() if k not in known) for s in summaries], dtype=float
    )
    if other.sum() > 0:
        ax_b.barh(y_pos, other, left=left, color="#bc8cff", height=0.58, edgecolor="#0d1117", linewidth=1.0, label="Other HTTP")
        left += other

    max_cnt = max(int(left.max()), 1)
    for i, s in enumerate(summaries):
        gb_note = ""
        if s["total_bytes_measured"]:
            gb = s["total_bytes_measured"] / (1024**3)
            gb_note = f"  ({gb:.1f} GB)" if gb >= 0.1 else f"  ({s['total_bytes_measured'] / (1024**2):.1f} MB)"
        elif s["portal_reachable"] > 0 and s["metadata_resolved"] == 0:
            gb_note = "  (bulk portal)"
        ax_b.text(left[i] + 0.18, i, f"n={s['accession_count']}{gb_note}", va="center", ha="left", fontsize=8.5, color="#e6edf3")

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([""] * n_cohorts)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, max_cnt + 4.4)
    ax_b.set_xlabel("Accessions audited", fontsize=9)
    ax_b.set_title("B. Cohort Size & Fetch Audit", fontsize=11, fontweight="bold", pad=10, color="#f0f6fc")
    ax_b.grid(axis="x", linestyle="--", alpha=0.5)
    ax_b.set_axisbelow(True)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.0)

    # --- Panel C: Per-Accession Query Latency & Timeout Audit ---
    ax_c = fig.add_subplot(gs[0, 2])
    color_map = {k: c for k, _, c in status_palette}
    cohort_idx = {s["cohort_id"]: idx for idx, s in enumerate(summaries)}
    per_cohort_seen: dict[str, int] = collections.Counter()

    max_lat = 100.0
    for r in records:
        cid = r["cohort_id"]
        idx = cohort_idx[cid]
        k = per_cohort_seen[cid]
        per_cohort_seen[cid] += 1
        n_c = summaries[idx]["accession_count"]
        jitter = (k - (n_c - 1) / 2.0) * (0.42 / max(n_c, 1))
        lat = float(r.get("latency_ms") or 0.0)
        max_lat = max(max_lat, lat)
        c = color_map.get(r["fetch_status"], "#bc8cff")
        ax_c.scatter(lat, idx + jitter, color=c, s=52, edgecolors="#0d1117", linewidths=0.7, zorder=3)

    timeout_ms = float(manifest["timeout_s"]) * 1000.0
    ax_c.axvline(timeout_ms, color="#f85149", linestyle="--", linewidth=1.3, alpha=0.85, label=f"Hard timeout ({int(manifest['timeout_s'])}s)")
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([""] * n_cohorts)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-max_lat * 0.06, max(timeout_ms * 1.08, max_lat * 1.15))
    ax_c.set_xlabel("Query latency (ms)", fontsize=9)
    ax_c.set_title("C. Runtime & Timeout Audit", fontsize=11, fontweight="bold", pad=10, color="#f0f6fc")
    ax_c.grid(axis="x", linestyle="--", alpha=0.5)
    ax_c.set_axisbelow(True)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="lower right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.0)

    # Global title & footer
    tot = manifest["totals"]
    ok_cnt = tot["status_counts"].get("ok", 0)
    portal_cnt = ok_cnt + tot["status_counts"].get("portal_reachable_bulk_required", 0)
    fig.suptitle(
        "Phage & Metagenome Reference Cohorts — Dataset Provenance & Ingestion Audit",
        fontsize=13.5,
        fontweight="bold",
        color="#f0f6fc",
        y=0.95,
    )
    fig.text(
        0.5,
        0.895,
        (
            f"5 cohorts · {tot['accessions']} accessions · {ok_cnt} metadata OK · {portal_cnt} portal-reachable · "
            f"wall time {manifest['total_wall_s']}s (hard timeout {manifest['timeout_s']}s/req) · "
            f"UTC {manifest['generated_utc']}"
        ),
        ha="center",
        fontsize=9.2,
        color="#8b949e",
    )
    fig.text(
        0.5,
        0.03,
        "Source: results/phage_datasets_manifest.json (isolated sidecar; raw reads git-ignored under data/phage_raw/) · "
        "IMG/VR v4 acknowledgment: US DOE Joint Genome Institute (http://www.jgi.doe.gov/).",
        ha="center",
        fontsize=7.8,
        color="#7d8590",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Optional local FASTA/FASTQ/JSON directory")
    ap.add_argument("--out", type=Path, default=DEFAULT_MANIFEST, help="Output manifest JSON path")
    ap.add_argument("--figure", type=Path, default=DEFAULT_FIGURE, help="Output PNG chart path")
    ap.add_argument("--timeout", type=float, default=8.0, help="Hard per-request HTTP timeout in seconds")
    ap.add_argument("--offline", action="store_true", help="Skip live HTTP queries and emit offline fallback manifest")
    ap.add_argument("--no-plot", action="store_true", help="Skip rendering the PNG figure")
    args = ap.parse_args(argv)

    manifest = build_manifest(raw_dir=args.raw_dir, timeout_s=args.timeout, offline=args.offline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.out} | cohorts={manifest['totals']['cohorts']} "
        f"accessions={manifest['totals']['accessions']} "
        f"statuses={manifest['totals']['status_counts']} "
        f"wall={manifest['total_wall_s']}s"
    )
    if not args.no_plot:
        render_landscape_figure(manifest, args.figure)
        print(f"Wrote {args.figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
