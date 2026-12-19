"""Offline reproducible replay for MIC3 Task 1.13 (Segment force spectroscopy maps).

Python 3.10+ standard library only. No arguments required. CWD-independent.
Verifies SHA-256 digests of the compact evidence tables and packaged standalone
solver files, recomputes all headline, baseline, crop, and simulation counts
directly from the saved rows, and rejects tampering even under `python3 -O`.
"""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent

EXPECTED_SHA256 = {
    "evidence_scans.csv": "7ae14e782194cf793faa5982d40e9a24622b7d0b2b17992c993267427a101dfb",
    "evidence_simulation.csv": "3b811dc8b4bf966d5f716b28f9d620b576b3233be14f4df99238a400fd2581f7",
    "solver/nsio.py": "3aaa82db0ecfdc12447c9de287912a139a594dacbba58aaaae472dd34a8936eb",
    "solver/crops.py": "ac8cbbcf5020b1da7a89fc932411b7902e5be70cd39595be541a687146034c8d",
    "solver/ref.py": "a6e2eddb3254a7e33f504e018538da3fa84da22fe07e8657e63a9b9ba484ccf7",
    "solver/c113.py": "a13cc1f9a7af11de9e0ed6c8a593596132d90f29f6d156751da27f9f298cbbda",
    "solver/v3.py": "3fc90420dade02371c1b7a79ad3fa81e22170217a1625daa9bb525686b2ec678",
    "solver/v4.py": "b876528603ce41916041e72416323e1fdca94db4d1c2259a0f80dba494f3d4b0",
    "solver/v5.py": "6cfe428acad2f11f3379a2fc9958fac7eccda1d5a11ec8c4b2bb373c2dfee99a",
    "solver/feat_dev.py": "3e30390d06e753417a24dc6ac2003b25d0f22c9ca07318851057c720914521f5",
    "solver/requirements.txt": "f97b5aaa61a11bc9c56b320d9f7b694735bd1755a4ce3842991d123e32bf97dc",
    "solver/frozen/features.py": "417ed69e8f78363faece0197e6ed43783e0df7b298df9671b56b87be7a67f109",
    "solver/frozen/methods.py": "ad40aa0eee10b5adf6acfa529a9b8f794343688d5f234913af62926a869efa90",
    "solver/frozen/frozen_hashes.txt": "09908a672afe4e26fc9fc80854a0b0c528736ef1549d63bce93c6a9a436e7fbc",
}

B6_MIN_BA = 0.850

EXPECTED_SUMMARY = {
    "closed_n": 6,
    "crop_n": 4,
    "dev_n": 1,
    "simulation_n": 144,
    "closed_b6_proxy": {
        "post_hoc_v5": 6,
        "adhesion_otsu": 4,
        "fixed_two_kmeans": 3,
        "silhouette_kmeans": 3,
        "frozen": 2,
    },
    "closed_b1_exact_count": {
        "post_hoc_v5": 6,
        "always_two": 6,
        "frozen": 2,
    },
    "crops_exact_count": {
        "post_hoc_v5": 4,
        "frozen": 3,
        "always_two": 0,
    },
    "simulation_exact": {
        "frozen": 97,
        "post_hoc_v5": 65,
        "net_delta": -32,
    },
    "simulation_accounting": {
        "frozen": {
            "exact_outside_not_sure": 80,
            "errors_outside_not_sure": 25,
            "not_sure": 39,
            "exact_within_not_sure": 17,
        },
        "post_hoc_v5": {
            "exact_outside_not_sure": 60,
            "errors_outside_not_sure": 75,
            "not_sure": 9,
            "exact_within_not_sure": 5,
        },
    },
}

LIMITATIONS = [
    "Height-mask B6 is a morphology proxy without chemical ground-truth labels.",
    "Post hoc v5 trades simulation accuracy (65/144 vs frozen 97/144, -32 exact / -22.22 pp) and increases errors outside not_sure (75 vs 25).",
    "Seven PS-LDPE scans share one area and probe; P23a/b/c repeat droplets from dev scan P22d; S13 is the only closed scan of a new area.",
    "Four presumed one-phase crops from P22b/c repeat two lobes; agreement across settings is uncalibrated.",
    "Earlier ten-map external check (frozen 7/10 vs always two 9/10, three block copolymer misses) was not evaluated with v5.",
]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_verified_bytes(rel: str, normalize_lf: bool = False) -> bytes:
    path = HERE / rel
    require(path.is_file(), f"missing required file: {rel}")
    data = path.read_bytes()
    if normalize_lf:
        data = data.replace(b"\r\n", b"\n")
    digest = hashlib.sha256(data).hexdigest()
    require(digest == EXPECTED_SHA256[rel], f"sha256 mismatch for {rel}: got {digest}")
    return data


def load_csv(rel: str) -> list[dict[str, str]]:
    raw = read_verified_bytes(rel, normalize_lf=True)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def sim_accounting(rows: list[dict[str, str]], k_col: str, status_col: str) -> dict[str, int]:
    exact = 0
    exact_out = 0
    err_out = 0
    ns_total = 0
    exact_in_ns = 0
    for row in rows:
        truth = int(row["expected_k"])
        pred = int(row[k_col])
        is_exact = pred == truth
        if is_exact:
            exact += 1
        if row[status_col] == "not_sure":
            ns_total += 1
            if is_exact:
                exact_in_ns += 1
        else:
            if is_exact:
                exact_out += 1
            else:
                err_out += 1
    require(exact == exact_out + exact_in_ns, f"accounting invariant failed for {k_col}")
    require(len(rows) == exact_out + err_out + ns_total, f"row count invariant failed for {k_col}")
    return {
        "exact": exact,
        "exact_outside_not_sure": exact_out,
        "errors_outside_not_sure": err_out,
        "not_sure": ns_total,
        "exact_within_not_sure": exact_in_ns,
    }


def main() -> int:
    # Verify all packaged solver source files (reject tampering even under python -O)
    for rel in EXPECTED_SHA256:
        if rel.startswith("solver/"):
            read_verified_bytes(rel, normalize_lf=False)

    # Verify frozen_hashes.txt internally matches packaged frozen modules
    frozen_txt = (HERE / "solver/frozen/frozen_hashes.txt").read_text(encoding="utf-8")
    for mod in ("features.py", "methods.py"):
        mod_sha = EXPECTED_SHA256[f"solver/frozen/{mod}"]
        require(mod_sha in frozen_txt, f"frozen_hashes.txt missing digest for {mod}")

    scan_rows = load_csv("evidence_scans.csv")
    sim_rows = load_csv("evidence_simulation.csv")

    closed = [r for r in scan_rows if r["panel"] == "closed"]
    crops = [r for r in scan_rows if r["panel"] == "crop"]
    dev = [r for r in scan_rows if r["panel"] == "dev"]

    require(len(scan_rows) == 11, f"expected 11 scan rows, got {len(scan_rows)}")
    require(len(closed) == 6, f"expected 6 closed scans, got {len(closed)}")
    require(len(crops) == 4, f"expected 4 crop rows, got {len(crops)}")
    require(len(dev) == 1, f"expected 1 dev row, got {len(dev)}")
    require(
        [r["scan"] for r in closed] == ["S13", "P22b", "P22c", "P23a", "P23b", "P23c"],
        "unexpected closed scan keys",
    )
    require(all(int(r["expected_k"]) == 2 for r in closed), "closed scans must have recipe count 2")
    require(all(int(r["expected_k"]) == 1 for r in crops), "crop scans must have expected count 1")

    closed_b6 = {
        "post_hoc_v5": sum(int(r["v5_k"]) == 2 and float(r["v5_ba"]) >= B6_MIN_BA for r in closed),
        "adhesion_otsu": sum(float(r["otsu_adh_ba"]) >= B6_MIN_BA for r in closed),
        "fixed_two_kmeans": sum(float(r["kmeans2_ba"]) >= B6_MIN_BA for r in closed),
        "silhouette_kmeans": sum(
            int(r["kmeans_sil_k"]) == 2 and float(r["kmeans_sil_ba"]) >= B6_MIN_BA for r in closed
        ),
        "frozen": sum(int(r["frozen_k"]) == 2 and float(r["frozen_ba"]) >= B6_MIN_BA for r in closed),
    }

    # Explicit boundary checks cited in the task report
    by_scan = {r["scan"]: r for r in scan_rows}
    require(float(by_scan["P23a"]["kmeans2_ba"]) == 0.848, "P23a fixed-two k-means BA mismatch")
    require(
        int(by_scan["P22c"]["frozen_k"]) == 3 and float(by_scan["P22c"]["frozen_ba"]) == 0.929,
        "P22c frozen boundary check mismatch",
    )

    closed_b1 = {
        "post_hoc_v5": sum(int(r["v5_k"]) == int(r["expected_k"]) for r in closed),
        "always_two": sum(2 == int(r["expected_k"]) for r in closed),
        "frozen": sum(int(r["frozen_k"]) == int(r["expected_k"]) for r in closed),
    }
    crops_exact = {
        "post_hoc_v5": sum(int(r["v5_k"]) == int(r["expected_k"]) for r in crops),
        "frozen": sum(int(r["frozen_k"]) == int(r["expected_k"]) for r in crops),
        "always_two": sum(2 == int(r["expected_k"]) for r in crops),
    }

    require(len(sim_rows) == 144, f"expected 144 simulation rows, got {len(sim_rows)}")
    suite_counts = dict(sorted(Counter(r["suite"] for r in sim_rows).items()))
    require(
        suite_counts == {
            "similar12": 20,
            "similar30": 20,
            "soft": 20,
            "standard": 24,
            "thick_multi": 20,
            "thick_null": 20,
            "wear": 20,
        },
        f"unexpected simulation suite counts: {suite_counts}",
    )

    sim_frozen = sim_accounting(sim_rows, "frozen_k", "frozen_status")
    sim_v5 = sim_accounting(sim_rows, "v5_k", "v5_status")
    net_delta = sim_v5["exact"] - sim_frozen["exact"]

    computed = {
        "closed_n": len(closed),
        "crop_n": len(crops),
        "dev_n": len(dev),
        "simulation_n": len(sim_rows),
        "closed_b6_proxy": closed_b6,
        "closed_b1_exact_count": closed_b1,
        "crops_exact_count": crops_exact,
        "simulation_exact": {
            "frozen": sim_frozen["exact"],
            "post_hoc_v5": sim_v5["exact"],
            "net_delta": net_delta,
        },
        "simulation_accounting": {
            "frozen": {k: v for k, v in sim_frozen.items() if k != "exact"},
            "post_hoc_v5": {k: v for k, v in sim_v5.items() if k != "exact"},
        },
    }
    require(computed == EXPECTED_SUMMARY, f"recomputed summary mismatch: {computed}")

    report = {
        "task": "1.13",
        "scope": "offline replay of saved scan (6 closed, 4 crops, 1 dev) and simulation (144 paired maps) rows plus standalone solver digest check",
        "verified_files": len(EXPECTED_SHA256),
        "computed": computed,
        "simulation_exact_pct": {
            "frozen": round(100.0 * sim_frozen["exact"] / len(sim_rows), 2),
            "post_hoc_v5": round(100.0 * sim_v5["exact"] / len(sim_rows), 2),
            "delta_pp": round(100.0 * net_delta / len(sim_rows), 2),
        },
        "dev_reference_P22d": {
            "frozen_k": int(by_scan["P22d"]["frozen_k"]),
            "frozen_ba": float(by_scan["P22d"]["frozen_ba"]),
            "v5_k": int(by_scan["P22d"]["v5_k"]),
            "v5_ba": float(by_scan["P22d"]["v5_ba"]),
        },
        "limitations": LIMITATIONS,
    }
    print(
        "PASS 1.13 | scope=offline_saved_rows+solver_digests "
        f"| files={len(EXPECTED_SHA256)} "
        f"| closed_B6_proxy v5={closed_b6['post_hoc_v5']}/6 otsu={closed_b6['adhesion_otsu']}/6 "
        f"kmeans2={closed_b6['fixed_two_kmeans']}/6 kmeans_sil={closed_b6['silhouette_kmeans']}/6 "
        f"frozen={closed_b6['frozen']}/6 "
        f"| crops v5={crops_exact['post_hoc_v5']}/4 frozen={crops_exact['frozen']}/4 always_two={crops_exact['always_two']}/4 "
        f"| sim_exact frozen={sim_frozen['exact']}/144 v5={sim_v5['exact']}/144 (delta={net_delta})"
    )
    print(json.dumps(report, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FAIL 1.13 {exc}", file=sys.stderr)
        sys.exit(1)
