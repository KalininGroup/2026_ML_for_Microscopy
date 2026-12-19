"""Where do model C's extra misses on track B's loop sit? Splits the stored scores by scan setting (exploratory).

    F:/Anaconda/envs/microhack/python.exe results/track_a/d6_loop_misses.py

Stored alarm at 0.886 against model C at 0.88835 on the `loop` scans of both fresh lists (mix_final, mix_final2);
scores nothing anew, writes d2/d6_loop_misses.md. Outcomes as track B and the organisers count them:
missed = no alarm at all, premature = first alarm before the onset line, in time = first alarm at or after it.
"""
import d5_adoption as d5
from d5_adoption import d2, np, sign_p
from copilot.official.sparse import SPARSE_KINDS
from copilot.sim.afm_sim import NoiseParams

TAUS = {"v1": d5.STORED_TAU, "C": 0.88835}
KINDS = {1: "blunting", 2: "fracture", 3: "double tip", 4: "debris"}


def rows() -> list[dict]:
    """One dict per loop scan: settings, outcome and first alarm line of both alarms."""
    out, base = [], NoiseParams()
    for k, (name, folder) in enumerate((("mix_final", d2.OUT), ("mix_final2", d2.OUT / "second"))):
        _, labels = d2.load_set(name)
        hits = {}
        for m, tau in TAUS.items():
            p = np.load(folder / f"scores_final_{m}.npz")[f"{name}_p"]
            hits[m] = np.where(p[:, -1] >= tau, np.argmax(p >= tau, axis=1), -1)
        for i, lab in enumerate(labels):
            if lab["recorder"] != "loop":
                continue
            n, t, c = lab["loop_noise"], lab["tip_params"], lab["degradation_class"]
            parts = [n["sensor_pm_rthz"] / base.sensor_pm_rthz, n["readout_nm"] / base.readout_nm,
                     n["vibration"][0][0] / base.vibration[0][0], n["flicker_nm"] / base.flicker_nm]
            size = {1: lambda: t["max_radius_nm"], 2: lambda: t["plateau_radius_nm"], 3: lambda: t["offset_nm"][2]}
            r = dict(list=k, cls=c, onset=lab["onset_line"], px=lab["pixel_size_nm"], rate=lab["line_rate_hz"],
                     noise=float(np.exp(np.mean(np.log(parts)))), sensor=parts[0], kind=lab["sample_category"],
                     sparse=lab["sample_category"] in SPARSE_KINDS, size=size[c]() if c in size else np.nan)
            for m in TAUS:
                h = int(hits[m][i])
                r[m] = "missed" if h < 0 else "premature" if h < r["onset"] else "in time"
                r[m + "_hit"] = h
            out.append(r)
    return out


def line(title: str, sel: list[dict], clean: list[dict]) -> str:
    """One table row: missed, premature and not-in-time counts, stored -> C, with sign tests."""
    if not sel:
        return f"| {title} | 0 | | | | | | |"
    n = lambda m, o: sum(r[m] == o for r in sel)
    more = sum(r["C"] == "missed" != r["v1"] for r in sel)
    less = sum(r["v1"] == "missed" != r["C"] for r in sel)
    bad = sum(r["C"] != "in time" and r["v1"] == "in time" for r in sel)
    good = sum(r["v1"] != "in time" and r["C"] == "in time" for r in sel)
    per = " / ".join(f"{sum(r['C'] == 'missed' for r in s) - sum(r['v1'] == 'missed' for r in s):+d}"
                     for s in ([r for r in sel if r["list"] == k] for k in (0, 1)))
    far = " -> ".join(f"{100 * np.mean([r[m + '_hit'] >= 0 for r in clean]):.0f}" for m in TAUS) if clean else "-"
    return (f"| {title} | {len(sel)} | {n('v1', 'missed')} -> {n('C', 'missed')} ({100 * (more - less) / len(sel):+.1f}) | "
            f"+{more} / -{less}, {sign_p(more, less):.3f} | {per} | {n('v1', 'premature')} -> {n('C', 'premature')} | "
            f"{len(sel) - n('v1', 'in time')} -> {len(sel) - n('C', 'in time')}, {sign_p(bad, good):.3f} | {far} |")


def main() -> None:
    data = rows()
    dam, cln = [r for r in data if r["cls"]], [r for r in data if not r["cls"]]
    assert [sum(r["v1"] == "missed" for r in dam if r["list"] == k) for k in (0, 1)] == [174, 119]
    out = ["# Where model C's extra misses on our loop sit", "",
           "Exploratory, existing scores only. Stored alarm 0.886 -> model C 0.88835, both fresh lists together. Many bins: "
           "single p values near 0.05 mean little.", ""]
    head = ["| Bin | damaged scans | missed (points) | only C misses / only stored misses, p | change list 1 / list 2 | "
            "premature | missed or premature, p | false alarms on clean scans % |", "|---|---|---|---|---|---|---|---|"]

    def table(title: str, bins: list[tuple]) -> None:
        out.extend(["", f"## {title}", "", *head])
        for name, f, *rest in bins:
            s, c = [r for r in dam if f(r)], [r for r in cln if f(r)]
            out.append(line(name, s, [] if rest else c))

    span = lambda key, lo, hi: lambda r: lo <= r[key] < hi
    table("All", [("all loop scans", lambda r: True)])
    table("Noise strength, times track B's standard (mean of the four parts)",
          [(f"{a} to {b}", span("noise", a, b)) for a, b in ((0, 0.5), (0.5, 1), (1, 2), (2, 99))])
    table("Line rate, Hz", [(f"{a} to {b}", span("rate", a, b)) for a, b in ((0.7, 1.5), (1.5, 2.5), (2.5, 4.5), (4.5, 8.1))])
    table("Pixel size", [(f"{p:.0f} nm/px", lambda r, p=p: r["px"] == p) for p in (1, 5)])
    table("Sample", [("dense (track B's kinds)", lambda r: not r["sparse"]), ("sparse (not in track B's run)", lambda r: r["sparse"])]
          + [(k, lambda r, k=k: r["kind"] == k) for k in sorted({r["kind"] for r in dam})])
    table("Damage", [(v, lambda r, c=c: r["cls"] == c, 1) for c, v in KINDS.items()])
    sizes = []
    for c, what in ((1, "blunting, final radius"), (2, "fracture, plateau radius"), (3, "double tip, height offset of second tip")):
        if c == 2:  # many fractures have no plateau at all
            sizes.append(("fracture, no plateau", lambda r: r["cls"] == 2 and r["size"] == 0, 1))
        q = np.quantile([r["size"] for r in dam if r["cls"] == c and r["size"] > 0], (0, 1 / 3, 2 / 3, 1))
        sizes += [(f"{what} {q[j]:.1f} to {q[j + 1]:.1f} nm", lambda r, c=c, lo=q[j], hi=q[j + 1] + (j == 2): r["cls"] == c and lo <= r["size"] < hi, 1)
                  for j in range(3)]
    table("Size of the tip change (thirds)", sizes)
    table("Onset line", [(f"{a} to {b}", span("onset", a, b), 1) for a, b in ((103, 376), (376, 649), (649, 922))])
    slow = lambda r: r["rate"] < 2.5
    mid = lambda r: 0.5 <= r["noise"] < 2
    dense = lambda r: not r["sparse"]
    table("Subset nearest to track B's standard settings (noise 0.5 to 2, line rate below 2.5 Hz, dense samples)",
          [("nearest", lambda r: slow(r) and mid(r) and dense(r)), ("all others", lambda r: not (slow(r) and mid(r) and dense(r)))])
    s = [r for r in dam if slow(r) and mid(r) and dense(r)]
    near = lambda r: slow(r) and mid(r)
    table("Sample type against settings (near: noise 0.5 to 2 and line rate below 2.5 Hz)",
          [("dense, near", lambda r: dense(r) and near(r)), ("dense, other settings", lambda r: dense(r) and not near(r)),
           ("sparse, near", lambda r: r["sparse"] and near(r)), ("sparse, other settings", lambda r: r["sparse"] and not near(r))]
          + [(f"{'sparse' if sp else 'dense'}, {v}", lambda r, sp=sp, c=c: r["sparse"] == sp and r["cls"] == c, 1)
             for sp in (False, True) for c, v in KINDS.items()])
    out += ["", "Nearest subset by damage:", "", *head]
    for c, v in KINDS.items():
        out.append(line(f"nearest, {v}", [r for r in s if r["cls"] == c], []))

    extra = [r for r in dam if r["C"] == "missed" != r["v1"]]
    late = [r["v1_hit"] - r["onset"] for r in extra if r["v1"] == "in time"]
    pre = sum(r["v1"] == "premature" for r in extra)
    out += ["", "## What the stored alarm did on the scans only model C misses", "",
            f"{len(extra)} scans: {pre} premature (a false alarm before the damage, so not counted as missed), {len(late)} after the "
            f"onset, delay quartiles {np.percentile(late, (25, 50, 75)).round().tolist()} lines."]
    # Chance hits: how often the stored / new alarm fires on clean scans between a damaged scan's onset and the end.
    ons = np.array([r["onset"] for r in dam])
    for m in TAUS:
        h = np.array([r[m + "_hit"] for r in cln])
        before = np.mean([np.mean((h >= 0) & (h < o)) for o in ons])
        after = np.mean([np.mean(h >= o) for o in ons])
        out.append(f"Clean scans, {m}: first alarm before a drawn onset line {100 * before:.1f} %, after it {100 * after:.1f} %.")
    for name, f in (("all", lambda r: True), ("nearest", lambda r: near(r) and dense(r)), ("dense", dense), ("sparse", lambda r: r["sparse"])):
        g = [r for r in dam if f(r) and r["v1"] != "premature" and r["C"] != "premature"]
        more, less = sum(r["C"] == "missed" != r["v1"] for r in g), sum(r["v1"] == "missed" != r["C"] for r in g)
        out.append(f"Without scans where either alarm is premature ({name}): {len(g)} scans, missed "
                   f"{sum(r['v1'] == 'missed' for r in g)} -> {sum(r['C'] == 'missed' for r in g)}, +{more} / -{less}, p {sign_p(more, less):.3f}.")
    (d2.OUT / "d6_loop_misses.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
