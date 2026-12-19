"""Exploratory (2026-12-16): model_v1 on mostly empty scans, model_v2 otherwise; and official val split by scene type.

    F:/Anaconda/envs/microhack/python.exe results/track_a/d8_switch.py

Existing scores only (d2_mixed.py, d4_second.py), both fresh lists (mix_final, mix_final2) together. Emptiness either from
the known scene kind (upper bound) or judged causally at line 102, the last line before an alarm is possible, by a small
classifier on the detector's own inputs, fitted on mix_choose. Writes <data>/d2/d8_switch.md.
"""
import d7_sparse as s7  # first: sets the DLL folder
from d7_sparse import d, np, is_sparse

from sklearn.ensemble import HistGradientBoostingClassifier

TAUS = {"v1": 0.886, "C": 0.88835}


def early(F: np.ndarray, labels: list[dict]) -> np.ndarray:
    """Detector inputs after line 102."""
    return np.stack([d.te.temporal_scan(f[:103], float(lab["pixel_size_nm"]))[-1] for f, lab in zip(F, labels)])


def main() -> None:
    F, lab = d.load_set("mix_choose")
    judge = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(early(F, lab), is_sparse(lab))
    P, labels, guess = {m: [] for m in TAUS}, [], []
    for name, folder in (("mix_final", d.OUT), ("mix_final2", d.OUT / "second")):
        F, lab = d.load_set(name)
        labels += lab
        guess.append(judge.predict(early(F, lab)))
        for m in P:
            P[m].append(np.load(folder / f"scores_final_{m}.npz")[f"{name}_p"])
    P, guess = {m: np.concatenate(v) for m, v in P.items()}, np.concatenate(guess).astype(bool)
    sp = is_sparse(labels)
    on, cls, rec = (np.array([x[k] for x in labels]) for k in ("onset_line", "degradation_class", "recorder"))
    hit = {m: np.where(p[:, -1] >= TAUS[m], np.argmax(p >= TAUS[m], axis=1), -1) for m, p in P.items()}
    ways = {"model_v1 only": hit["v1"], "model_v2 only": hit["C"], "switch, scene kind known": np.where(sp, hit["v1"], hit["C"]),
            "switch, judged at line 102": np.where(guess, hit["v1"], hit["C"])}
    out = ["# Exploratory: a switch between the two models, and official val by scene type", "",
           f"Judging emptiness at line 102: {100 * (guess == sp).mean():.1f} % of {len(sp)} fresh scans right.", "",
           "| Scans from | alarm | false alarms | on sparse clean | on dense clean | missed | missed or premature | of these on sparse |", "|---|---|---|---|---|---|---|---|"]
    pc = lambda v: f"{100 * v.mean():.1f} % ({v.sum()}/{v.size})"
    for r, title in (("official", "organisers' simulator"), ("loop", "our loop")):
        g = rec == r
        for way, h in ways.items():
            c, x = g & (cls == 0), g & (cls > 0)
            out.append(f"| {title} | {way} | {pc(h[c] >= 0)} | {pc(h[c & sp] >= 0)} | {pc(h[c & ~sp] >= 0)} | {pc(h[x] < 0)} | "
                       f"{pc(h[x] < on[x])} | {pc(h[x & sp] < on[x & sp])} |")
    _, val = d.n1.official("val", 1)
    res = np.load(d.OUT / "scores_final_v1.npz")["val_p"], np.load(d.OUT / "scores_final_C.npz")["val_p"]
    image = np.array([x["sample_source"] != "analytic" for x in val])
    on, cls = (np.array([x[k] for x in val]) for k in ("onset_line", "degradation_class"))
    out += ["", "## Official val", "", f"Image-based (sparse) scenes: {(image & (cls > 0)).sum()} of {(cls > 0).sum()} damaged, "
            f"{(image & (cls == 0)).sum()} of {(cls == 0).sum()} clean.", "",
            "| Level | model | sparse: missed / premature | sparse clean alarms | dense: missed / premature | dense clean alarms |", "|---|---|---|---|---|---|"]
    for case, taus in (("case 1", (0.971, 0.937)), ("case 2", (0.886, 0.87))):
        for m, p, tau in zip(("model_v1", "model_v2"), res, taus):
            h = np.where(p[:, -1] >= tau, np.argmax(p >= tau, axis=1), -1)
            cell = []
            for g in (image, ~image):
                x, c = g & (cls > 0), g & (cls == 0)
                cell += [f"{(h[x] < 0).sum()} / {((h[x] >= 0) & (h[x] < on[x])).sum()} of {x.sum()}", f"{(h[c] >= 0).sum()} of {c.sum()}"]
            out.append(f"| {case}, {tau} | {m} | " + " | ".join(cell) + " |")
    for i in np.flatnonzero(image):
        out.append(f"- {val[i]['scan_id']}: {val[i]['sample_source']} {val[i]['sample_category']}, {'clean' if cls[i] == 0 else f'class {cls[i]}'}, {val[i]['pixel_size_nm']:g} nm/px, final "
                   f"v1 {res[0][i, -1]:.3f}, v2 {res[1][i, -1]:.3f}")
    (d.OUT / "d8_switch.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
