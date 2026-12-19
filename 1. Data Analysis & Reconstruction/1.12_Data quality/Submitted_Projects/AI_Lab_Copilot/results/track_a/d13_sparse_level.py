"""Exploratory: would a lower alarm level on mostly empty scans help model_v2? Existing scores only.

    F:/Anaconda/envs/microhack/python.exe results/track_a/d13_sparse_level.py

Emptiness judged causally at line 102 as in d8_switch.py. One level per judged scene type, each set to 5 % false alarms on the
clean scans of the choosing and level lists (official and mixed recorders one half each); tested on mix_final + mix_final2.
"""
import d8_switch as e  # first: sets the DLL folder
from d8_switch import HistGradientBoostingClassifier, d, early, is_sparse, np

from d12_combined import calibrate


def main() -> None:
    F, lab = d.load_set("mix_choose")
    judge = HistGradientBoostingClassifier(max_iter=100, random_state=0).fit(early(F, lab), is_sparse(lab))
    guess = lambda F, lab: judge.predict(early(F, lab)).astype(bool)
    scores = np.load(d.OUT / "scores_choose_C.npz")
    peak, side = {}, {}
    for name in (*d.train.CLEAN_LISTS, d.LISTS["level"]):
        F, lab = d.load_set(name)
        peak[name], side[name] = scores[f"{name}_p"][:, -1], guess(F, lab)
    group = lambda want: [np.concatenate([peak[n][side[n] == want] for n in names]) for names in (d.train.CLEAN_LISTS, (d.LISTS["level"],))]
    level = {want: calibrate(group(want)) for want in (False, True)}
    P, labels, g = [], [], []
    for name, folder in (("mix_final", d.OUT), ("mix_final2", d.OUT / "second")):
        F, lab = d.load_set(name)
        labels += lab
        g.append(guess(F, lab)), P.append(np.load(folder / "scores_final_C.npz")[f"{name}_p"])
    P, g = np.concatenate(P), np.concatenate(g)
    on, cls, rec = (np.array([x[k] for x in labels]) for k in ("onset_line", "degradation_class", "recorder"))
    sp = is_sparse(labels)
    out = [f"Levels: dense {level[False]:.4f}, empty {level[True]:.4f}, common 0.88835", "",
           "| Scans | level | false alarms | missed | missed or premature | mean delay cost |", "|---|---|---|---|---|---|"]
    for title, s in (("all, sparse", sp), ("all, dense", ~sp), ("organisers', sparse", sp & (rec == "official")), ("our loop, sparse", sp & (rec == "loop"))):
        for way, tau in (("one", np.full(len(g), 0.88835)), ("two", np.where(g, level[True], level[False]))):
            hit = np.where(P[:, -1] >= tau, np.argmax(P >= tau[:, None], axis=1), -1)
            c, x = s & (cls == 0), s & (cls > 0)
            cost = np.where(hit >= on, hit - on, 1024 - on)
            out.append(f"| {title} | {way} | {100 * (hit[c] >= 0).mean():.1f} % of {c.sum()} | {100 * (hit[x] < 0).mean():.1f} % of {x.sum()} | "
                       f"{100 * (hit[x] < on[x]).mean():.1f} % | {cost[x].mean():.0f} |")
    (d.OUT / "d13_sparse_level.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
