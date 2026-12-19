"""Adoption comparison repeated on the night job's second fresh list, plus the new alarm at its case 2 level.

    F:/Anaconda/envs/microhack/python.exe results/track_a/d5_second_list.py

Written AFTER the verdict and after d5_adoption.py was read: exploratory. The rule's answer is the one of d5_adoption.py.
Reads scores_final_*.npz of both stages (mix_final; mix_final2, seeds from 14,000,000), scores nothing anew,
writes d2/d5_second_list.md.
"""
import d5_adoption as d5
from d5_adoption import d2, np


def main() -> None:
    sets = {"first fresh list": ("mix_final", d2.OUT), "second fresh list": ("mix_final2", d2.OUT / "second")}
    out = ["Exploratory, after the verdict; the users' rule is answered in `d5_adoption.md`."]
    for title, (name, folder) in sets.items():
        _, labels = d2.load_set(name)
        P = {m: np.load(folder / f"scores_final_{m}.npz")[f"{name}_p"] for m in ("v1", "C")}
        assert len(labels) == len(P["v1"]) == len(P["C"]) == 3200
        for tau in (0.88835, 0.87):
            table, ok, _ = d5.compare(("stored alarm", P["v1"], d5.STORED_TAU), ("new alarm (model C)", P["C"], tau), labels)
            out += ["", f"## {title}, new alarm at {tau}", *table, ""]
            out += [f"- {d5.NAMES[r]}: better in {', '.join(v['better']) or 'nothing'}, worse in {', '.join(v['worse']) or 'nothing'}"
                    f"; false-alarm condition {'holds' if v['false alarms'] else 'fails'}" for r, v in ok.items()]
    (d2.OUT / "d5_second_list.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
