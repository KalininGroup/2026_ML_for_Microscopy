"""Check the local snapshot and exercise only the three public example loaders."""
import os

import cascade_hunters as ch


def check_map(name, sample):
    shape = (sample["bias"].size, sample["gate"].size)
    assert sample["didv"].shape == sample["current"].shape == shape
    print(f"{name}: didv and current (bias, gate) {shape}")


def main():
    if not os.environ.get("CASCADE_HUNTERS_DATA"):
        raise SystemExit("Source env.sh from the repository root first.")
    root = ch.data_dir()
    assert root.is_dir() and root.name == os.environ["CASCADE_REVISION"]
    print("Dataset revision:", root.name)

    theory = ch.theory_index()
    files = {p.stem for p in (root / "theory/ipt").glob("*.npz")}
    assert len(files) == len(theory) == 86
    assert files == {row["name"] for row in theory}
    qmc = root / "theory/qmc"
    groups = [p for p in qmc.glob("*_plot_*") if p.is_dir()]
    assert len(groups) == 9
    assert all(any(p.suffix in {".dat", ".csv"} for p in d.iterdir()) for d in groups)
    experiments = ch.list_experiments()
    assert len(experiments) == 7 and sum(map(len, experiments.values())) == 20
    print(f"IPT: {len(files)} cascades, CT-QMC: {len(groups)} groups")
    print("Experimental panels:", {k: len(v) for k, v in experiments.items()})

    # With no level filter, pseudo_ids only enumerates directories.
    dev = ch.pseudo_ids("dev")
    assert len(dev) == 60 and set(dev) == set(ch.dev_answers())
    blind = ch.pseudo_ids("test")
    assert len(blind) == 240
    print(f"Development: {len(dev)}, blind: {len(blind)}")

    check_map(dev[0], ch.load_pseudo(dev[0], "dev"))
    name = "th1.06_xi10_eps6"
    cascade = ch.load_theory(name)
    shape = (cascade.nu.size, cascade.w.size)
    assert cascade.Af.shape == cascade.Ac.shape == shape
    print(f"{name}: mirrored Af and Ac (filling, frequency) {shape}")
    check_map("wong2020/fig1c_low_res", ch.load_experiment("wong2020", "fig1c_low_res"))


if __name__ == "__main__":
    main()
