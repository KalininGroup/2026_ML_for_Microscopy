"""Independent controls and directed similarity analysis. No tuning data."""
from time import perf_counter

import cascade_hunters as ch
from cascade_hunters.baseline import prep
from cascade_hunters.forward import Grid, make_pseudo, nuisance_off
import numpy as np

from . import method as m
from .lab import OUT, config, save
from .stats import describe, flags, metrics, transitions

VIEWS = np.array([[0., 9.5, 0., 0., 0.], [1., 8.93, 0., 0., 0.],
                  [-1., 10.07, 0., 0., 0.], [1., 8.93, .1, -1., 1.]])
GROUPS = {"clean": [0], "affine": [1, 2], "combined": [3]}
ARMS = ("nominal", "direct", "known", "affine", "joint")


def render(t, eta, rng):
    params = nuisance_off()
    params.update(zip(("V_cnp", "dV_per_nu", "c_nl", "dE0", "gamma_tip"), eta))
    pe = make_pseudo(t, params, Grid.like("wong2020-low"), rng, max_nu_gap=.151, noise=False)
    return {k: m.readonly(pe[k].astype(np.float32).astype(float))
            for k in ("bias", "gate", "didv", "current")}


def matrix(sample):
    gate = sample["gate"]
    win = abs(gate) <= 30
    assert np.array_equal(gate[win], np.arange(-30, 31))
    p = prep(sample["didv"][:, win], Grid.like("wong2020-low").bias).ravel()
    p -= p.mean()
    return p / np.linalg.norm(p)


def scale_profile(problem, source, rival):
    # On a fixed fine grid, re-optimize b separately for every a and template.
    steps = range(-16, 17)
    values = []
    for scale in steps:
        grid = np.array([[b, scale, 0, 0, 0] for b in steps])
        values.append(problem.scores(m.physical(grid)[None]).max(axis=1))
    scores = np.array(values)
    lead = scores.argmax(axis=1)
    return dict(a=m.physical(m.lattice((1,), steps))[:, 1], true=scores[:, source],
                rival=scores[:, rival], all_max=scores.max(axis=1),
                switches=int(np.count_nonzero(np.diff(lead))),
                ties=int(((scores == scores.max(axis=1, keepdims=True)).sum(axis=1) > 1).sum()),
                rival_above=int((scores[:, rival] > scores[:, source]).sum()))


def ambiguity(lib, chosen, clean, before, after):
    truth = np.array(lib.triples)[chosen]
    near = flags(np.array(lib.triples)[None], truth[:, None]).all(axis=2)
    wrong = np.arange(len(lib.triples))[None] != chosen[:, None]
    result = {}
    for label, table in (("nominal", before), ("affine", after)):
        rival = np.where(wrong, table, -np.inf).argmax(axis=1)
        rival_r = table[np.arange(len(chosen)), rival]
        own = table[np.arange(len(chosen)), chosen]
        far = np.where(~near, table, -np.inf).max(axis=1)
        result[label] = dict(correct=describe(own), rival=describe(rival_r),
                             distant=describe(far), gap=describe(own - rival_r),
                             far_gap=describe(own - far),
                             best_wrong_near=int(near[np.arange(len(chosen)), rival].sum()),
                             ties=int((own == rival_r).sum()),
                             wins=int((own > rival_r).sum()))
        if label == "nominal":
            first_rival = rival
    j = rival_r.argmax()
    result.update(rival_switches=int((first_rival != rival).sum()),
                  winner_switches=int((before.argmax(1) != after.argmax(1)).sum()),
                  wrong_increased=int(((after > before) & wrong).sum()),
                  wrong_count=int(wrong.sum()),
                  mean_wrong_gain=float((after - before)[wrong].mean()),
                  strongest_before=float(before[j, rival[j]]),
                  strongest_after=float(after[j, rival[j]]),
                  strongest_near=bool(near[j, rival[j]]),
                  profile=scale_profile(m.Match(lib, clean[j], False), chosen[j], rival[j]))
    return result


def summarize(lib, chosen, winners, eta, tables, times):
    labels = [dict(zip(m.FIELDS, x)) for x in lib.triples]
    summary = {}
    gate = np.arange(-30, 31)
    for group, views in GROUPS.items():
        rows = {}
        truth = [dict(labels[i], level=group) for i in chosen for _ in views]
        for k, arm in enumerate(ARMS):
            indices = winners[k][:, views]
            pred = [labels[i] for i in indices.ravel()]
            metric, hits, confusion = metrics(pred, truth)
            if k == 0:
                control = hits
            fits = eta[k][:, views]
            mae = np.abs(fits - VIEWS[views]).mean(axis=1)
            dnu = m.invert(gate, fits) - m.invert(gate, VIEWS[views])
            errors = np.sqrt(np.mean(dnu**2, axis=-1))
            rows[arm] = dict(metrics=metric[group], confusion=confusion,
                             transitions=transitions(control, hits), seconds=times[k][:, views].sum(),
                             mae=dict(zip(m.AXES, mae.mean(axis=0).tolist())),
                             worst_source_mae=dict(zip(m.AXES, mae.max(axis=0).tolist())),
                             mean_rmse=float(errors.mean()), pooled_rmse=float(np.sqrt((dnu**2).mean())),
                             sources_all_near=int(hits["near"].reshape(12, -1).all(axis=1).sum()),
                             sources_all_exact=int(hits["exact"].reshape(12, -1).all(axis=1).sum()))
        direct, known = tables[1][:, views], tables[2][:, views]
        rows["audit"] = dict(score_abs_error=describe(abs(direct - known)),
                             known_source_r=describe(known[np.arange(12), :, chosen]),
                             direct_source_r=describe(direct[np.arange(12), :, chosen]))
        summary[group] = rows
    return summary

def main():
    rng = np.random.default_rng(3101)
    start = perf_counter()
    lib = m.Library(True)
    chosen = rng.choice(len(lib.triples), size=12, replace=False)
    setup = perf_counter() - start
    shape = (len(ARMS), 12, 4)
    winners = np.empty(shape, int)
    eta = np.empty((*shape, 5))
    tables = np.empty((*shape, 86))
    times = np.empty(shape)
    forward_times = []
    for v, truth in enumerate(VIEWS):
        start = perf_counter()
        samples = [render(ch.load_theory(name), truth, rng) for name in lib.names]
        direct_matrix = np.array([matrix(sample) for sample in samples])
        forward_times.append(perf_counter() - start)
        if v == 0:
            clean = [samples[i] for i in chosen]
        for j, source in enumerate(chosen):
            sample = samples[source]
            for k, arm in enumerate(ARMS):
                start = perf_counter()
                if arm in ("direct", "known"):
                    # Only these two controls see the known calibration.
                    if arm == "direct":
                        rho = direct_matrix @ matrix(sample)
                    else:
                        problem = m.Match(lib, sample, True)
                        rho = problem.scores(truth[None, None])[:, 0]
                    index = m.winner(rho, np.zeros(86), lib.triples)
                    fit = truth
                else:
                    r = m.register(lib, sample, config(arm))
                    index, fit, rho = r.index, r.eta[r.index], r.raw
                times[k, j, v] = perf_counter() - start
                winners[k, j, v], eta[k, j, v], tables[k, j, v] = index, fit, rho
        np.savez(OUT / f"view{v}.npz", chosen=chosen, winners=winners[:, :, v],
                 eta=eta[:, :, v], scores=tables[:, :, v], seconds=times[:, :, v])
        print("view", v, "exact counts", (winners[:, :, v] == chosen).sum(axis=1), flush=True)
        if v == 0:
            assert np.all(winners[:, :, 0] == chosen), "investigate clean alignment"
        assert np.all(winners[1, :, v] == chosen), "investigate known forward render"
    summary = summarize(lib, chosen, winners, eta, tables, times)
    result = dict(groups=summary, ambiguity=ambiguity(lib, chosen, clean, tables[0, :, 0],
                                                       tables[3, :, 0]),
                  bank_seconds=setup, render_seconds=forward_times, sources=12)
    save("controls.json", result)
    for group, stats in summary.items():
        print(group, stats["audit"])


if __name__ == "__main__":
    main()
