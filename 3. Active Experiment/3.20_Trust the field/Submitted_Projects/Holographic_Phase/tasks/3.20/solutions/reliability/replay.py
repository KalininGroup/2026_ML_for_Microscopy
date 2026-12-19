"""Offline evaluation. Store prefix measurements once, score any declared arm."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from holo_challenge.core import Replay, measurement, metrics, reconstruct
from panels import scenes
from policy import ARMS, LIMIT, prefixes, select, decide


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=1)+'\n')


def prepare(base, folder):
    folder.mkdir(parents=True, exist_ok=False)
    histories, labels, examples = [], [], {}
    for seed, mode, c, v, gap, o, r, truth, twin in scenes(base):
        stream = Replay(o, r)
        history, maps = [], []
        for e, p, se in prefixes(stream, calibrated=True):
            assert stream.used == e['object_frames'] == e['reference_frames']
            e['elapsed'] = gap*(stream.used-1)
            assert abs(e['estimate_rad']-measurement(p)) < 1e-10
            assert decide(e, calibrated=False)[0] == 'flag'
            history.append(e)
            maps.append((p,se))
            if stream.used == 4 and len(histories) == 0:
                # Independent parity check against unmodified organizer code.
                expected = np.mean([reconstruct(a,b).phase for a,b in zip(o[:4],r[:4])], axis=0)
                np.testing.assert_allclose(p, expected, atol=1e-12)
        histories.append(history)
        # Truth never enters prefixes or select. Fixed controls require all looks.
        target = measurement(truth)
        scores = [metrics(p, truth) for p,se in maps]
        labels.append(dict(seed=seed, mode=mode, counts=c, visibility_setting=v,
                           digest=hashlib.sha256(o.tobytes()+r.tobytes()).hexdigest(),
                           truth=target, twin=None if twin is None else measurement(twin),
                           scores=scores))
        if mode not in examples and v >= .35 and c >= 30:
            j = next(i for i,e in enumerate(history) if e['decision'] != 'reacquire')
            p,se = maps[j]
            examples[mode] = dict(seed=seed, look=j)
            np.savez_compressed(folder/(mode+'.npz'), phase=p, se=se, truth=truth,
                                gradient=np.stack(np.gradient(p)), object_hologram=o[0])
    write(folder/'history.json', histories)
    write(folder/'truth.json', labels)
    write(folder/'examples.json', examples)


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else None


def summary(rows):
    keep = [r for r in rows if r['decision']=='accept']
    wrong = sum(r['wrong'] for r in rows)
    return dict(cases=len(rows), accepted=len(keep), accepted_fraction=len(keep)/len(rows),
                wrong=wrong, wrong_all=wrong/len(rows), wrong_accepted=wrong/len(keep) if keep else None,
                accepted_mae=mean(keep,'measurement_error_rad'),
                accepted_coverage=mean(keep,'covered'), accepted_width=mean(keep,'width'),
                accepted_phase=mean(keep,'phase_rmse_rad'),
                accepted_gradient=mean(keep,'gradient_rmse_rad_per_pixel'),
                interval_coverage=mean(rows,'covered'), width=mean(rows,'width'),
                mae=mean(rows,'measurement_error_rad'), phase=mean(rows,'phase_rmse_rad'),
                gradient=mean(rows,'gradient_rmse_rad_per_pixel'),
                object_frames=sum(r['object_frames'] for r in rows),
                reference_frames=sum(r['reference_frames'] for r in rows),
                mean_frames=mean(rows,'total_frames'), score=len(keep)-2*wrong)


def evaluate(folder, arm):
    histories = json.loads((folder/'history.json').read_text())
    choices = select(histories, arm)
    labels = json.loads((folder/'truth.json').read_text())
    rows = []
    assert len(choices)==len(labels)==len(histories)==96
    for (j, decision), hist, lab in zip(choices,histories,labels):
        e = hist[j]
        score = lab['scores'][j]
        err = abs(e['estimate_rad']-lab['truth'])
        assert abs(err-score['measurement_error_rad']) < 1e-10
        assert e['total_frames']==2*e['object_frames']==2*e['reference_frames']
        row = dict(e, **{k:v for k,v in lab.items() if k!='scores'}, **score)
        row.update(look=j, decision=decision, wrong=decision=='accept' and err>LIMIT,
                   covered=e['lower_rad']<=lab['truth']<=e['upper_rad'], width=2*e['half_width_rad'])
        row['reason'] = e['reason'] if arm=='online' else arm
        if lab['twin'] is not None:
            row['twin_error'] = abs(e['estimate_rad']-lab['twin'])
        rows.append(row)
    result = summary(rows)
    result['by_mode'] = {m:summary([r for r in rows if r['mode']==m])
                         for m in sorted(set(r['mode'] for r in rows))}
    write(folder/(arm+'.json'), dict(summary=result, rows=rows))
    print(arm, {k:v for k,v in result.items() if k!='by_mode'},flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--seed', type=int, default=920130)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--cached', action='store_true')
    a = parser.parse_args()
    if not a.cached:
        prepare(a.seed, a.folder)
    for arm in ([a.arm] if a.arm else ARMS):
        evaluate(a.folder, arm)
