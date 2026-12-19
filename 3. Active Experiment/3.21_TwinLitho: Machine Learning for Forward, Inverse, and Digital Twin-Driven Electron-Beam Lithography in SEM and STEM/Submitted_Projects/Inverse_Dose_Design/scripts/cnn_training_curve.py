"""Re-run the CNN training of scripts/train_cnn.py (same data, settings and seed) and
record, after every epoch, the mean IoU on our validation layouts (seeds 50-61, never
trained on) plus the predicted dose for three of them. The shipped model is not
overwritten; the retrained weights are compared with it instead.

Writes results/cnn_training_curve.csv, results/cnn_training_snapshots.npz.
CPU, ~12 min on 4 cores.
"""
import sys, csv, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from tli import geometry, metrics, margin_inverse
from tli.bench import twins, VALIDATION_CASES, SIZE
from tli.cnn import train, load

torch.set_num_threads(4)
nominal, _ = twins()
pitch = nominal.process.pitch
masks = [geometry(f, s, SIZE, pitch) for f, s in VALIDATION_CASES]
batch = torch.from_numpy(np.stack(masks).astype(np.float32))[:, None]
SNAP = [VALIDATION_CASES.index(c) for c in (('lines', 50), ('dots', 50), ('rings', 50))]


def iou(dose, mask):
    return metrics(nominal.forward(dose) >= 1, mask, pitch)['IoU']


ref = {'Host Physics 35': np.mean([iou(nominal.inverse(m)[0], m) for m in masks]),
       'Margin solver': np.mean([iou(margin_inverse(nominal, m)[0], m) for m in masks])}
print({k: round(v, 3) for k, v in ref.items()}, flush=True)

rows, snaps = [], {}
def on_epoch(ep, net, loss):
    dose = net(batch)[:, 0].double().numpy()
    ious = [iou(d, m) for d, m in zip(dose, masks)]
    rows.append(dict(epoch=ep, train_loss=loss, val_IoU=float(np.mean(ious)),
                     val_IoU_min=float(np.min(ious))))
    snaps[ep] = np.stack([dose[i] for i in SNAP])
    print(f'epoch {ep} val IoU {np.mean(ious):.3f} (min {np.min(ious):.3f})', flush=True)

t0 = time.time()
net = train(nominal, n_layouts=2000, epochs=25, batch=32, lr=2e-3, seed=0, on_epoch=on_epoch)
shipped = load(ROOT / 'models/unet_nominal.pt', cap=nominal.process.cap)
diff = max((a - b).abs().max().item() for a, b in zip(net.state_dict().values(),
                                                      shipped.state_dict().values()))
print(f'training {time.time() - t0:.0f} s; max weight difference vs shipped model {diff:.2e}')

with open(ROOT / 'results/cnn_training_curve.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) + ['ref_host', 'ref_solver'])
    w.writeheader()
    for r in rows:
        w.writerow({**r, 'ref_host': ref['Host Physics 35'], 'ref_solver': ref['Margin solver']})
np.savez_compressed(ROOT / 'results/cnn_training_snapshots.npz',
                    epochs=np.array(sorted(snaps)), dose=np.stack([snaps[e] for e in sorted(snaps)]),
                    masks=np.stack([masks[i] for i in SNAP]), weight_diff=diff)
