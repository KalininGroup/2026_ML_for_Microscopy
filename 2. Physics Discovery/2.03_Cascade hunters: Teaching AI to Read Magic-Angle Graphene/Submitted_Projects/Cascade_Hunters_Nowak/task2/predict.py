"""Checkpoint-only inference. Run from repository root; no synthetic training archive needed."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
import cascade_hunters as ch
from cascade_hunters.forward import Grid
from cascade_hunters.score import score, report

HERE = Path(__file__).resolve().parent
NAMES = ['theta', 'eps', 'w0w1']


def preprocess(pe, grid):
    image = np.asarray(pe['didv'], dtype=np.float32)
    if image.shape != (len(pe['bias']), len(pe['gate'])):
        raise ValueError('Expected bias-by-gate map')
    if len(pe['bias']) != len(grid.bias) or not np.allclose(pe['bias'], grid.bias):
        raise ValueError('Pseudo spectrum must use the training bias grid')
    positions = np.searchsorted(grid.gate, pe['gate'])
    if (np.any(positions >= len(grid.gate)) or len(np.unique(positions)) != len(positions)
            or not np.allclose(grid.gate[positions], pe['gate'])):
        raise ValueError('Gate coordinates do not match training grid')
    finite = np.isfinite(image)
    if not finite.any():
        raise ValueError('No finite spectrum values')
    image = np.where(finite, image, np.median(image[finite]))
    low, high = np.percentile(image, [1, 99])
    image = np.clip((image-low)/max(high-low, 1e-12), 0, 1)
    full = np.zeros((len(grid.bias), len(grid.gate)), dtype=np.float32)
    full[:, positions] = image
    return full


def load_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['parameter_names'] != NAMES:
        raise ValueError('Unexpected parameter order')
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.to(device).eval(), checkpoint


def predict(images, model, checkpoint, device, batch_size=32):
    mean = checkpoint['channel_mean'].to(device)
    std = checkpoint['channel_std'].to(device)
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            x = torch.from_numpy(images[start:start+batch_size, None]).to(device)
            outputs.append(model((x.repeat(1, 3, 1, 1)-mean)/std).cpu().numpy())
    return (np.concatenate(outputs)*checkpoint['target_std'].numpy()
            + checkpoint['target_mean'].numpy())


def write_csv(path, ids, predictions):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id']+NAMES)
        writer.writerows([pid, *map(float, values)] for pid, values in zip(ids, predictions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=HERE.parent/'submission/artifacts/resnet18_checkpoint.pt')
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--output', type=Path, default=HERE.parent/'submission/results')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, checkpoint = load_model(args.checkpoint, args.device)
    grid = Grid.like('wong2020-low')
    ids = ch.pseudo_ids(args.split)
    if len(ids) != (60 if args.split == 'dev' else 240):
        raise ValueError('Unexpected split size; check dataset version')
    images = np.stack([preprocess(ch.load_pseudo(pid, args.split), grid) for pid in ids])
    continuous = predict(images, model, checkpoint, args.device)
    valid = np.array([[r[k] for k in NAMES] for r in ch.theory_index()])
    if not np.allclose(np.unique(checkpoint['labels'].numpy(), axis=0), np.unique(valid, axis=0), atol=1e-6):
        raise ValueError('Checkpoint labels differ from official theory index')
    distances = (((continuous[:, None]-valid[None])/checkpoint['target_std'].numpy())**2).sum(2)
    projected = valid[distances.argmin(1)]
    if not np.isfinite(continuous).all():
        raise ValueError('Nonfinite predictions')
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/f'{args.split}_continuous.csv', ids, continuous)
    write_csv(args.output/f'{args.split}_submission.csv', ids, projected)
    metadata = dict(split=args.split, n=len(ids), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                    data_path=str(ch.io.data_dir()), projection='nearest valid triple in training-standardized coordinates')
    if args.split == 'dev':
        answers = ch.dev_answers()  # only accessed after predictions have been produced
        truth = np.array([[answers[pid][k] for k in NAMES] for pid in ids])
        metadata['continuous_mae'] = dict(zip(NAMES, np.abs(continuous-truth).mean(0).tolist()))
        metadata['continuous_rmse'] = dict(zip(NAMES, np.sqrt(((continuous-truth)**2).mean(0)).tolist()))
        for name, predictions in [('continuous', continuous), ('projected', projected)]:
            result = score({pid: dict(zip(NAMES, values)) for pid, values in zip(ids, predictions)}, answers)
            metadata[name+'_score'] = result
            print(name, report(result), sep='\n')
    (args.output/f'{args.split}_metrics.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Wrote', args.output.resolve())


if __name__ == '__main__':
    main()
