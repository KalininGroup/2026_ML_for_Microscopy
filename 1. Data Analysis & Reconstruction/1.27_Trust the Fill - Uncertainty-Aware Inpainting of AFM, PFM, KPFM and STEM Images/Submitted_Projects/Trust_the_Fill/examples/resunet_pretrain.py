"""External pretraining of the residual U-Net. Never uses Challenge images.

Scanning probe network: MoS2 and BaSnO3 (AFM, zoomed 2x). STEM network: simulated graphene and
Warwick (four masks only). Both start from ImageNet and are saved in one checkpoint file.

    python -m examples.resunet_pretrain --data data/external/processed --output runs/weights/resunet-pretrain.pt
    python -m examples.resunet_pretrain --steps 0 --output runs/weights/resunet-imagenet.pt

The second call writes the ImageNet start without external data for the control run.
An interrupted run continues from its snapshot under runs/resume when called again identically.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from examples.pretrain_common import (
    FAMILIES,
    MaskedImageStream,
    external_sources,
    file_digest,
    state_folder,
    train_networks,
)
from examples.resunet import (
    IMAGENET,
    compute_loss,
    features,
    load_networks,
    save_networks,
)

SEED = 152026
VALIDATION_BATCHES = 8
ARCHIVES = ("mos2", "basno3", "simulated_graphene", "warwick")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/external/processed"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    args = parser.parse_args()
    config = {key: value for key, value in vars(args).items() if key not in ("data", "output")}
    torch.manual_seed(SEED)
    networks = load_networks(None, torch.device(args.device), imagenet=True)
    data, log = {}, []
    if args.steps:
        data = {name: file_digest(args.data / f"{name}.npz") for name in ARCHIVES}
        streams, validation = {}, {}
        rng = np.random.default_rng(SEED)
        for family in FAMILIES:
            streams[family] = MaskedImageStream(external_sources(args.data, family, False), features, args.batch_size, SEED)
            held_out = MaskedImageStream(external_sources(args.data, family, True), features, args.batch_size, SEED)
            validation[family] = [held_out.batch(rng) for _ in range(VALIDATION_BATCHES)]
        folder = state_folder("resunet-pretrain", {"config": config, "data": data, "seed": SEED})
        log = train_networks(networks, streams, compute_loss, config, folder, validation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_networks(networks, args.output, {"log": log, "config": config, "data": data, "seed": SEED, "encoder": IMAGENET})
    print(json.dumps({"output": str(args.output), "sha256": file_digest(args.output)}))


if __name__ == "__main__":
    main()
