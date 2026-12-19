"""External pretraining of LaMa. Never uses Challenge images.

Both networks start from the converted big-lama photo generator. Scanning probe network: MoS2 and
BaSnO3 (AFM, zoomed 2x). STEM network: simulated graphene and Warwick (four masks only).

    python -m examples.lama_pretrain --generator runs/weights/big-lama-generator.pt \
        --data data/external/processed --output runs/weights/lama-pretrain.pt

After training, train and eval mode are compared on the fixed validation batches; frozen
BatchNorm statistics make them identical. An interrupted run continues from its snapshot under
runs/resume when called again identically. --steps 0 writes the photo weights only.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from examples.lama import (
    compute_loss,
    compute_output,
    features,
    load_networks,
    save_networks,
)
from examples.pretrain_common import (
    FAMILIES,
    MaskedImageStream,
    external_sources,
    file_digest,
    mode_gap,
    state_folder,
    train_networks,
)

SEED = 152026
VALIDATION_BATCHES = 8
ARCHIVES = ("mos2", "basno3", "simulated_graphene", "warwick")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generator", type=Path, required=True, help="output of examples.lama_convert")
    parser.add_argument("--data", type=Path, default=Path("data/external/processed"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    args = parser.parse_args()
    config = {key: value for key, value in vars(args).items() if key not in ("generator", "data", "output")}
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    networks = load_networks(None, device, generator=args.generator)
    metadata = {"config": config, "seed": SEED, "generator_sha256": file_digest(args.generator)}
    if args.steps:
        metadata["data"] = {name: file_digest(args.data / f"{name}.npz") for name in ARCHIVES}
        streams, validation = {}, {}
        rng = np.random.default_rng(SEED)
        for family in FAMILIES:
            streams[family] = MaskedImageStream(external_sources(args.data, family, False), features, args.batch_size, SEED)
            held_out = MaskedImageStream(external_sources(args.data, family, True), features, args.batch_size, SEED)
            validation[family] = [held_out.batch(rng) for _ in range(VALIDATION_BATCHES)]
        folder = state_folder("lama-pretrain", metadata)
        metadata["log"] = train_networks(networks, streams, compute_loss, config, folder, validation)
        precision = args.precision if device.type == "cuda" else "float32"
        autocast_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(precision)
        metadata["modes"] = mode_gap(networks, validation, compute_output, device, autocast_dtype)
        print(json.dumps({"modes": metadata["modes"]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_networks(networks, args.output, metadata)
    print(json.dumps({"output": str(args.output), "sha256": file_digest(args.output)}))


if __name__ == "__main__":
    main()
