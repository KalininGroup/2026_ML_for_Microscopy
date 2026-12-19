"""External pretraining of the conditional diffusion model. Never uses Challenge images.

Both networks start from scratch. Scanning probe network: MoS2 and BaSnO3 (AFM, zoomed 2x). STEM
network: simulated graphene and Warwick (four masks only).

    python -m examples.diffusion_pretrain --data data/external/processed --output runs/weights/diffusion-pretrain.pt

Afterwards the saved checkpoint goes through the regular build() path on held-out cases of both
families to measure the sampling time per case (all samples of a case as one batch). An interrupted
run continues from its snapshot under runs/resume when called again identically.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from examples.diffusion import (
    CHANNELS,
    build,
    compute_loss,
    features,
    load_networks,
    save_networks,
)
from examples.pretrain_common import (
    FAMILIES,
    MaskedImageStream,
    external_sources,
    file_digest,
    state_folder,
    train_networks,
)
from trustfill.api import Input

SEED = 152026
VALIDATION_BATCHES = 8
ARCHIVES = ("mos2", "basno3", "simulated_graphene", "warwick")
BENCHMARK_DATASETS = {"spm": "afm_height", "stem": "stem"}
BENCHMARK_SIZE = 256  # Challenge image side


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/external/processed"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--channels", default=",".join(map(str, CHANNELS)))
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--benchmark-cases", type=int, default=8, help="cases per family for the sampling time")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--sampling-steps", type=int, default=50)
    args = parser.parse_args()
    channels = tuple(int(width) for width in args.channels.split(","))
    config = {key: value for key, value in vars(args).items() if key not in ("data", "output")}
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    networks = load_networks(None, device, channels)
    metadata = {"config": config, "seed": SEED, "data": {name: file_digest(args.data / f"{name}.npz") for name in ARCHIVES},
                "parameters": sum(parameter.numel() for parameter in networks["spm"].parameters())}
    print(json.dumps({"parameters_per_network": metadata["parameters"]}), flush=True)
    streams, validation = {}, {}
    rng = np.random.default_rng(SEED)
    for family in FAMILIES:
        streams[family] = MaskedImageStream(external_sources(args.data, family, False), features, args.batch_size, SEED)
        held_out = MaskedImageStream(external_sources(args.data, family, True), features, args.batch_size, SEED)
        validation[family] = [held_out.batch(rng) for _ in range(VALIDATION_BATCHES)]
    folder = state_folder("diffusion-pretrain", metadata)
    metadata["log"] = train_networks(networks, streams, compute_loss, config, folder, validation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_networks(networks, args.output, metadata)
    print(json.dumps({"output": str(args.output), "sha256": file_digest(args.output)}), flush=True)
    if not args.benchmark_cases:
        return
    del networks
    predict = build({"checkpoint": str(args.output), "device": args.device, "precision": args.precision,
                     "samples": args.samples, "sampling_steps": args.sampling_steps})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for family, batches in validation.items():
        inputs = torch.cat([batch["inputs"] for batch in batches if batch["inputs"].shape[-1] == BENCHMARK_SIZE])
        inputs = inputs[: args.benchmark_cases + 1, :, :, :]
        seconds = []
        for index in range(inputs.shape[0]):
            mask = inputs[index, 1, :, :].numpy() > 0.5
            image = np.where(mask, np.nan, inputs[index, 0, :, :].numpy())
            start = time.perf_counter()
            prediction = predict(Input(image, mask, BENCHMARK_DATASETS[family], "lakes", {}, index))
            seconds.append(time.perf_counter() - start)
            if not np.isfinite(prediction.mean).all() or not np.isfinite(prediction.std_raw).all():
                raise FloatingPointError(f"{family}: non-finite sample mean or spread")
        record = {"family": family, "size": list(image.shape), "samples": args.samples, "sampling_steps": args.sampling_steps,
                  "seconds_per_case": float(np.mean(seconds[1:])), "first_case_seconds": seconds[0]}
        if device.type == "cuda":
            record["peak_gpu_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
