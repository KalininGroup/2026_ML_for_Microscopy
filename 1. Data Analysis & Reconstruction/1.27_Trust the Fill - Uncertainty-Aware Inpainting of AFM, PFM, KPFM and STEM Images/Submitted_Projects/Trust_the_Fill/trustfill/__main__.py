"""Offline commands for the submitted DLBlend method."""

import argparse
from pathlib import Path

from .dlblend import SEED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser(
        "prepare", help="generate or verify grouped holdout masks"
    )
    train = commands.add_parser(
        "train", help="fine-tune one network in one Train rotation"
    )
    fit = commands.add_parser(
        "fit", help="fit mask weights and distance calibration across five rotations"
    )
    export = commands.add_parser(
        "export", help="write mean and standard deviation for the original gaps"
    )
    for command in (prepare, train, fit, export):
        command.add_argument(
            "--source",
            type=Path,
            required=True,
            help="local challenge archives and manifests",
        )
        command.add_argument(
            "--dataset",
            type=Path,
            required=True,
            help="local directory for prepared holdouts",
        )
    for command in (train, fit, export):
        command.add_argument(
            "--checkpoints", type=Path, required=True, help="local rotation checkpoints"
        )
        command.add_argument(
            "--device", default="cpu", help="PyTorch device, e.g. cpu or cuda"
        )
    train.add_argument("--member", choices=("lama", "unet", "diffusion"), required=True)
    train.add_argument("--fold", type=int, choices=range(5), required=True)
    train.add_argument(
        "--initial", type=Path, required=True, help="external pretraining checkpoint"
    )
    train.add_argument(
        "--workers", type=int, default=4, help="workers for training data"
    )
    for command in (fit, export):
        command.add_argument("--output", type=Path, required=True)
    export.add_argument(
        "--fit", type=Path, required=True, help="fit.json from the fit command"
    )
    export.add_argument("--image", help="export just one original image ID")
    args = parser.parse_args()

    from . import data, workflow

    if args.action == "prepare":
        result = data.prepare(args.source, args.dataset, SEED)
    elif args.action == "train":
        result = workflow.train_member(
            args.source,
            args.dataset,
            args.checkpoints,
            args.member,
            args.fold,
            args.initial,
            args.device,
            args.workers,
        )
    elif args.action == "fit":
        result = workflow.fit(
            args.source, args.dataset, args.checkpoints, args.output, args.device
        )
    else:
        result = workflow.export(
            args.source,
            args.dataset,
            args.checkpoints,
            args.fit,
            args.output,
            args.device,
            args.image,
        )
    print(result)


if __name__ == "__main__":
    main()
