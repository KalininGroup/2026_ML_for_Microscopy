"""Command line interface: ``temalign info | evaluate``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import typer

from tem_align import config as config_module
from tem_align import datagen as datagen_module
from tem_align import provenance, simulator

app = typer.Typer(add_completion=False, help=__doc__)
CONFIG_OPTION = typer.Option(None, "--config", "-c", help="YAML config (default config/default.yaml)")


@app.command()
def info(config: Path | None = CONFIG_OPTION) -> None:
    """Show the resolved config, the upstream commits and the Node.js binary in use."""
    cfg = config_module.load(config)
    upstream = {"TEM-view": cfg.path("temview_root"), "kit": cfg.path("kit_root")}
    meta = provenance.collect(cfg.as_dict(), upstream=upstream)
    meta["node"] = str(simulator.find_node())
    typer.echo(json.dumps(meta, indent=1))


@app.command()
def evaluate(
    submission: Path = typer.Argument(..., help="File with align(tem, task)"),
    seeds: str | None = typer.Option(None, help="e.g. 1-10 (default: dev_seeds of the config)"),
    task: list[str] | None = typer.Option(None, help="tem-focus-stig and/or corrector-ronch"),
    out: Path = typer.Option(Path("outputs/eval/results.json"), help="Result file"),
    config: Path | None = CONFIG_OPTION,
) -> None:
    """Score a submission with the kit's own evaluate.py and add a provenance sidecar."""
    cfg = config_module.load(config)
    simulator.kit(cfg)  # sets TEMVIEW_ROOT and puts Node.js 20+ on PATH for the child process
    scorer = cfg.path("kit_root") / "challenges" / "02-auto-alignment" / "evaluate.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(scorer), str(submission.resolve()), "--out", str(out.resolve())]
    command += ["--seeds", seeds or cfg.dev_seeds]
    for name in task or []:
        command += ["--task", name]
    subprocess.run(command, check=True)
    upstream = {"TEM-view": cfg.path("temview_root"), "kit": cfg.path("kit_root")}
    meta = provenance.collect(cfg.as_dict(), upstream=upstream)
    meta["command"] = command
    out.with_suffix(".provenance.json").write_text(json.dumps(meta, indent=1))


@app.command()
def datagen(
    out: Path = typer.Argument(..., help="Folder for the shards (git-ignored, e.g. outputs/data/v1)"),
    shards: int = typer.Option(4, help="Number of files"),
    samples: int = typer.Option(250, help="Samples per file"),
    workers: int = typer.Option(4, help="Parallel simulators (one CPU core each)"),
    seed_start: int = typer.Option(100_000, help="First challenge seed; never a dev or hold-out seed"),
    config: Path | None = CONFIG_OPTION,
) -> None:
    """Generate labelled Ronchigram stacks with the simulator (uses reveal(); training data only)."""
    cfg = config_module.load(config)
    dg = datagen_module.DatagenConfig(seed_start=seed_start, samples=samples)
    done = datagen_module.generate_shards(cfg, dg, out, shards, workers)
    typer.echo(f"{sum(n for _, n, _ in done)} new samples in {out}")


@app.command()
def train(
    data: Path = typer.Argument(..., help="Folder with shard_*.npz from `temalign datagen`"),
    out: Path = typer.Argument(..., help="Run folder (git-ignored, e.g. runs/v1)"),
    epochs: int = typer.Option(60),
    batch_size: int = typer.Option(256),
    lr: float = typer.Option(1e-3),
    width: int = typer.Option(32),
    val_shards: int = typer.Option(2, help="Last shards held out for validation"),
    seed: int = typer.Option(0),
    frames: str | None = typer.Option(None, help="Indices of the defocus offsets to use, e.g. 0,1,2 (default all)"),
    device: str = typer.Option("cuda"),
    config: Path | None = CONFIG_OPTION,
) -> None:
    """Train the aberration estimator and report what one correction would leave (needs torch)."""
    from tem_align import train as train_module

    cfg = config_module.load(config)
    tc = train_module.TrainConfig(epochs=epochs, batch_size=batch_size, lr=lr, width=width, seed=seed, val_shards=val_shards,
                                  frames=tuple(int(i) for i in frames.split(",")) if frames else None)
    result = train_module.train(cfg, tc, data, out, device)
    typer.echo(json.dumps(result["one_step"], indent=1))


@app.command()
def closedloop(
    checkpoint: Path = typer.Argument(..., help="model.pt from `temalign train`"),
    seeds: str | None = typer.Option(None, help="e.g. 1-10 (default: dev_seeds of the config)"),
    out: Path = typer.Option(Path("outputs/eval/closedloop.json")),
    gain: float = typer.Option(1.0),
    stop_error: float = typer.Option(0.3),
    max_rounds: int = typer.Option(30),
    device: str = typer.Option("cpu"),
    config: Path | None = CONFIG_OPTION,
) -> None:
    """Run the corrector loop on challenge seeds through the restricted microscope and score it."""
    from tem_align import closedloop as closedloop_module
    from tem_align import controller

    cfg = config_module.load(config)
    offsets = controller.checkpoint_offsets(str(checkpoint)) or controller.LoopConfig().offsets_nm
    loop = controller.LoopConfig(offsets_nm=offsets, gain=gain, stop_error=stop_error, max_rounds=max_rounds,
                                 wavelength_pm=cfg.wavelength_pm, cone_mrad=cfg.score_cone_mrad)
    estimator = controller.torch_estimator(str(checkpoint), device)
    closedloop_module.run(cfg, estimator, seeds or cfg.dev_seeds, loop, out)


@app.command("bin-data")
def bin_data(
    source: Path = typer.Argument(..., help="Data set folder from `temalign datagen`"),
    target: Path = typer.Argument(..., help="Folder for the binned copy"),
    factor: int = typer.Option(2, help="Average factor x factor pixel blocks"),
    workers: int = typer.Option(16),
) -> None:
    """Write a smaller copy of a data set with binned frames (for GPUs with little memory)."""
    done = datagen_module.bin_shards(source, target, factor, workers)
    typer.echo(f"{done} shards binned by {factor} into {target}")


if __name__ == "__main__":
    app()
