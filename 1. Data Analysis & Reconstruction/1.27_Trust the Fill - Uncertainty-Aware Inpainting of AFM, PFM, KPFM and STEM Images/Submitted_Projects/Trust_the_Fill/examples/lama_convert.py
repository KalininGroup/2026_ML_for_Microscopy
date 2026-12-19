"""Extract the big-lama generator weights into a pure tensor file.

    python -m examples.lama_convert --checkpoint <folder>/big-lama/models/best.ckpt \
        --output runs/weights/big-lama-generator.pt

Source: big-lama.zip from https://huggingface.co/smartywu/big-lama (Apache 2.0). The checkpoint
is checked against its published SHA-256 before it is opened and then read with torch's
weights_only unpickler. Its foreign classes (Lightning callback state and omegaconf
hyperparameters) are mapped to an inert placeholder, so no foreign code is imported or run.
Only the generator tensors are kept; they must load into FFCResNetGenerator with strict=True.
Every later step loads only the output file.
"""

import argparse
import json
from pathlib import Path

import torch

from examples.lama_ffc import BIG_LAMA, FFCResNetGenerator
from examples.pretrain_common import file_digest

CHECKPOINT_SHA256_PREFIX = "fccb7adffd53"
FOREIGN_GLOBALS = (
    "omegaconf.base.ContainerMetadata",
    "omegaconf.base.Metadata",
    "omegaconf.dictconfig.DictConfig",
    "omegaconf.listconfig.ListConfig",
    "omegaconf.nodes.AnyNode",
    "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
    "typing.Any",
)


class Placeholder:
    """Inert stand-in for a foreign class: stores its arguments and state, runs nothing."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        """Store the constructor arguments.

        Args:
            args: positional arguments from the pickle.
            kwargs: keyword arguments from the pickle.
        """
        self.args, self.kwargs = args, kwargs

    def __setstate__(self, state: object) -> None:
        """Store the pickled state.

        Args:
            state: state from the pickle.
        """
        self.state = state


def plain_dict(*args: object) -> dict:
    """Stand-in for collections.defaultdict: the weights_only unpickler fills only plain dicts.

    Args:
        args: the default factory, ignored.

    Returns:
        Empty dict.
    """
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint_sha256 = file_digest(args.checkpoint)
    if not checkpoint_sha256.startswith(CHECKPOINT_SHA256_PREFIX):
        raise ValueError(f"{args.checkpoint}: SHA-256 {checkpoint_sha256} does not start with {CHECKPOINT_SHA256_PREFIX}")
    # dict, list and int appear under their Python 2 names (__builtin__) and are plain builtins.
    substitutes = [dict, list, int, (plain_dict, "collections.defaultdict")]
    with torch.serialization.safe_globals([*substitutes, *((Placeholder, name) for name in FOREIGN_GLOBALS)]):
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    generator_state = {
        key.removeprefix("generator."): value
        for key, value in state["state_dict"].items()
        if key.startswith("generator.")
    }
    FFCResNetGenerator(**BIG_LAMA).load_state_dict(generator_state, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(generator_state, args.output)
    # Reload the pure tensor file alone, as every later step does.
    FFCResNetGenerator(**BIG_LAMA).load_state_dict(torch.load(args.output, map_location="cpu", weights_only=True), strict=True)
    print(json.dumps({
        "checkpoint_sha256": checkpoint_sha256,
        "output": str(args.output),
        "output_sha256": file_digest(args.output),
        "tensors": len(generator_state),
        "parameters": sum(value.numel() for key, value in generator_state.items() if "running" not in key and "num_batches" not in key),
    }, indent=1))


if __name__ == "__main__":
    main()
