"""mace_run_train with the one torch function mace-torch 0.3.16 needs and the Curta module (torch 2.1.2) lacks
(copy of the SAC wrapper ml/al/mace_train.py). Same arguments as mace_run_train (curta/ft_train.sbatch)."""
import torch

if not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = torch._dynamo.is_compiling

from mace.cli.run_train import main  # noqa: E402

main()
