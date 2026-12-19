# Notebooks

`mh3_colab.ipynb` is committed with its outputs cleared. When it runs in Colab, its saved outputs hold the worker token and the tunnel address, so that copy must never be committed.

Run this once on your own clone so git ignores your local changes to the notebook:

    git update-index --skip-worktree notebooks/mh3_colab.ipynb

To change the committed notebook on purpose, undo it first, clear all outputs, commit, then run the command above again:

    git update-index --no-skip-worktree notebooks/mh3_colab.ipynb

If `git pull` stops on this file ("Your local changes ... would be overwritten"), never commit to get past it. Move your Colab copy out of the repo, run the `--no-skip-worktree` command, then `git checkout -- notebooks/mh3_colab.ipynb`, pull, and set skip-worktree again.

`tests/test_repo_hygiene.py` fails if the committed or staged notebook has outputs, a token value or a `trycloudflare.com` address.
