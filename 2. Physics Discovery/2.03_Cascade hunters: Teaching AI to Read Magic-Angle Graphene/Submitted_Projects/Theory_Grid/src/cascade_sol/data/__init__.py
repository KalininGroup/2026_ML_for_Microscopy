import os
from functools import partial
from pathlib import Path

from cascade_hunters.io import REPO
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

DATASET_REVISION = "1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc"
CACHE = Path.home() / ".cache" / "cascade-sol"


def _dataset_folder() -> str:
    download = partial(snapshot_download, REPO, repo_type="dataset", revision=DATASET_REVISION)
    try:
        return download(local_files_only=True)
    except LocalEntryNotFoundError:
        return download()


if "CASCADE_HUNTERS_DATA" not in os.environ:
    os.environ["CASCADE_HUNTERS_DATA"] = _dataset_folder()
