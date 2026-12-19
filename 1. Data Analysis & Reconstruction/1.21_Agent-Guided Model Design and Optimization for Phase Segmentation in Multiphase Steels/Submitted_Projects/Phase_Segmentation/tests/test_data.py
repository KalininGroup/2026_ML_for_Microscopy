import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

from mh3.data import load_pair, load_split

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts", "standin_data"))
from prepare_data import OVERLAP_PAIRS, make_split  # noqa: E402


def test_load_pair_reads_the_t1_layout(tiny_data, monkeypatch):
    monkeypatch.setenv("MH3_DATA", tiny_data["root"])
    image, mask = load_pair("0")
    assert image.dtype == mask.dtype == np.uint8 and image.shape == mask.shape
    assert set(np.unique(mask)) <= {0, 1, 255}


def test_load_pair_rejects_unknown_labels(tiny_data, monkeypatch):
    monkeypatch.setenv("MH3_DATA", tiny_data["root"])
    path = os.path.join(tiny_data["root"], "processed", "masks", "0.png")
    Image.fromarray(np.full((256, 256), 2, np.uint8)).save(path)
    with pytest.raises(ValueError, match="outside"):
        load_pair("0")


def test_load_split_rejects_an_id_in_two_splits(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train": ["1", "2"], "val": ["2"], "test": ["3"]}))
    with pytest.raises(ValueError, match="id 2"):
        load_split(path)


def test_split_v2_is_the_committed_split_without_leaks():
    split = load_split(os.path.join(REPO, "data", "splits", "split_v2.json"))
    assert {k: len(v) for k, v in split.items()} == {"train": 143, "val": 20, "test": 7}
    assert split["test"] == [str(i) for i in range(164, 171)]
    where = {sid: name for name, ids in split.items() for sid in ids}
    for a, b in OVERLAP_PAIRS:
        assert where[a] == where[b], (a, b)
    # the script reproduces the committed file
    fresh = make_split([str(i) for i in range(171)], seed=0)
    assert all(fresh[k] == split[k] for k in split)
