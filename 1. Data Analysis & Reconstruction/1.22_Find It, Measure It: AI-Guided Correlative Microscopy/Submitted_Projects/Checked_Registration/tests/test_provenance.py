import json

import pytest

from corrscope import provenance

pytestmark = pytest.mark.smoke


def test_collect_is_json_and_records_the_seed(tmp_path):
    meta = provenance.collect({"a": 1}, seed=5, upstream={"nowhere": tmp_path})
    json.dumps(meta)
    assert meta["seed"] == 5 and meta["config"] == {"a": 1}
    assert meta["upstream"]["nowhere"] == "unknown"  # not a git checkout


def test_missing_checkout_is_unknown(tmp_path):
    assert provenance.git_sha(tmp_path / "not_there") == "unknown"
