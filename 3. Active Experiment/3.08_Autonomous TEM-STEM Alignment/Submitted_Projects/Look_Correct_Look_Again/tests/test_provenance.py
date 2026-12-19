import json

import pytest

from tem_align import provenance

pytestmark = pytest.mark.smoke


def test_collect_is_json_and_records_the_seed(tmp_path):
    meta = provenance.collect({"a": 1}, seed=5, upstream={"nowhere": tmp_path})
    json.dumps(meta)
    assert meta["seed"] == 5 and meta["config"] == {"a": 1}
    assert meta["upstream"]["nowhere"] == "unknown"  # not a git checkout
