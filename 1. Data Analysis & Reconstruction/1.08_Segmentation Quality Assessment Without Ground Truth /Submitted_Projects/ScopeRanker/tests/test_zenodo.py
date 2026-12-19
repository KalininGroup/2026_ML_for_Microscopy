import hashlib, pytest, numpy as np, tifffile
from src.data_loader import parse_files, download_file, summarise_tree
from src.data_loader.zenodo import _safe_target


def test_parse_legacy_and_new_formats():
    legacy = {"files": [{"key": "a.zip", "size": 5, "checksum": "md5:x", "links": {"self": "https://z/a"}}]}
    new = {"files": {"entries": {"b.tif": {"key": "b.tif", "size": 7, "links": {"content": "https://z/b"}}}}}
    assert parse_files(legacy, 1)[0]["url"] == "https://z/a"
    assert parse_files(new, 1)[0]["key"] == "b.tif"
    assert "api/records/9/files/c.tif/content" in parse_files({"files": [{"key": "c.tif", "size": 1}]}, 9)[0]["url"]


def test_download_with_checksum_and_bad_checksum(tmp_path):
    src = tmp_path / "src.bin"; src.write_bytes(b"hello world" * 1000)
    md5 = hashlib.md5(src.read_bytes()).hexdigest()
    item = {"key": "sub/f.bin", "size": src.stat().st_size, "checksum": f"md5:{md5}", "url": src.as_uri()}
    p = download_file(item, tmp_path / "dl")
    assert p.read_bytes() == src.read_bytes()
    bad = {**item, "key": "g.bin", "checksum": "md5:" + "0" * 32}
    with pytest.raises(IOError):
        download_file(bad, tmp_path / "dl")
    assert not (tmp_path / "dl" / "g.bin").exists()


def test_path_traversal_blocked(tmp_path):
    with pytest.raises(ValueError):
        _safe_target(tmp_path, "../evil.txt")


def test_inspect_tree(tmp_path):
    tifffile.imwrite(tmp_path / "a.tif", np.zeros((4, 5), np.uint8))
    (tmp_path / "key.csv").write_text("a,b\n1,2\n")
    s = summarise_tree(tmp_path)
    assert "shape=(4, 5)" in s and "key.csv" in s
