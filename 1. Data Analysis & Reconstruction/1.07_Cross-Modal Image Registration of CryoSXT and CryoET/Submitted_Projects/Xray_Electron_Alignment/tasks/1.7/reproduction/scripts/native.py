"""Decode one whole organizer ZIP member with system libdeflate, validating CRC and exact size."""
import ctypes as C
import ctypes.util
import struct
import zipfile
import numpy as np
from pathlib import Path
import os


def read_member(path, member):
    lib = C.CDLL(ctypes.util.find_library("deflate"))
    lib.libdeflate_alloc_decompressor.restype = C.c_void_p
    lib.libdeflate_deflate_decompress.argtypes = [
        C.c_void_p,
        C.c_void_p,
        C.c_size_t,
        C.c_void_p,
        C.c_size_t,
        C.POINTER(C.c_size_t),
    ]
    lib.libdeflate_free_decompressor.argtypes = [C.c_void_p]
    lib.libdeflate_crc32.argtypes = [C.c_uint32, C.c_void_p, C.c_size_t]
    lib.libdeflate_crc32.restype = C.c_uint32
    with zipfile.ZipFile(path) as z, open(path, "rb") as f:
        info = z.getinfo(member)
        assert info.compress_type == zipfile.ZIP_DEFLATED
        f.seek(info.header_offset + 26)
        n, e = struct.unpack("<HH", f.read(4))
        offset = info.header_offset + 30 + n + e
        # Bulk sequential IO allows readahead even with several archives in flight.
        f.seek(offset)
        compressed = f.read(info.compress_size)
        assert len(compressed) == info.compress_size
        raw = np.empty(info.file_size, np.uint8)
        d = lib.libdeflate_alloc_decompressor()
        if not d:
            raise MemoryError("libdeflate decoder")
        try:
            actual = C.c_size_t()
            result = lib.libdeflate_deflate_decompress(
                d, compressed, len(compressed), raw.ctypes.data, raw.size, C.byref(actual)
            )
            assert (
                result == 0
                and actual.value == raw.size
                and lib.libdeflate_crc32(0, raw.ctypes.data, raw.size) == info.CRC
            )
        finally:
            lib.libdeflate_free_decompressor(d)
    return raw


def save(path, array):
    tmp = Path(str(path) + ".new")
    with tmp.open("wb") as f:
        np.save(f, array)
    os.replace(tmp, path)


def prepare_case(args):
    a, m, case = args
    raw = read_member(a, m)
    nx, ny, nz, mode = struct.unpack_from("<4i", raw)
    assert mode == 2
    data = np.frombuffer(raw, "<f4", offset=1024 + struct.unpack_from("<i", raw, 92)[0]).reshape(
        nz, ny, nx
    )
    center = nz // 2
    save(Path("cache/native", case + ".npy"), data[center - 16 : center + 16])
    pooled = (
        data[: nz // 2 * 2]
        .reshape(nz // 2, 2, ny // 16, 16, nx // 16, 16)
        .mean(axis=(1, 3, 5), dtype=np.float64)
        .astype(np.float32)
    )
    assert np.isfinite(pooled).all()
    save(Path("cache/et", case + ".npy"), pooled)
    print(case, pooled.shape, "CRC OK", flush=True)


if __name__ == "__main__":
    import argparse, json
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--first", action="store_true")
    parser.add_argument("--force", action="store_true")
    a = parser.parse_args()
    arcs = {v["name"]: v["path"] for v in json.load(open("archives.json"))["archives"]}
    entries = json.load(open("data/geometry.json"))["entries"]
    work = {}
    first = ["Position_016_2", "Position_018", "Position_032"]
    for e in entries:
        case = e["case"]
        if a.first and case not in first:
            continue
        if (
            a.force
            or not Path("cache/native", case + ".npy").exists()
            or not Path("cache/et", case + ".npy").exists()
        ):
            work.setdefault(case, (arcs[e["archive"]], e["member"], case))
    ordered = sorted(work.values(), key=lambda x: x[2] not in first)
    with ProcessPoolExecutor(a.jobs) as pool:
        list(pool.map(prepare_case, ordered))
