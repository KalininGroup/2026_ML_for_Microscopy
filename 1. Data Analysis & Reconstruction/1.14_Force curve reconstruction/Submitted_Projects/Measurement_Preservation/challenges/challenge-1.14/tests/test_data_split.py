import numpy as np

from force_recon.data import band_ranges, sample_chunk_ranges, split_train_validation


def test_band_ranges_cover_map_contiguously():
    for ny, nx in [(256, 256), (512, 512), (128, 256)]:
        bands = band_ranges(ny, nx, 4)
        assert len(bands) == 4
        assert bands[0][0] == 0 and bands[-1][1] == ny * nx
        for (a, b), (c, d) in zip(bands[:-1], bands[1:]):
            assert b == c and b > a
        sizes = [b - a for a, b in bands]
        assert max(sizes) - min(sizes) <= nx


def test_sample_chunk_ranges_deterministic_even_and_nonoverlapping():
    bands = band_ranges(256, 256, 4)
    train = bands[:3]
    chunks = sample_chunk_ranges(train, 144, 64)
    assert len(chunks) == 144
    assert all(hi - lo == 64 for lo, hi in chunks)
    # no overlaps and all inside training bands
    flat = []
    for lo, hi in chunks:
        assert any(a <= lo and hi <= b for a, b in train)
        flat.append(np.arange(lo, hi))
    all_idx = np.concatenate(flat)
    assert len(np.unique(all_idx)) == len(all_idx) == 144 * 64
    # deterministic
    assert chunks == sample_chunk_ranges(train, 144, 64)
    # spread across all three training bands
    for a, b in train:
        assert any(a <= lo and lo < b for lo, hi in chunks)


def test_split_train_validation_is_disjoint_and_sized():
    bands = band_ranges(256, 256, 4)
    chunks = sample_chunk_ranges(bands[:3], 144, 64)
    model_chunks, val_chunks = split_train_validation(chunks, 16)
    assert len(model_chunks) == 128 and len(val_chunks) == 16
    assert set(model_chunks).isdisjoint(set(val_chunks))
    assert set(model_chunks) | set(val_chunks) == set(chunks)
    # validation chunks spread across the sampled span
    idx = [chunks.index(c) for c in val_chunks]
    assert min(idx) < 20 and max(idx) > 120


def test_test_chunks_from_held_out_band_only():
    bands = band_ranges(256, 256, 4)
    hold = bands[3]
    chunks = sample_chunk_ranges([hold], 16, 64)
    assert len(chunks) == 16
    for lo, hi in chunks:
        assert hold[0] <= lo < hi <= hold[1]
