"""tests for gen_chem.plant38 (planted column relations for the 3|8 loaders). ~1 min.

    .venv/bin/python src/gen_chem/tests/test_plant38.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

from gen_chem import free_cells as fc  # noqa: E402
from gen_chem import plant38 as p38  # noqa: E402

NPZ = ROOT / "build" / "sub" / "P32X" / "pf" / "dfthcsos" / "submission.npz"


def _table():
    d = dict(np.load(NPZ))
    words = np.asarray(d["angle_words"], dtype=np.int64)
    return d, words, fc.dead_cells(words, d["tree_edges"])


def test_moments_vanish_on_flats():
    """the sum of the 36 moment bits over an affine 3-flat of hp values is zero (degree < 3)."""
    for base, a, b, c in ((5, 1, 2, 4), (17, 3, 12, 64), (96, 7, 24, 33)):
        x = 0
        for m in range(8):
            hp = base ^ (a if m & 1 else 0) ^ (b if m & 2 else 0) ^ (c if m & 4 else 0)
            x ^= p38.moments(hp)
        assert x == 0


def test_base_table_counts():
    d, words, dead = _table()
    F = p38.mixed_columns(p38.delta_ints(words, 14))
    assert p38.col_rank(F) == 151
    assert p38.est_creations(F) == 144
    K = p38.out_kernel(p38.delta_ints(words, 14))
    assert len(K) == 10                       # bit 0 and bit5 ^ bit6 of every word


def test_dead_cell_planting_k14():
    """batch 14 is seen by loader 14 only: its dead cells give relations, nothing else changes."""
    d, words, dead = _table()
    res = p38.plant_slot(words, dead, 14, [14], log=lambda *a: None, grid=[(1, "poor", None)])
    w2, info = res
    assert info["relations"] >= 6, info
    assert info["est_creations"] == 144 - info["relations"]
    assert np.array_equal(fc.dead_cells(w2, d["tree_edges"]), dead)
    assert np.array_equal(w2[~dead], words[~dead])                      # only dead cells moved
    assert np.array_equal(w2[:, :70], words[:, :70])                    # only batch 14
    assert len(p38.out_kernel(p38.delta_ints(w2, 14))) == 10


def test_gauge_is_exact_and_keeps_relations():
    """column gauge vectors: the decoded unit vectors keep their direction and every output relation survives."""
    sys.path.insert(0, str(ROOT / "data" / "verifiers"))
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    d, words, dead = _table()
    edges = d["tree_edges"]
    res = p38.plant_slot(words, dead, 3, [3], tree_edges=edges, gauge_from=3, log=lambda *a: None,
                         grid=[(6, "poor", None)])
    w2, info = res
    assert info["ngauge"] > 100 and info["relations"] >= 6, info
    assert np.array_equal(w2[:, :15], words[:, :15])                    # batches 0..2 untouched
    u1 = reconstruct_u_vectors(words / 64.0, edges)
    u2 = reconstruct_u_vectors(w2 / 64.0, edges)
    sign = np.sign(np.sum(u1 * u2, axis=1, keepdims=True))
    assert np.max(np.abs(u1 - sign * u2)) < 1e-12
    for kk in range(1, 15):
        assert len(p38.out_kernel(p38.delta_ints(w2, kk))) == len(p38.out_kernel(p38.delta_ints(words, kk)))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
