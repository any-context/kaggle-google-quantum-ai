"""Tests for gen_chem.cap_table (table-side pricing of Eq. 72 loader levers).
Run: .venv/bin/python src/gen_chem/tests/test_cap_table.py   (about 10 s)"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "verifiers"))

from gen_chem import cap_table as ct  # noqa: E402
from gen_chem import free_cells as fc  # noqa: E402

P32X = ROOT / "build" / "sub" / "P32X" / "pf" / "dfthcsos"
A = 1219


def _npz():
    return np.load(P32X / "submission.npz")


def test_wsep_recovers_planted_noise():
    rng = np.random.default_rng(1)
    a = np.arange(A)
    r, s = rng.integers(0, 2, 16), rng.integers(0, 2, 77)
    f = r[a & 15] ^ s[a >> 4]
    noise = rng.choice(A, 25, replace=False)
    g = f.copy()
    g[noise] ^= 1
    c, fl = ct.wsep(g, np.ones(A))
    assert c <= 25 and int(fl.sum()) == c
    h = g ^ fl
    assert ct.is_separable(h) and ct.wsep(h, np.ones(A))[0] == 0
    assert ct.is_separable(f) and not ct.is_separable(g)
    # free cells cost nothing
    w = np.ones(A)
    w[noise] = 0
    assert ct.wsep(g, w)[0] == 0


def test_pm1_move_keeps_wire():
    x = lambda v: ((v >> 5) ^ (v >> 6)) & 1
    for w in range(128):
        v = ct.pm1_move(w)
        assert abs(v - w) == 1 and x(v) == x(w) and (v >> 1) == (w >> 1)


def test_p32x_classes_and_closures():
    z = _npz()
    W = z["angle_words"].astype(np.int64)
    E = z["tree_edges"]
    classes, groups = ct.bit0_classes(W)
    assert len(classes) == 25
    assert groups == [[0], [1, 2, 3, 4], [5, 6], [7, 8, 9, 10], [11, 12, 13, 14]]
    bp, rk = ct.boundary_perms(W, groups)
    assert rk == 25 and all(ident == 5 and best == 5 for _, ident, best in bp)
    assert ct.swap_classes(W, groups) == [(1, A)]
    dead = fc.dead_cells(W, E)
    for k in (1, 5, 7, 11):
        assert len(fc.separable_relations(W, k, free=dead)) == 5


def test_merge_makes_class():
    z = _npz()
    W = z["angle_words"].astype(np.int64)
    E = z["tree_edges"]
    _, groups = ct.bit0_classes(W)
    W2, n = ct.merge_table(W, E, groups, 2, 1, positions=[0])
    assert n > 300
    for b in (5, 6):
        assert ct.is_separable((W2[:, 5 * b] & 1) ^ (W2[:, 5] & 1))
    # only bit-0 moves at the merged columns; wires kept everywhere
    ch = np.nonzero((W2 != W).any(0))[0].tolist()
    assert ch == [25, 30]
    x = lambda v: ((v >> 5) ^ (v >> 6)) & 1
    assert np.array_equal(x(W2), x(W))
    assert len(fc.separable_relations(W2, 5)) == 6        # slot 5 gains the position-0 bit-0 relation
    assert len(fc.separable_relations(W2, 6)) == 11       # slot 6 keeps its relations


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
