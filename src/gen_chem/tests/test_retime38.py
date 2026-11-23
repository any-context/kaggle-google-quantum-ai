"""Tests for gen_chem.retime38 (maoxin 3|8 kept loaders -> Eq. 72 compliant loaders under the 128-qubit cap).
Run: .venv/bin/python src/gen_chem/tests/test_retime38.py   (about 10 s; needs build/sub/P32 and build/sub/P32X)"""
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from gen_chem import dewire as dw  # noqa: E402
from gen_chem import retime38 as rt  # noqa: E402
from gen_chem import xor_family as xf  # noqa: E402

km = dw._kickmix()
P32 = ROOT / "build" / "sub" / "P32" / "pf" / "dfthcsos"
P32X = ROOT / "build" / "sub" / "P32X" / "pf" / "dfthcsos"


def test_geometry():
    """split / h2tt / l2tt round trip on random pure 3|8 functions; mixed functions are flagged."""
    rng = random.Random(5)
    for _ in range(20):
        H = rng.getrandbits(rt.NH)
        y = rng.getrandbits(8) & 0xFE          # y(0) = 0
        t = rt.h2tt(H) ^ rt.l2tt(y)
        y2, H2, pure = rt.split(t)
        assert pure and y2 == y and H2 == H
    mixed = rt.h2tt(rng.getrandbits(rt.NH)) & rt.l2tt(0xAA)
    assert not rt.split(mixed)[2] or mixed == 0


def test_elim_linear():
    """the canonical residual is linear (it is used as the quotient map)."""
    rng = random.Random(7)
    e = rt.Elim()
    for _ in range(40):
        e.add(rng.getrandbits(153))
    for _ in range(50):
        a, b = rng.getrandbits(153), rng.getrandbits(153)
        assert e.reduce(a)[0] ^ e.reduce(b)[0] == e.reduce(a ^ b)[0]


def test_retime_k1():
    """P32 maoxin k1 (240, reads 3 wires) -> 246 CCX, 128 qubits, z-linear proof + exact delta on every address."""
    words = np.load(P32X / "submission.npz")["angle_words"]
    c = km.Circuit.from_file(str(P32 / "angle_k_1.kmb"))
    text, info = rt.retime(c, words, 1, log=lambda *a: None)
    circ = km.Circuit(text)
    assert circ.num_qubits <= 128
    assert int(circ.operation_statistics().num_toffoli_like) == info["toffoli"] == 246
    assert xf.z_linear_proof(circ)["proven"]
    d = xf.loads_delta(circ, words.astype(np.int64), 1)
    assert d["ok"], d


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(name, "ok")
