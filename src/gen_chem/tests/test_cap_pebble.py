"""Tests for gen_chem.cap_pebble (wire absorption: chain loader -> 128-qubit Eq. 72 XOR oracle).
Run: .venv/bin/python src/gen_chem/tests/test_cap_pebble.py   (about 30 s; needs build/sub/P32 and build/sub/P32X)"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from gen_chem import cap_pebble as cp  # noqa: E402
from gen_chem import xor_family as xf  # noqa: E402

km = cp._kickmix()
P32 = ROOT / "build" / "sub" / "P32" / "pf" / "dfthcsos"
P32X = ROOT / "build" / "sub" / "P32X" / "pf" / "dfthcsos"
A = np.arange(1 << cp.NSEL)


def _val(p):
    """truth table of a selection polynomial on all 2^11 inputs."""
    v = np.zeros(len(A), np.int64)
    if p & 1:
        v ^= 1
    for i in cp.lin_vars(p):
        v ^= (A >> i) & 1
    for i, j in cp.quad_terms(p):
        v ^= ((A >> i) & 1) & ((A >> j) & 1)
    return v


def test_dickson():
    rng = np.random.default_rng(7)
    for _ in range(200):
        p = int(rng.integers(0, 1 << 62)) & ((1 << (1 + cp.NSEL + 55)) - 1)
        pairs, res = cp.dickson(p)
        v = _val(res)
        for u, w in pairs:
            v ^= _val(u) & _val(w)
        assert np.array_equal(v, _val(p))
        assert len(pairs) <= cp.NSEL // 2
    assert cp.mc(1 << cp.QI[0][1]) == 1                       # x0 x1
    assert cp.mc((1 << cp.QI[0][1]) ^ (1 << cp.QI[2][3])) == 2  # x0 x1 + x2 x3
    assert cp.mc((1 << cp.QI[0][1]) ^ (1 << cp.QI[0][2])) == 1  # x0 (x1 + x2)


def test_carriers_on_permuted_selection():
    """forms are built from the selection qubits' current affine contents (here an invertible CX image)."""
    selc = list(cp.SEL_PRISTINE)
    selc[3] ^= selc[5]          # q3 holds x3 + x5
    selc[0] ^= selc[1] ^ 1      # q0 holds x0 + x1 + 1
    p = (1 << cp.QI[0][3]) ^ (1 << (1 + 4)) ^ 1     # x0 x3 + x4 + 1
    ops = cp._compute_ops(p, 50, selc)
    S = np.zeros((51, len(A)), np.int64)
    for i in range(cp.NSEL):
        S[i] = _val(selc[i])
    for o in ops:
        if o.name == "CX":
            S[o.qs[1]] ^= S[o.qs[0]]
        elif o.name == "CCX":
            S[o.qs[2]] ^= S[o.qs[0]] & S[o.qs[1]]
        elif o.name == "X":
            S[o.qs[0]] ^= 1
    assert np.array_equal(S[50], _val(p))
    for i in range(cp.NSEL):
        assert np.array_equal(S[i], _val(selc[i]))


def test_rewire_exact():
    """P32 k1 with the 3 wires on their own qubits (131 qubits): z-linear and loads delta_1."""
    words = np.load(P32 / "submission.npz")["angle_words"]
    c = km.Circuit.from_file(str(P32 / "angle_k_1.kmb"))
    ops, nv, polys = cp.rewire(cp.parse(c), c.num_qubits, words, 1)
    assert nv == 131 and len(polys) == 3 and all(cp.mc(p) == 1 for p in polys.values())
    c2 = km.Circuit("\n".join(o.text() for o in ops) + "\n")
    assert c2.operation_statistics().num_toffoli_like == 243
    assert xf.z_linear_proof(c2)["proven"]


def test_absorb_k1():
    """P32 k1 absorbed: 128 qubits, compliant (static proof + delta at z = 0 incl. phase), below the P32X slot."""
    words = np.load(P32X / "submission.npz")["angle_words"]
    c = km.Circuit.from_file(str(P32 / "angle_k_1.kmb"))
    out, info = cp.cap_loader(c, words, 1, log=lambda *a: None)
    assert out.num_qubits <= 128
    rec_t = out.operation_statistics().num_toffoli_like
    assert rec_t == info["toffoli"] and rec_t <= 258, info
    assert xf.z_linear_proof(out)["proven"]
    d = xf.loads_delta(out, words, 1, shots=3, seed=5)
    assert d["ok"], d
    p32x = km.Circuit.from_file(str(P32X / "angle_k_1.kmb")).operation_statistics().num_toffoli_like
    assert rec_t < p32x


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name, flush=True)
