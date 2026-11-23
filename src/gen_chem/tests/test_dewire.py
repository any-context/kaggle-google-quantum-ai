"""Tests for gen_chem.dewire (chain loader -> Eq. 72 XOR oracle).
Run: .venv/bin/python src/gen_chem/tests/test_dewire.py   (about 30 s; needs build/sub/P32 and build/gen/gen-chem-dziy)"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from gen_chem import dewire as dw  # noqa: E402

km = dw._kickmix()
P32 = ROOT / "build" / "sub" / "P32" / "pf" / "dfthcsos"
DZ = ROOT / "build" / "gen" / "gen-chem-dziy" / "pf_dziy" / "dfthcsos"   # dziy route on the P31 (= P32) words


def _words():
    return np.load(P32 / "submission.npz")["angle_words"]


def _static_z_free(text):
    """every CCX / CZ / Z control and every HMR target carries no z; every word bit ends as its own z bit."""
    L = {dw.NSEL + o: 1 << o for o in range(dw.NOUT)}
    for line in text.splitlines():
        w = line.split()
        qs = [int(t[1:]) for t in w[1:] if t.startswith("q")]
        if w[0] == "CX":
            L[qs[1]] = L.get(qs[1], 0) ^ L.get(qs[0], 0)
        elif w[0] == "CCX":
            assert not L.get(qs[0], 0) and not L.get(qs[1], 0), line
        elif w[0] in ("CZ", "Z", "HMR"):
            assert not any(L.get(q, 0) for q in qs), line
    for q, v in L.items():
        if dw.NSEL <= q < dw.NSEL + dw.NOUT:
            assert v == 1 << (q - dw.NSEL), q
        else:
            assert v == 0, q


def _simulate(text, words, k, seed=3, shots=2):
    """all 1219 addresses x shots, random z: words must end as z ^ delta[k], workspace clean, no phase."""
    circ = km.Circuit(text)
    n = dw.NA
    rng = np.random.default_rng(seed)
    z = rng.integers(0, 1 << dw.BROT, size=(n * shots, dw.J), dtype=np.int64)
    W = words.astype(np.int64)
    delta = W[:, dw.J * k:dw.J * k + dw.J] ^ (W[:, dw.J * k - dw.J:dw.J * k] if k else 0)
    sim = km.Simulator(batch_size=n * shots, debug_print=False, seed=seed)
    sim.use_same_registers_as(circ)
    addr = np.tile(np.arange(n), shots)
    bits = lambda v, m: ((v[None, :] >> np.arange(m)[:, None]) & 1).astype(bool)
    sim.write_across_shots(km.array([km.q(i) for i in range(dw.NSEL)]), bits(addr, dw.NSEL))
    for j in range(dw.J):
        reg = km.array([km.q(dw.NSEL + dw.BROT * j + b) for b in range(dw.BROT)])
        sim.write_across_shots(reg, bits(z[:, j], dw.BROT))
    sim.do(circ)
    place = 1 << np.arange(dw.BROT)
    for j in range(dw.J):
        reg = km.array([km.q(dw.NSEL + dw.BROT * j + b) for b in range(dw.BROT)])
        got = place @ sim.read_across_shots(reg).astype(np.int64)
        assert np.array_equal(got, z[:, j] ^ np.tile(delta[:, j], shots)), (k, j)
    work = [km.q(i) for i in range(dw.NSEL + dw.NOUT, circ.num_qubits)]
    assert not np.any(sim.read_across_shots(km.array(work)))
    assert not np.any(np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool))


def test_p32_census():
    """P32 (maoxin) wired loader: z only through the 5 wires; the dewired plan needs 87 caches > 82 (over the cap)."""
    c = km.Circuit.from_file(str(P32 / "angle_k_8.kmb"))
    plan = dw.decompile(c, _words(), 8)
    assert plan.stats["src_toffoli"] == 211 and plan.stats["ands"] == 216 and plan.stats["caches"] == 87
    try:
        dw.emit(plan)
    except RuntimeError as e:
        assert "qubit cap" in str(e)
    else:
        raise AssertionError("P32 k8 should not fit in 128 qubits")


def test_dziy_k8_dewired():
    words = _words()
    text, plan = dw.dewire_loader(km.Circuit.from_file(str(DZ / "angle_k_8.kmb")), words, 8)
    assert plan.stats["toffoli"] == 224 and plan.stats["qubits"] <= dw.QCAP, plan.stats
    _static_z_free(text)
    _simulate(text, words, 8)


def test_k0_proven_copy_and_k0table():
    words = _words()
    c = km.Circuit.from_file(str(P32 / "angle_k_0.kmb"))
    _static_z_free(str(c))
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "t.npz"
        dw.k0table(P32 / "submission.npz", 5, out)
        w = np.load(out)["angle_words"]
        assert np.array_equal(w[:, :5], words[:, 25:30] ^ words[:, 20:25])
        assert np.array_equal(w[:, 5:], words[:, 5:])


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
