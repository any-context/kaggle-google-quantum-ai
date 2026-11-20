"""Tests for the own loader compiler. Run: .venv/bin/python src/gen_chem/tests/test_loader_compile.py"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "verifiers"))

import kickmix as km  # noqa: E402
from gen_chem import gf2  # noqa: E402
from gen_chem.loader_compile import LoaderCompiler, compile_best  # noqa: E402
from dfthcsos.scoreinfra.circuits import load_circuits, recover_words_from_circuits  # noqa: E402

P30 = ROOT / "build" / "sub" / "P30" / "pf" / "dfthcsos"


def _words():
    return np.asarray(np.load(P30 / "submission.npz")["angle_words"], dtype=np.int64)


def _family_with(ks_txt):
    """P30 loaders with loader k replaced by our text circuit; returns the official word recovery."""
    d = Path(tempfile.mkdtemp())
    try:
        for k in range(15):
            if k in ks_txt:
                km.Circuit(ks_txt[k]).to_file(str(d / f"angle_k_{k}.kmb"), format="kmb")
            else:
                shutil.copy(P30 / f"angle_k_{k}.kmb", d / f"angle_k_{k}.kmb")
        c = load_circuits(d)
        return recover_words_from_circuits(c, num_vectors=1219, num_angles=75, seed=7), c
    finally:
        shutil.rmtree(d)


def test_gf2():
    e = gf2.Echelon()
    assert e.add(0b1010) and e.add(0b0110) and not e.add(0b1100)
    assert e.express(0b1100) == 0b11
    assert e.residue(0b1100) == 0
    ns = gf2.nullspace([0b011, 0b110], 3)
    assert ns == [0b111]
    assert sorted(gf2.intersect([0b011, 0b100], [0b111, 0b001], 3)) in ([0b111], [0b011 ^ 0b100])


def test_slices_k8_official():
    """slice plan of k8: official simulator (64 shots, forward + reverse, phase) loads the P30 words."""
    W = _words()
    txt, st = LoaderCompiler(W, 8, seed=0).compile(block_sizes=(1,) * 15)
    (words, layout, tof), circ = _family_with({8: txt})
    assert np.array_equal(words, W)
    assert circ[8].num_qubits <= 128
    assert st["toffoli"] == circ[8].operation_statistics().num_toffoli_like


def test_blocks_k0_k1_official():
    """3-block plans (all relations) for k0 (no wires, z = 0) and k1 (30 generic outputs)."""
    W = _words()
    txts = {}
    for k in (0, 1):
        txt, st = LoaderCompiler(W, k, seed=0).compile(block_sizes=(3,) * 5)
        txts[k] = txt
    (words, layout, tof), circ = _family_with(txts)
    assert np.array_equal(words, W)
    assert max(circ[k].num_qubits for k in (0, 1)) <= 128


def test_deterministic():
    W = _words()
    a = compile_best(W, 13, options=(((4, 4, 4, 3), {4: 12, 3: 0}),))
    b = compile_best(W, 13, options=(((4, 4, 4, 3), {4: 12, 3: 0}),))
    assert a[0] == b[0]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
