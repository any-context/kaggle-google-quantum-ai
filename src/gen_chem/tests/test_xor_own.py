"""Tests for the Eq. 72 (full XOR oracle) tools: free_cells, xor_family, loader_compile --address-only.
Run: .venv/bin/python src/gen_chem/tests/test_xor_own.py   (about 1-2 min)"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "verifiers"))

import kickmix as km  # noqa: E402
from gen_chem import free_cells as fc  # noqa: E402
from gen_chem import xor_family as xf  # noqa: E402
from gen_chem.loader_compile import LoaderCompiler  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors  # noqa: E402

P32 = ROOT / "build" / "sub" / "P32" / "pf" / "dfthcsos"


def _npz():
    return np.load(P32 / "submission.npz")


def test_decode_monomials():
    E = _npz()["tree_edges"]
    rng = np.random.default_rng(0)
    th = rng.uniform(0, 2, size=(3, 75))
    v = reconstruct_u_vectors(th, E)
    mono = fc.decode_monomials(E)
    for n, (s, c) in mono.items():
        want = np.prod(np.sin(np.pi * th[:, s]), axis=1) * np.prod(np.cos(np.pi * th[:, c]), axis=1)
        assert np.abs(v[:, n] - want).max() < 1e-12


def test_dead_cells_do_not_change_vectors():
    z = _npz()
    W, E = z["angle_words"].astype(np.int64), z["tree_edges"]
    dead = fc.dead_cells(W, E)
    assert dead.sum() == 2400
    rows = np.unique(np.nonzero(dead)[0])[:40]
    base = reconstruct_u_vectors(W[rows] / 64.0, E)
    W2 = W[rows].copy()
    W2[dead[rows]] = (W2[dead[rows]] + 37) % 128
    assert np.abs(np.abs(reconstruct_u_vectors(W2 / 64.0, E)) - np.abs(base)).max() < 1e-12
    # a live cell does change the vector
    a, t = [(a, t) for a in rows for t in range(75) if not dead[a, t]][0]
    W3 = W[[a]].copy()
    W3[0, t] = (W3[0, t] + 5) % 128
    assert np.abs(reconstruct_u_vectors(W3 / 64.0, E) - reconstruct_u_vectors(W[[a]] / 64.0, E)).max() > 1e-3


def test_sign_gauge_dims():
    E = _npz()["tree_edges"]
    assert len(fc.sign_gauge(E)) == 75
    assert len(fc.bit6_gauge(E)) == 32


def test_row76_span_completion():
    W = _npz()["angle_words"]
    assert fc.mixed_dim(W, 8, "affine") == 27
    assert fc.mixed_dim(W, 8, "span") == 23
    assert fc.mixed_dim(W, 1, "span") == 30


def test_z_linear_proof_on_p32():
    c0 = km.Circuit.from_file(str(P32 / "angle_k_0.kmb"))
    c1 = km.Circuit.from_file(str(P32 / "angle_k_1.kmb"))
    assert xf.z_linear_proof(c0)["proven"]
    assert not xf.z_linear_proof(c1)["proven"]
    W = _npz()["angle_words"]
    assert xf.loads_delta(c0, W, 0, shots=2)["ok"]


def test_address_only_loader_is_compliant():
    W = _npz()["angle_words"]
    txt, st = LoaderCompiler(W, 8, seed=0, address_only=True, row76="span").compile(block_sizes=(1,) * 15)
    c = km.Circuit(txt)
    assert c.num_qubits <= 128 and st["lo_wires"] == 0
    assert xf.z_linear_proof(c)["proven"]
    r = xf.loads_delta(c, W, 8, shots=2)
    assert r["ok"], r
    # chain mode (wires) is NOT z-linear
    txt2, _ = LoaderCompiler(W, 8, seed=0).compile(block_sizes=(1,) * 15)
    assert not xf.z_linear_proof(km.Circuit(txt2))["proven"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name, flush=True)
