"""Tests for gen_chem. Run: .venv/bin/python -m pytest -q src/gen_chem/tests  (or python src/gen_chem/tests/test_gen_chem.py)"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "gen_chem"))

from gen_chem.model import FastModel, official, load_inputs  # noqa: E402
from gen_chem.fit import givens_sweep  # noqa: E402
import build as B  # noqa: E402

P30 = ROOT / "build" / "sub" / "P30" / "pf" / "dfthcsos"


def _p30():
    z = dict(np.load(P30 / "submission.npz"))
    return z, load_inputs(z)


def test_fast_model_matches_official():
    z, inp = _p30()
    M = FastModel(inp, z["angle_words"], z["tree_edges"], 7)
    m = M.metrics(torch.tensor(z["W"]), torch.tensor(z["H2_I"]))
    o = official(inp, z["angle_words"], z["tree_edges"], 7, z["W"], z["H2_I"])
    assert abs(float(m["error_1"]) - o["error_1"]) < 1e-13
    assert abs(float(m["error_2"]) - o["error_2"]) < 5e-11
    assert abs(float(m["lambda_eff"]) - o["lambda_eff"]) < 1e-11
    # reference-point form of error_2 is exact at and near the reference
    M.set_ref(z["W"], o["error_2"])
    w2 = z["W"] * (1 + 1e-7)
    m2 = M.metrics(torch.tensor(w2), torch.tensor(z["H2_I"]))
    o2 = official(inp, z["angle_words"], z["tree_edges"], 7, w2, z["H2_I"])
    assert abs(float(m2["error_2"]) - o2["error_2"]) < 1e-12


def test_givens_gauge_keeps_gates():
    z, inp = _p30()
    w, h = givens_sweep(z["W"], z["H2_I"], sweeps=1, log=lambda *_: None)
    o0 = official(inp, z["angle_words"], z["tree_edges"], 7, z["W"], z["H2_I"])
    o1 = official(inp, z["angle_words"], z["tree_edges"], 7, w, h)
    for k in ("error_1", "error_2", "E_gap"):
        assert abs(o0[k] - o1[k]) < 1e-11, k
    assert o1["Lambda"] <= o0["Lambda"] + 1e-12


def test_loaders_byte_exact_and_words():
    B.check_inputs()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        B.build_loaders(d)
        for k in range(15):
            assert B.sha(d / f"angle_k_{k}.kmb") == B.sha(P30 / f"angle_k_{k}.kmb"), k
        words, brot, _ = B.recover_words(d, 1219, 75)
        assert brot == 7
        assert np.array_equal(words, np.load(P30 / "submission.npz")["angle_words"])


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
