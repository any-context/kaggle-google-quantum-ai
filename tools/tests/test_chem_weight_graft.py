"""Tests for tools/chem/weight_graft.py. Run: .venv/bin/python tools/tests/test_chem_weight_graft.py  (~5 s)

Uses the staged P33X table (build/sub/P33X/pf/dfthcsos/submission.npz) as the base; skipped when it is absent.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "chem"))
sys.path.insert(0, str(ROOT / "src"))
from weight_graft import graft  # noqa: E402
from gen_chem.free_cells import dead_cells  # noqa: E402

BASE_NPZ = ROOT / "build" / "sub" / "P33X" / "pf" / "dfthcsos" / "submission.npz"


def _family(d: Path, fields: dict):
    d.mkdir(parents=True)
    np.savez(d / "submission.npz", **fields)
    for k in range(2):
        (d / f"angle_k_{k}.kmb").write_bytes(bytes([k]) * 64)


def test_graft():
    if not BASE_NPZ.exists():
        print("SKIP (no P33X table)")
        return
    b = dict(np.load(BASE_NPZ))
    dead = dead_cells(b["angle_words"], b["tree_edges"])
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        _family(t / "base", b)
        s = dict(b)
        s["W"] = b["W"] + 1e-6
        s["H2_I"] = b["H2_I"] - 1e-6
        aw = b["angle_words"].copy()
        i, j = np.argwhere(dead)[0]
        aw[i, j] ^= 1                                  # dead cell: allowed
        s["angle_words"] = aw
        _family(t / "src", s)
        info = graft(t / "base", t / "src" / "submission.npz", t / "out")
        z = np.load(t / "out" / "submission.npz")
        assert np.allclose(z["W"], s["W"]) and np.allclose(z["H2_I"], s["H2_I"])
        assert np.array_equal(z["angle_words"], b["angle_words"])     # base words kept
        assert info["word_diff_cells"] == 1 and info["live_word_diff_cells"] == 0
        assert (t / "out" / "angle_k_1.kmb").read_bytes() == (t / "base" / "angle_k_1.kmb").read_bytes()
        # a live cell differs -> refused
        aw2 = b["angle_words"].copy()
        i, j = np.argwhere(~dead)[0]
        aw2[i, j] ^= 1
        s2 = dict(s, angle_words=aw2)
        _family(t / "src2", s2)
        try:
            graft(t / "base", t / "src2" / "submission.npz", t / "out2")
            raise AssertionError("expected refusal")
        except ValueError:
            pass
        # another factorisation (U differs) -> refused
        _family(t / "src3", dict(s, U=b["U"] * 2))
        try:
            graft(t / "base", t / "src3" / "submission.npz", t / "out3")
            raise AssertionError("expected refusal")
        except ValueError:
            pass


if __name__ == "__main__":
    test_graft()
    print("OK")
