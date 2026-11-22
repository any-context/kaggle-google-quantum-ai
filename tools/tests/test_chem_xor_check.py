"""Tests for tools/chem_xor_check.py.  Run: .venv/bin/python tools/tests/test_chem_xor_check.py  (~1 min)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from chem_xor_check import check_family  # noqa: E402

SAMPLE = ROOT / "data" / "sample_submission" / "dfthcsos"
P31 = ROOT / "build" / "sub" / "P31" / "pf" / "dfthcsos"


def test_sample_full_xor_ok():
    r = check_family(SAMPLE, verbose=False, a_random=2, sweep_shots=50_000)
    assert r["verdict"] == "FULL_XOR_OK", r["totals"]
    assert r["chain_sanity_bad"] == 0


def test_p31_reproduces_forum_760938_and_is_deterministic():
    if not P31.is_dir():
        return
    r1 = check_family(P31, verbose=False)
    r2 = check_family(P31, verbose=False)
    assert r1["verdict"] == "FULL_XOR_FAIL" and r1["chain_sanity_bad"] == 0
    assert r1["totals"] == r2["totals"]
    # forum 760938: zero-indexed ANGLE_1 at a = 3 from five zero words gives [111, 13, 103, 99, 24],
    # the XOR map predicts [28, 113, 2, 11, 26]
    ex = r1["per_k"][1]["example"]
    assert ex["probe"] == "zero" and ex["a"] == 3
    assert ex["got"] == [111, 13, 103, 99, 24] and ex["expected"] == [28, 113, 2, 11, 26]
    assert r1["per_k"][0]["bad_shots"] == 0


if __name__ == "__main__":
    test_sample_full_xor_ok()
    test_p31_reproduces_forum_760938_and_is_deterministic()
    print("ok")
