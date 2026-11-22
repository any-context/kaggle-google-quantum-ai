"""Tests for tools/chem/angle_xor_check.py (static Eq. 72 proof) and tools/chem/loader_mix_dp.py.

Run: .venv/bin/python tools/tests/test_chem_angle_static_and_mix.py   (~30 s)
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "chem"))
sys.path.insert(0, str(ROOT / "data" / "verifiers"))

import kickmix as km  # noqa: E402
from angle_xor_check import check_family, static_proof  # noqa: E402
from dfthcsos.scoreinfra.circuits import register_layout  # noqa: E402

SAMPLE = ROOT / "data" / "sample_submission" / "dfthcsos"
P31 = ROOT / "build" / "sub" / "P31" / "pf" / "dfthcsos"

HEAD = "\n".join([*(f"APPEND_TO_REGISTER q{i} r0" for i in range(2)), 'REGISTER r0 "selection"',
                  *(f"APPEND_TO_REGISTER q{i} r1" for i in (2, 3)), 'REGISTER r1 "word_0"'])


def _proof(body: str) -> dict:
    c = km.Circuit(HEAD + "\n" + body)
    return static_proof(c, register_layout([c]))


def test_static_rules():
    # address -> word via an AND ancilla: z-linear, proven
    assert _proof("CCX q0 q1 q4\nCX q4 q2\nCCX q0 q1 q4")["proven"]
    # a word bit used as a Toffoli control: not proven
    r = _proof("CCX q0 q2 q4\nCX q4 q3\nCCX q0 q2 q4")
    assert not r["proven"] and "CCX control depends on z" in r["reasons"]
    # word bit copied into the other word bit and not undone: output is not z XOR f(a)
    assert not _proof("CX q2 q3")["proven"]
    # copied and undone: proven
    assert _proof("CX q2 q3\nCX q2 q3")["proven"]


def test_sample_proven():
    r = check_family(SAMPLE, n_random=1, shots=1, verbose=False)
    assert r["verdict"] == "PROVEN", r["verdict"]


def test_p31_violation():
    if not P31.is_dir():
        return
    r = check_family(P31, n_random=1, shots=1, verbose=False)
    assert r["verdict"] == "VIOLATION"
    assert r["circuits"][0]["static"]["proven"]          # ANGLE_0 sees z = 0 on the chain
    assert not any(c["static"]["proven"] for c in r["circuits"][1:])


def test_mix_dp_single_family_is_identity():
    if not P31.is_dir():
        return
    with tempfile.TemporaryDirectory() as td:
        out = subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "chem" / "loader_mix_dp.py"),
                              str(P31 / "submission.npz"), td, str(P31)], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-2000:]
        assert "mixed static Toffoli per pass 3375" in out.stdout
        for k in range(15):
            assert (Path(td) / f"angle_k_{k}.kmb").read_bytes() == (P31 / f"angle_k_{k}.kmb").read_bytes()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
