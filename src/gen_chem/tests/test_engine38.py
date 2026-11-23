"""tests for gen_chem.engine38 (own 3|8 compliant loader engine). Fast checks (~1 min); --full also compiles k1
end to end and runs the xor_family compliance check (~15 min).

    .venv/bin/python src/gen_chem/tests/test_engine38.py [--full]
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

from gen_chem import engine38 as e38  # noqa: E402
from gen_chem import retime38 as rt  # noqa: E402

NPZ = ROOT / "build" / "sub" / "P32X" / "pf" / "dfthcsos" / "submission.npz"


def test_tensor_and_decomposition():
    words = np.load(NPZ)["angle_words"]
    T = e38.Tensor38(words, 1)
    assert T.nO == 30
    D = e38.Decomposer(T, seed=0, ncand=8, log=lambda *a: None)
    pieces = D.run()
    assert D.r == 151
    assert len(pieces) <= 97, len(pieces)
    # exact cover: every product column reproduces the mixed target
    A, B = e38.solve_highs(T, pieces)
    prods = e38.product_tts(pieces, A, B)
    mix = [e38.mixed_of(fa & fb) for fa, fb, _, _ in prods]
    E = rt.Elim()
    for m in mix:
        E.add(T._mvec(m))
    for o in T.O:
        assert E.reduce(T._mvec(T.mx[o]))[0] == 0, f"output {o} not in the product span"
    return T, pieces


def test_q2():
    pairs = e38.q2_pairs()
    assert len(pairs) == 26          # h4 h6 and h5 h6 vanish on hp < 153


def test_cutsearch_binary():
    b = e38.cutsearch_bin()
    assert Path(b).exists()


def test_full_k1():
    from gen_chem import dewire as dw, xor_family as xf
    words = np.load(NPZ)["angle_words"]
    text, info, _ = e38.compile_slot_v2(words, 1, log=lambda *a: None)
    km = dw._kickmix()
    out = ROOT / "build" / "gen" / "gen-chem-engine" / "test_k1.kmb"
    km.Circuit(text).to_file(str(out), format="kmb")
    r = xf.check_loader(out, words.astype(np.int64), 1)
    assert r["compliant"], r
    print("k1", info["toffoli"], "T")


if __name__ == "__main__":
    test_q2()
    test_cutsearch_binary()
    test_tensor_and_decomposition()
    if "--full" in sys.argv:
        test_full_k1()
    print("ok")
