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


def _rank(vs):
    return rt.span_of(vs).dim()


def test_cutsearch2_reference():
    """cutsearch2 (64-bit projection filter + exact 128-bit test, threads) == a Python reference on random
    instances: hits of the lowest chunk with any hit, rank_Z < rank_W and rank_Z <= N - 2 (on real windows the
    trivial relation u . u = u gives rank_W <= N - 1, so the second condition is implied there)."""
    import struct
    import subprocess
    b = e38.cutsearch2_bin()
    rng = random.Random(7)
    for zb in (12, 14, 70):
        N, G, lch = 12, 9, 4
        D = [[rng.getrandbits(zb) for _ in range(N)] for _ in range(G)]
        E = [[rng.getrandbits(100) for _ in range(N)] for _ in range(G)]
        buf = [struct.pack("<iiiiq", N, G, 3, lch, 1 << G)]
        for k in range(G):
            for j in range(N):
                x, y = D[k][j], E[k][j]
                buf.append(struct.pack("<QQQQ", x & (2 ** 64 - 1), x >> 64, y & (2 ** 64 - 1), y >> 64))
        out = subprocess.run([b], input=b"".join(buf), capture_output=True, check=True).stdout.split()
        got = [int(t) for t in out[:-2]]
        ref = {}
        for t in range(1, 1 << G):
            g = t ^ (t >> 1)
            cz, cw = [0] * N, [0] * N
            for k in range(G):
                if g >> k & 1:
                    for j in range(N):
                        cz[j] ^= D[k][j]
                        cw[j] ^= E[k][j]
            rz = _rank(cz)
            if rz < _rank(cw) and rz <= N - 2:
                ref.setdefault(t >> lch, []).append(t)
        want = ref[min(ref)] if ref else []
        assert got == want, (zb, got[:5], want[:5])


def test_hit_planes_meet_hyperplane():
    """the hyperplane cap of Steer._csearch2: on real product windows (truth tables, W contains the constant) the
    hits u in W / const come in planes {u, w, u + w}, so every instance with a hit has one in span(b_1..b_{N-1})."""
    rng = random.Random(11)
    nbits = 128
    full = (1 << nbits) - 1
    seen = 0
    for inst in range(40):
        basis = [rng.getrandbits(nbits) for _ in range(6)]
        W = [full] + basis
        EW = rt.span_of(W)
        # D: a few products of window forms plus random directions (so that some cuts exist)
        D = [rng.getrandbits(nbits) for _ in range(rng.randrange(20, 60))]
        for _ in range(rng.randrange(0, 3)):
            a, b_ = rng.choice(basis), rng.choice(basis)
            D.append(a & b_ ^ rng.choice(basis))
        EZ = rt.span_of(W + D)
        hits = set()
        for su in range(1, 1 << 6):
            u = 0
            for i in range(6):
                if su >> i & 1:
                    u ^= basis[i]
            for sw in range(1, 1 << 7):
                w = 0
                for i in range(7):
                    if sw >> i & 1:
                        w ^= W[i]
                p = u & w
                if EZ.reduce(p)[0] == 0 and EW.reduce(p)[0] != 0:
                    hits.add(su)
                    break
        if hits:
            seen += 1
            assert any(su < (1 << 5) for su in hits), (inst, sorted(hits))
            assert len(hits) >= 3
    assert seen >= 5, seen


def test_dense_anchors():
    q2 = e38.q2_pairs()
    av = e38.choose_anchors_dense(q2, 5)
    free = [v for _, v in rt.free_h()]
    assert e38.quad_span(free + av).dim() == 35 + 8 * 5 + 10      # the bound 35 + 8a + a(a-1)/2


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
    test_cutsearch2_reference()
    test_hit_planes_meet_hyperplane()
    test_dense_anchors()
    test_tensor_and_decomposition()
    if "--full" in sys.argv:
        test_full_k1()
    print("ok")
