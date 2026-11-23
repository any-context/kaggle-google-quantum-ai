"""Unit checks for tools/inv_decode (own code). Run: .venv/bin/python tools/inv_decode/tests/test_inv_decode.py"""
import sys, tempfile, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
from span import Sampler, Basis
import wordfit
import lineage
import divreg

HDR = [f'APPEND_TO_REGISTER q{i} r0' for i in range(22)] + ['REGISTER r0 "x"']

def kmx(body):
    f = tempfile.NamedTemporaryFile('w', suffix='.kmx', delete=False)
    f.write('\n'.join(HDR + body) + '\n'); f.close(); return f.name

def test_affine_span():
    # q22 = x0 ^ x1, q23 = ~x2, q24 = x3 & x4 (nonlinear)
    p = kmx(['CX q0 q22', 'CX q1 q22', 'X q23', 'CX q2 q23', 'CCX q3 q4 q24'])
    S = Sampler(p, ns=1024)
    (_, vs), = list(S.walk([5]))
    B = Basis([v for v in vs[22:]] + [S.ALL])          # span of the ancillas only
    bit = lambda j: next(v for jj, v in S.int_bits(lambda x, n, k: x, 22) if jj == j)
    assert B.contains(bit(0) ^ bit(1)), 'x0^x1 must be in span'
    assert B.contains(bit(2)), 'x2 = ~q23 ^ 1 must be in the affine span'
    assert not B.contains(bit(0)), 'x0 alone must not be in span'
    assert B.contains(bit(3) & bit(4)), 'AND value stored on q24'
    os.unlink(p)

def test_wordfit():
    # copy x bits 0..3 to q22..q25 with weights 1,2,4,8 -> lstsq recovers them exactly
    p = kmx([f'CX q{i} q{22 + i}' for i in range(4)])
    P = wordfit.state(p, 4)
    x = np.arange(1, P.shape[1] + 1)
    W, c0, rms, mx = wordfit.fit(P[22:26], (x & 15).astype(float), nsamp=20000)
    assert rms < 1e-6 and all(abs(W[i] - 2 ** i) < 1e-6 for i in range(4)), (W, rms)
    os.unlink(p)

def test_lineage_gf2():
    rng = np.random.default_rng(5)
    B = rng.integers(0, 2 ** 63, (5, 4), dtype=np.uint64)            # 5 random 256-bit generators
    piv = lineage.rref(list(B) + [B[0] ^ B[1]])                       # dependent row is dropped
    assert len(piv) == 5
    inside = B[2] ^ B[3] ^ B[4]
    outside = rng.integers(0, 2 ** 63, 4, dtype=np.uint64)
    m = lineage.member(piv, np.vstack([inside, outside, B[0]]))
    assert list(m) == [True, False, True], m

def test_divreg_fit():
    # a binary register with weights 2^3, 2^5, -2^7 plus a constant is recovered exactly
    rng = np.random.default_rng(1)
    P = rng.integers(0, 2, (3, 50000)).astype(bool)
    t = 8 * P[0] + 32 * P[1] - 128 * P[2] + 1000
    c, rms, sd = divreg.fit_weights(P, t.astype(np.int64), [0, 1, 2], np.ones(50000, bool), nsamp=20000)
    assert rms < 1e-6 and np.allclose(c, [8, 32, -128, 1000]), (c, rms)

if __name__ == '__main__':
    test_affine_span(); test_wordfit(); test_lineage_gf2(); test_divreg_fit(); print('inv_decode tests PASS')
