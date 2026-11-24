"""Unit checks of the q37 stage builders (full domain unless noted).

    cd src && ../.venv/bin/python -m gen_invsqrt.tests.test_q37 [--quick]

  arith     random operand layouts (wires / ONE / None, cin), Gidney and Cuccaro, exact sum + clean ancillas +
            mirror restores the inputs (subset of 330 words)
  norm_root NORM + ROOT9 + CENTRE: k, v = Q9 - 256, delta = n - (4 Q9 + 2)^2 exact; peak <= 37; mirror = identity
  root14    NORM + ROOT14 (radicand 64 n): Q14 and the signed NR remainder exact; peak <= 37
  main      MAIN p = 8 and 11: word == model.main_div on every input, the register after an exact row equals
            R_b = N - (sum of the rows so far) d (power-of-two weights, as tools/inv_decode/divreg.py fits),
            width = 35 - p + 12 (+1 in the m = 1 tail row)
"""
from __future__ import annotations

import sys

import numpy as np

from ..q37 import arith as A, div, model, norm, root
from ..q37.kit import Circ, ONE, mirror
from ..q37.psim import PSim

SUB = np.arange(0, 49000, 97)


def _x_restored(s):
    return all(np.array_equal(s.unpack(q)[s.validb], ((s.xs >> q) & 1)[s.validb]) for q in range(22))


def test_arith(trials=200):
    rng = np.random.default_rng(1)
    for _ in range(trials):
        n = int(rng.integers(1, 9))
        src, w = [], n
        for _i in range(n):
            r = rng.integers(0, 3)
            if r == 0 and w < 22:
                src.append(w)
                w += 1
            else:
                src.append(ONE if r == 1 else None)
        cin = [None, ONE, (w if w < 22 else None)][int(rng.integers(0, 3))]
        for force in ('gidney', 'cuccaro'):
            c = Circ(22)
            A.add(c, src, list(range(n)), cin, force=force)
            s = PSim(c.next, words=SUB)
            s.run(c.ops)
            x = s.xs
            sv = sum(((x >> a) & 1) << i if isinstance(a, int) else ((1 << i) if a == ONE else 0)
                     for i, a in enumerate(src))
            cv = ((x >> cin) & 1) if isinstance(cin, int) else (1 if cin == ONE else 0)
            exp = ((x & ((1 << n) - 1)) + sv + cv) & ((1 << n) - 1)
            assert np.array_equal(s.reg(list(range(n)))[s.validb], exp[s.validb]), (force, n, src, cin)
            assert not s.q[22:].any()
            s2 = PSim(c.next, words=SUB)
            s2.run(c.ops + mirror(c.ops))
            assert _x_restored(s2)
    return 'ok'


def test_norm_root():
    c = Circ(22, cap=37)
    c.strict = True
    X = list(range(22))
    F = norm.build(c, X)
    R = root.build(c, X, 9, 4)
    v = root.centre9(c, X, R)
    s = PSim(c.next)
    s.run(c.ops)
    ok = s.validb
    n, k = norm.ref(s.xs)
    Q, _ = root.ref(n, 9, 4)
    cc = 4 * Q + 2
    assert np.array_equal(s.reg(F)[ok], k[ok])
    assert np.array_equal(s.reg(v)[ok], (Q - 256)[ok])
    assert np.array_equal(s.reg(X[:14], signed=True)[ok], (n - cc * cc)[ok])
    s2 = PSim(c.next, words=SUB)
    s2.run(c.ops + mirror(c.ops))
    assert _x_restored(s2) and not s2.q[22:].any()
    return f'peak {c.peak}, Toffoli {c.toffolis()}'


def test_root14():
    c = Circ(22, cap=37)
    c.strict = True
    X = list(range(22))
    norm.build(c, X)
    R = root.build(c, X, 14, -6)
    s = PSim(c.next)
    s.run(c.ops)
    ok = s.validb
    n, _ = norm.ref(s.xs)
    Q, rem = root.ref(n, 14, -6)
    Qc = (1 << 13) + sum((1 - s.unpack(R.digit_wire(t))) << t for t in range(13))
    assert np.array_equal(Qc[ok], Q[ok])
    assert np.array_equal(s.reg(R.rem_wires(), signed=True)[ok], rem[ok])
    return f'peak {c.peak}, Toffoli {c.toffolis()}'


def _main_sim(p, last_row=0):
    F = model.chain_front()
    N = model.round_to(model.N_exact(F), p)
    c = Circ(0, cap=35 - p + 12 + 1)
    c.strict = True
    M = c.alloc(28 - p)
    v = c.alloc(8)
    c.alloc(4)                                         # the k flags (idle, counted)
    out = div.build(c, M, v, p, last_row=last_row)
    s = PSim(max(c.next, 22))
    s.q[:] = 0

    def setreg(ws, vals):
        for i, w in enumerate(ws):
            arr = np.zeros(len(s.xs), bool)
            arr[:len(vals)] = ((vals >> i) & 1).astype(bool)
            s.q[w] = np.packbits(arr, bitorder='little').view(np.uint64) & s.valid
    setreg(M, (N - (1 << 35)) >> p)
    setreg(v, F['Q9'] - 256)
    s.run(c.ops)
    return F, N, c, out, s


def test_main(ps=(8, 11)):
    res = []
    for p in ps:
        F, N, c, (digits, fin, left), s = _main_sim(p)
        Y = div.word_value(s, digits, fin)[:len(N)]
        Yref, _ = model.main_div(N, F['d'], p)
        assert np.array_equal(Y, Yref), p
        assert c.peak == 35 - p + 12 + 1, (p, c.peak)
        pk, tof = c.peak, c.toffolis()
        b = p + 3                                      # an exact row boundary
        F, N, c, R, s = _main_sim(p, last_row=b)
        Rc = s.reg(div.remainder_wires(R, b), signed=True)[:len(N)] << p
        _, Rref = model.main_div(N, F['d'], p, last_row=b)
        assert np.array_equal(Rc, Rref), p
        res.append(f'p={p}: peak {pk}, Toffoli {tof}')
    return ', '.join(res)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    quick = '--quick' in argv
    tests = [('arith', lambda: test_arith(60 if quick else 200)), ('norm_root', test_norm_root),
             ('root14', test_root14), ('main', lambda: test_main((11,) if quick else (8, 11)))]
    for name, f in tests:
        print(f'{name:>10}: {f()}')
    print('PASS')


if __name__ == '__main__':
    main()
