"""Minimax refit of the generic Z_POW rotation angles over the full invsqrt domain (own tool; LP as in
build/evo2/global-inv/tools/lpfit.py, cutting planes + HiGHS).

theta(x) = e0(x) + sum_k d_k b_k(x) in 2^-64-turn units, b_k(x) = 1 iff rotation k acts on input x. Maximise the worst
margin m = min_x tol(x) - |theta(x) - target(x)| (the verifier's eps = pi m / 2^64 / n_rot). e0 and b_k are measured with
the official engine (kickmix) and the official reference/tolerance (data/verifiers/invsqrt): one run for e0, one run per
rotation with that angle shifted, so b_k = (theta' - theta) / shift (checked to be exactly 0/1). Rotation activation
must not depend on the HMR draw (checked with a second seed). Angles are rounded to integer units and the margin is
re-measured on the written circuit.

    python -m gen_invsqrt.passes.angle_lp IN.kmx OUT.kmx
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import register

ROOT = Path(__file__).resolve().parents[3]
U = 2 ** 64
BS = 4096


def _engine():
    for p in (ROOT / 'data' / 'kickmix', ROOT / 'data' / 'verifiers' / 'invsqrt'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import kickmix as km
    import verify_submission_invsqrt as V
    return km, V


def _cls(a: str) -> str:
    f = Fraction(a)
    return 'c' if f % Fraction(1, 2) == 0 else ('t' if f % Fraction(1, 4) == 0 else 'r')


def _rotations(lines):
    out = []
    for i, l in enumerate(lines):
        t = l.split()
        if t and t[0] == 'Z_POW' and _cls(t[2]) == 'r':
            out.append(i)
    return out


def _dec(fr: Fraction) -> str:
    """Exact decimal text of a dyadic rational (half-turns)."""
    num, den = fr.numerator, fr.denominator
    assert den & (den - 1) == 0, fr
    e = den.bit_length() - 1
    neg = num < 0
    q = abs(num) * 5 ** e
    s = str(q).rjust(e + 1, '0')
    s = (s[:-e] + '.' + s[-e:]) if e else s
    if '.' in s:
        s = s.rstrip('0').rstrip('.')
    return ('-' if neg else '') + s


def theta_err(lines, seed=11):
    """err(x) = theta(x) - target(x) (int64, 2^-64 turns) and tol(x) over x = 1..max_x, one shot per x."""
    km, V = _engine()
    import io
    spec = V.ProblemSpecInvSqrt.for_n_p(10)
    circ = km.Circuit.from_file(io.StringIO('\n'.join(lines) + '\n'), format='kmx')
    x_reg, _ = V.validate_registers(circ, spec)
    target, tol = V.reference_values(spec, np.arange(1, spec.max_x + 1, dtype=np.uint64))
    sim = km.Simulator(batch_size=BS, debug_print=False, counting_operations=False, seed=seed)
    err = np.zeros(spec.max_x, dtype=np.int64)
    for st in range(0, spec.max_x, BS):
        xs = (np.arange(st, st + BS, dtype=np.uint64) % np.uint64(spec.max_x)) + np.uint64(1)
        sim.clear_for_shot()
        sim.write_across_shots(x_reg, V.to_bits(xs, spec.width))
        sim.do(circ)
        th = np.array([V.half_turns_to_units(sim.read_shot_phase(i)) for i in range(BS)], dtype=np.uint64)
        e = (th - target[xs - np.uint64(1)]).view(np.int64)
        n = min(BS, spec.max_x - st)
        err[st:st + n] = e[:n]
    return err, tol.astype(np.int64)


def _set_angle(lines, i, fr):
    t = lines[i].split()
    t[2] = _dec(fr)
    lines[i] = ' '.join(t)


def solve(Bits, e0, tol, iters=80, init=20000):
    from scipy.optimize import linprog
    n = Bits.shape[0]
    marg = tol - np.abs(e0)
    act = np.argsort(marg)[:init]
    m_true = marg.min()
    d = np.zeros(n)
    for _ in range(iters):
        A = Bits[:, act].T.astype(np.float64)
        b = e0[act].astype(np.float64)
        t = tol[act].astype(np.float64)
        Aub = np.vstack([np.hstack([A, np.ones((len(act), 1))]), np.hstack([-A, np.ones((len(act), 1))])])
        bub = np.concatenate([t - b, t + b])
        c = np.zeros(n + 1)
        c[-1] = -1
        res = linprog(c, A_ub=Aub, b_ub=bub / 1e6, bounds=[(None, None)] * (n + 1), method='highs')
        if res.status != 0:
            raise RuntimeError('LP status %s' % res.status)
        d = res.x[:n] * 1e6
        th = e0 + d @ Bits
        mm = tol - np.abs(th)
        m_true = mm.min()
        if m_true >= res.x[-1] * 1e6 - 2:
            break
        act = np.unique(np.concatenate([act, np.argsort(mm)[:5000]]))
    return d, m_true


def refit(lines, shift_units=1 << 36, log=print):
    L = list(lines)
    rot = _rotations(L)
    e0, tol = theta_err(L, seed=11)
    e0b, _ = theta_err(L, seed=12)
    assert np.array_equal(e0, e0b), 'phase depends on the HMR draw'
    m0 = int((tol - np.abs(e0)).min())
    log('rotations %d, current margin %d' % (len(rot), m0))
    Bits = np.zeros((len(rot), len(e0)), dtype=np.float32)
    shift = Fraction(2 * shift_units, U)                     # half-turns
    for k, i in enumerate(rot):
        a = Fraction(L[i].split()[2])
        M = list(L)
        _set_angle(M, i, a + shift)
        ek, _ = theta_err(M, seed=11)
        diff = (ek - e0).astype(np.int64)
        assert set(np.unique(diff).tolist()) <= {0, shift_units}, ('rotation %d not 0/1 active' % k, np.unique(diff)[:5])
        Bits[k] = diff == shift_units
    d, m_lp = solve(Bits, e0.astype(np.float64), tol.astype(np.float64))
    di = np.round(d).astype(np.int64)
    for k, i in enumerate(rot):
        _set_angle(L, i, Fraction(L[i].split()[2]) + Fraction(2 * int(di[k]), U))
    e1, _ = theta_err(L, seed=11)
    m1 = int((tol - np.abs(e1)).min())
    log('LP margin %.1f, written margin %d (x%.6f)' % (m_lp, m1, m1 / m0))
    if m1 <= m0:
        return list(lines), dict(m0=m0, m1=m0, changed=0)
    return L, dict(m0=m0, m1=m1, m_lp=float(m_lp), changed=int((di != 0).sum()), deltas=[int(x) for x in di])


@register('angle_lp', scope='circuit')
def apply(lines, ctx, **opts):
    """Minimax LP refit of the generic rotation angles (full domain, official engine)."""
    out, _ = refit(lines)
    return out


if __name__ == '__main__':
    import json
    src, dst = sys.argv[1:3]
    lines = open(src).read().rstrip('\n').split('\n')
    out, rep = refit(lines)
    open(dst, 'w').write('\n'.join(out) + '\n')
    print(json.dumps({k: v for k, v in rep.items() if k != 'deltas'}))
