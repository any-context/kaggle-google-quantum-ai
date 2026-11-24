"""Exact integer model of the q37 chain on all 3,133,452 inputs (own code).

  n, k = NORM(x); Q9 = isqrt(n >> 4); d = 2 Q9 + 1; c = 2 d; delta = n - c^2; e = delta / c^2
  N  = dividend of MAIN (exact value 2^35 (1 + e)^(-1/2) rounded to a multiple of 2^p, or a stage model)
  Y  = MAIN(N, d): NR rows b = 25 .. 0, exact divisor for b >= p, rounded divisor (multiple of 2^(p-b)) for b < p
  word = Y with the low `drop` bits removed (+ half of their range as a constant)
  err/tol = (word - 2^36 / sqrt(n)) / (2^36 / sqrt(n) 2^-24)       (k-independent; |err/tol| < 1 passes before
                                                                     the rotation-synthesis allowance)
    python -m gen_invsqrt.q37.model [p ...]
"""
from __future__ import annotations

import sys

import numpy as np

from .norm import ref as norm_ref

MAXX = 3 * 1022 ** 2


def isqrt(a):
    r = np.floor(np.sqrt(a.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > a, r - 1, r)
    r = np.where((r + 1) * (r + 1) <= a, r + 1, r)
    return r


def chain_front(x=None):
    if x is None:
        x = np.arange(1, MAXX + 1, dtype=np.int64)
    n, k = norm_ref(x)
    Q9 = isqrt(n >> 4)
    d = 2 * Q9 + 1
    c = 2 * d
    delta = n - c * c
    return dict(x=x, n=n, k=k, Q9=Q9, d=d, delta=delta)


def target_Y(n):
    """2^36 / sqrt(n) in float64 (rel. error 1e-16, i.e. 1e-8 units)."""
    return 2.0 ** 36 / np.sqrt(n.astype(np.float64))


def N_exact(F):
    return target_Y(F['n']) * F['d']          # = 2^35 (1 + e)^(-1/2)


def round_to(v, p, mode='nearest'):
    s = float(1 << p)
    if mode == 'nearest':
        return (np.floor(v / s + 0.5) * s).astype(np.int64)
    return (np.floor(v / s) * s).astype(np.int64)


def rounded_div(d, m, mode='nearest'):
    """d rounded to a multiple of 2^m (m >= 1)."""
    if m <= 0:
        return d
    s = 1 << m
    if mode == 'nearest':
        return ((d + (s >> 1)) >> m) << m
    if mode == 'odd':                     # keep d odd-ish: nearest multiple of 2^m, then +/- (as FC's ship form)
        return ((d + (s >> 1)) >> m) << m
    return (d >> m) << m


def main_div(N, d, p, top=25, mode='nearest', last_row=0):
    """NR rows b = top .. last_row; returns (Y, R) (Y = 2^25 + sum s_b 2^b - [R < 0] when last_row = 0)."""
    R = N - (d << top)
    Y = np.full(len(N), 1 << top, np.int64)
    for b in range(top - 1, last_row - 1, -1):
        s = np.where(R >= 0, 1, -1)
        dt = d if b >= p else rounded_div(d, p - b, mode)
        R = R - s * (dt << b)
        Y = Y + s * (1 << b)
    if last_row > 0:
        return Y, R
    Y = Y - (R < 0)
    return Y, R


def err_tol(word, n):
    T = target_Y(n)
    return (word - T) / (T * 2.0 ** -24)


def report(p_list=(4, 5, 6, 7, 8, 9, 10, 11, 12), drop=(0, 1)):
    F = chain_front()
    Nx = N_exact(F)
    print(f"{'p':>3} {'width(D=36-p)':>13} {'drop':>4} {'err/tol min':>11} {'max':>8} {'rms':>8}")
    for p in p_list:
        N = round_to(Nx, p)
        Y, R = main_div(N, F['d'], p)
        for dr in drop:
            w = (Y >> dr << dr) + ((1 << dr) - 1) / 2.0
            e = err_tol(w, F['n'])
            print(f"{p:>3} {36 - p:>13} {dr:>4} {e.min():>11.3f} {e.max():>8.3f} {np.sqrt((e**2).mean()):>8.3f}")


if __name__ == '__main__':
    ps = [int(a) for a in sys.argv[1:]] or None
    report(ps) if ps else report()
