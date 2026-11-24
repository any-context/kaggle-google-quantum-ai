"""NORM: x -> n = x 4^k in [2^20, 2^22) in place on the 22 x wires; k (0..10) binary on 4 fresh flag wires.

Flags F3, F2, F1, F0 (shift by 16, 8, 4, 2 bits) are tested largest first: F = [top bits of the current value are
all zero] (temporary-AND chain over the complemented bits), then a CSWAP chain shifts the register.  Flags are
allocated one at a time, so the peak is 22 + 1 + 14 chain temps = 37 (at the F3 test).  Toffoli count 26 AND + 58
CSWAP.  Own code; the flag / CSWAP-shift form is the one of FC's st_norm (Apache-2.0 credit).
"""
from __future__ import annotations

import numpy as np

STEPS = ((3, 6, 16), (2, 14, 8), (1, 18, 4), (0, 20, 2))   # (flag index, lowest tested bit, shift)


def multi_and(c, ins, out):
    """out ^= AND(ins) on a zero wire; chain temps erased."""
    if len(ins) == 1:
        c.cx(ins[0], out)
        return
    if len(ins) == 2:
        c.andc(ins[0], ins[1], out)
        return
    temps, cur = [], ins[0]
    for k in range(1, len(ins) - 1):
        t = c.andc(cur, ins[k])
        temps.append((cur, ins[k], t))
        cur = t
    c.andc(cur, ins[-1], out)
    for a, b, t in reversed(temps):
        c.ande(a, b, t)


def build(c, X):
    """returns F = [F0, F1, F2, F3] (k = F0 + 2 F1 + 4 F2 + 8 F3)."""
    F = [None] * 4
    for f, lo, s in STEPS:
        F[f] = c.alloc(1)[0]
        bits = X[lo:22]
        for b in bits:
            c.x(b)
        multi_and(c, bits, F[f])
        for b in bits:
            c.x(b)
        for i in range(21 - s, -1, -1):
            c.cswap(F[f], X[i], X[i + s])
    return F


def ref(x):
    n = np.asarray(x, np.int64).copy()
    k = np.zeros_like(n)
    for _ in range(11):
        sh = n < (1 << 20)
        n = np.where(sh, n << 2, n)
        k = k + sh
    return n, k
