"""MAIN: non-restoring division Y = N / d in place (own code; row / tail form after FC's st_main, Apache-2.0 credit).

Interface (plain two's complement): M = N - 2^35 at precision 2^p on wires for positions p .. 27 (M[27] = sign),
d = 2 Q9 + 1 = [1, v0 .. v7, 1] with v in true form.  N in (2^35 - 2^27, 2^35 + 2^27), Y = N / d in (2^25, 2^26].
Rows: b = 25 and 24 subtract d 2^b unconditionally (R_25 >= 0 on every input); rows b = 23 .. p are exact framed
adds on the 11-wire window [b, b + 10] with the sign at b + 11 (= digit wire w_b, 1 = remainder negative); tail
rows b < p add the divisor rounded to a multiple of 2^(p - b) (operand d >> m with carry-in d_{m-1}, m = p - b) on
the shrinking window [p, b + 10].  Word: Y = 2^26 - 1 - 2 sum_b w_b 2^b - fin (fin = sign of R_0); its binary bits
are Y_0 = NOT fin, Y_(b+1) = NOT w_b.  Register width 35 - p wires (+ the adder's carries).
"""
from __future__ import annotations

from . import arith as A
from .kit import ONE


class MainReg:
    def __init__(self, c, M, p):
        assert len(M) == 28 - p
        self.c, self.M, self.p = c, list(M), p
        self.top = {}

    def pos(self, P):
        if P < self.p:
            return None
        if P <= 27:
            return self.M[P - self.p]
        return self.top[P]


def build(c, M, v, p, last_row=0):
    """returns (digit wires w_0 .. w_23 by row, fin wire or None, leftover wires (R_0 below fin)).
    last_row > 0 stops after that row (row-boundary checks: the register then holds R_last_row)."""
    R = MainReg(c, M, p)
    sgn = R.M[-1]
    E = c.alloc(7)
    for i, P in enumerate(range(28, 35)):
        c.cx(sgn, E[i])
        R.top[P] = E[i]
    pos = R.pos
    dsrc = [ONE] + list(v) + [ONE]
    # rows 25, 24: unconditional subtract
    for b, hi in ((25, 34), (24, 34)):
        win = [pos(P) for P in range(b, hi + 1)]
        for t in win:
            c.x(t)
        A.add(c, dsrc, win)
        for t in win:
            c.x(t)
    digits = {}
    for b in range(23, last_row - 1, -1):
        sig = pos(b + 11)
        digits[b] = sig
        if b >= p:
            A.fadd(c, sig, dsrc, [pos(P) for P in range(b, b + 11)])
            continue
        m = p - b
        win = [pos(P) for P in range(p, b + 11)]
        if not win:
            continue
        src = dsrc[m:] if m <= 9 else []
        cin = dsrc[m - 1] if m <= 10 else None
        if not src and cin is None:
            continue
        A.fadd(c, sig, src, win, cin=cin)
    if last_row > 0:
        return R
    fin = pos(10) if p <= 10 else None
    left = [pos(P) for P in range(p, 10)]
    return [digits[b] for b in range(24)], fin, left


def remainder_wires(R, b):
    """wires of the signed remainder R_b after row b (exact rows, b >= p): positions p .. b + 10 (weight 2^P)."""
    return [R.pos(P) for P in range(R.p, b + 11)]


def word_value(sim, digits, fin):
    """Y per input from the wires (numpy int64)."""
    W = sim.reg(digits)
    f = sim.unpack(fin) if fin is not None else W & 1
    return (1 << 26) - 1 - 2 * W - f
