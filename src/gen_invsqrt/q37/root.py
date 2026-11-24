"""ROOT: non-restoring square root in place, then CENTRE (delta = n - (4 Q + 2)^2 for the 9-digit root).

Radicand A = n >> sh (sh even; sh < 0 means n << -sh with fresh zero wires below n), L digits, A in [4^(L-1), 4^L).
Register positions p = 0 .. 2L-1 of A; pos(p) = X[p + sh] (fresh zero wires for p + sh < 0, allocated when the
window first reaches them).  The leading digit is 1 (implicit); step j (L-2 .. 0) adds the pair j to 4 R and adds
4 Q + 3 (R < 0) or subtracts 4 Q + 1 (R >= 0) on the window [2j, j + L + 1]; the sign of the new remainder is kept
at position j + L + 1 and equals NOT q_j.  After the root: digit q_t (t <= L-2) = NOT pos(t + L + 1), q_{L-1} = 1,
the signed remainder R_nr on pos(0 .. L+1) (its sign = NOT q_0).
Own code; the in-place sign-as-digit form is the one of FC's st_root (Apache-2.0 credit), generalised to any L / sh.
"""
from __future__ import annotations

import numpy as np

from . import arith as A
from .kit import ONE


class RootReg:
    def __init__(self, c, X, L, sh):
        self.c, self.X, self.L, self.sh = c, X, L, sh
        self.low = {}

    def pos(self, p):
        i = p + self.sh
        if i >= 0:
            return self.X[i]
        if p not in self.low:
            self.low[p] = self.c.alloc(1)[0]
        return self.low[p]

    def digit_wire(self, t):
        """wire holding NOT q_t (t <= L-2)."""
        return self.pos(t + self.L + 1)

    def rem_wires(self):
        return [self.pos(p) for p in range(0, self.L + 2)]


def build(c, X, L, sh):
    R = RootReg(c, X, L, sh)
    W = R.pos
    top = 2 * (L - 1)
    # leading step: rem = pair - 1 (pair >= 1), sign constant 0
    c.cx(W(top), W(top + 1))
    c.x(W(top + 1))
    c.x(W(top))
    for j in range(L - 2, -1, -1):
        tgt = [W(p) for p in range(2 * j, j + L + 2)]
        if j == L - 2:
            for t in tgt:
                c.x(t)
            A.add(c, [ONE, None, ONE], tgt)          # subtract 4*1 + 1
            for t in tgt:
                c.x(t)
            continue
        sig = W(j + L + 2)
        cp = c.alloc(1)[0]
        c.cx(sig, cp)
        qsrc = [W(j + k + L + 2) for k in range(0, L - 2 - j)]   # NOT of Q_0 .. Q_{L-3-j}
        A.frame(c, sig, tgt)
        for w in qsrc:
            c.x(w)
        A.add(c, [ONE, cp] + qsrc + [ONE], tgt)
        for w in qsrc:
            c.x(w)
        A.frame(c, sig, tgt)
        c.cx(sig, cp)
        c.free([cp])
    return R


def ref(n, L, sh):
    """reference: (Q, signed NR remainder) of A = n >> sh (sh < 0: n << -sh)."""
    Ar = (n >> sh) if sh >= 0 else (n << (-sh))
    top = 2 * (L - 1)
    rem = ((Ar >> top) & 3) - 1
    Q = np.ones_like(n)
    for j in range(L - 2, -1, -1):
        pair = (Ar >> (2 * j)) & 3
        neg = rem < 0
        rem = np.where(neg, 4 * rem + pair + 4 * Q + 3, 4 * rem + pair - 4 * Q - 1)
        Q = 2 * Q + (rem >= 0)
    return Q, rem


def centre9(c, X, R, dbits=14):
    """after build(c, X, 9, 4): delta = n - (4 Q + 2)^2 as a dbits-bit two's complement on X[0 .. dbits-1]
    (requires |delta| < 2^(dbits-1) and dbits <= 14, so NOT q_0 on X[14] is kept).
    delta = R' + (s ? 16 Q + 12 : -(16 Q + 4)), R' = 16 R_nr + (n & 15), s = sign(R_nr) = X[14].
    Returns the 8 wires of v = Q - 256 in TRUE form (X[14 .. 21] are X'ed)."""
    assert dbits <= 14
    s = X[14]
    tgt = X[2:dbits]                               # operand 16 Q + 4 + 8 s has bits from 2^2
    cp = c.alloc(1)[0]
    c.cx(s, cp)
    A.frame(c, s, tgt)
    qs = X[14:22]                                  # NOT q_0 .. NOT q_7 ; q_8 = 1
    for w in qs:
        c.x(w)
    # operand bits from 2^2: [1, s, 0, Q_0 .. Q_7, Q_8 = 1] (16 Q at 2^4)
    src = [ONE, cp] + list(qs) + [ONE]
    A.add(c, src, tgt)
    for w in qs:
        c.x(w)
    A.frame(c, s, tgt)
    c.cx(s, cp)
    c.free([cp])
    for w in qs:
        c.x(w)
    return list(qs)
