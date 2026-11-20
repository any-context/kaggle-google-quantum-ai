"""rt5: HMR-now / rebuild-later retire of one wire over one idle stretch (own code; LOWQ_FEASIBILITY R-T5).

For a wire w that holds a value v and is untouched between two top-level events e1 < e2:
    HMR w b_m right after e1                      (w is free strictly between; kick (-1)^(m v))
    rebuild v into w right before e2              (cheapest small-function program, passes/smallfn: affine /
                                                   1 AND / 2 ANDs over <= 6 wires live at e2)
    pay the kick:  pay='after': `Z w if b_m` right after the rebuild (w = v again), 0 Toffoli;
                   pay='now'  : right after the HMR with Z / CZ / NEG `if b_m` on the wires v is a function of
                                at e1 (needs v = L + A*B there, A, B affine: degree <= 2 -> Z and CZ only).
price_wire(lines, w) lists every idle stretch of w with its rebuild price (ANDs), the price table for a retire.
apply(lines, specs) applies [(w, e1_last_op, e2_first_op[, pay]) ...]; the caller relabels and checks
(tests/equiv4).  squeeze.py is the cover-driven version of the same move.
"""
from __future__ import annotations

from .kops import Circ, sims
from . import smallfn as sf


def _stretches(c: Circ, w):
    ev = [(a, b) for a, b, ws in c.macro() if w in ws]
    return [(ev[k][1], ev[k + 1][0]) for k in range(len(ev) - 1) if ev[k + 1][0] - ev[k][1] > 1]


def _rebuilds(c: Circ, points, max_and=2, kmax=6, drop_points=()):
    """points: {op index: [wire, ...]} -> {(op, wire): (U, prog)} for the value of wire just before op."""
    allp = dict(points)
    for i, w in drop_points:
        allp.setdefault(i, []).append(w)
    _, S = sims(c, phase=False, modes=(('zero', 0),))
    s = S[0]
    lanes = sf.Lanes(s.valid)
    out = {}
    for i in range(c.n + 1):
        if i in allp:
            for w in allp[i]:
                if not s.q[w].any():
                    out[(i, w)] = ([], ('aff', (0, 0)))
                    continue
                r = sf.support_tt({u: s.q[u] for u in range(c.nq) if u != w}, s.q[w], lanes, kmax)
                if r is not None:
                    p = sf.synth(r[1], r[2], len(r[0]), max_and)
                    if p is not None:
                        out[(i, w)] = (r[0], p)
        if i < c.n:
            s.step(i)
    return out


def price_wire(lines, w, max_and=2):
    c = Circ(lines)
    st = _stretches(c, w)
    rb = _rebuilds(c, {b: [w] for _, b in st}, max_and)
    return [(a, b, b - a - 1, (sf.n_and(rb[(b, w)][1]) if (b, w) in rb else None)) for a, b in st]


def _kick_now(U, prog, m):
    """Z/CZ/NEG `if b_m` lines for (-1)^(m f), f = L + A*B over the support U (degree <= 2)."""
    L = prog[1]
    lin = L[0]
    const = L[1]
    quad = set()
    if prog[0] == 'one':
        (ma, ca), (mb, cb) = prog[2], prog[3]
        # (A0 + ca)(B0 + cb) = A0 B0 + cb A0 + ca B0 + ca cb
        if cb:
            lin ^= ma
        if ca:
            lin ^= mb
        const ^= ca & cb
        for i in range(len(U)):
            for j in range(len(U)):
                if ma >> i & 1 and mb >> j & 1:
                    if i == j:
                        lin ^= 1 << i
                    else:
                        quad ^= {(min(i, j), max(i, j))}
    elif prog[0] != 'aff':
        return None
    g = ['Z q%d if b%d' % (U[i], m) for i in range(len(U)) if lin >> i & 1]
    g += ['CZ q%d q%d if b%d' % (U[i], U[j], m) for i, j in sorted(quad)]
    if const:
        g.append('NEG if b%d' % m)
    return g


def apply(lines, specs, max_and=2, log=print):
    c = Circ(lines)
    pts, drops = {}, []
    for sp in specs:
        w, a, b = sp[:3]
        pts.setdefault(b, []).append(w)
        if len(sp) > 3 and sp[3] == 'now':
            drops.append((a + 1, w))
    rb = _rebuilds(c, pts, max_and, drop_points=drops)
    nb = 1 + max([max(x) for x in c.bs if x] + [-1])
    after, before, ands = {}, {}, 0
    for sp in specs:
        w, a, b = sp[:3]
        pay = sp[3] if len(sp) > 3 else 'after'
        if (b, w) not in rb:
            raise ValueError('rt5: no small-function rebuild for q%d before op %d' % (w, b))
        U, prog = rb[(b, w)]
        g, k = sf.emit(prog, U, w)
        ands += k
        m = nb
        nb += 1
        after.setdefault(a, []).append('HMR q%d b%d' % (w, m))
        if pay == 'now':
            if (a + 1, w) not in rb:
                raise ValueError('rt5: v of q%d after op %d not a small function there' % (w, a))
            kk = _kick_now(*rb[(a + 1, w)], m)
            if kk is None:
                raise ValueError('rt5: kick of q%d after op %d is not degree <= 2' % (w, a))
            after[a].extend(kk)
            before.setdefault(b, []).extend(g)
        else:
            before.setdefault(b, []).extend(g + ['Z q%d if b%d' % (w, m)])
    out = [c.lines[i] for i in c.header]
    for k in range(c.n):
        out.extend(before.get(k, []))
        out.append(c.lines[c.opl[k]])
        out.extend(after.get(k, []))
    if log:
        log('rt5: %d retires, %d rebuild ANDs' % (len(specs), ands))
    return out
