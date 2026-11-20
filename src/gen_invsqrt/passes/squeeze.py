"""squeeze / rt5: one wire fewer by dropping idle values (own code).

Design credit: team ThemBones, invsqrt_pp_squeeze.py (T6) and invsqrt_pp_smallfn.py (T7), Apache-2.0; the
HMR-now / pay-after-rebuild form is our LOWQ R-T5.  Method:
1. Busy segments with the 4-outcome rule (passes/relabel.segments); occupancy(op) = segments covering it.
   Relief ops = ops whose occupancy exceeds the target width (default peak - 1).
2. Candidates: a wire w busy and untouched between two consecutive top-level events e1 < e2 that touch it, with
   relief ops strictly between.  Plan: HMR w right after e1 (new bit m; the kick is (-1)^(m v)), rebuild v into w
   right before e2 from the wires live there with the cheapest small-function program (passes/smallfn: affine,
   1 AND, 2 ANDs; up to 6 support wires, never-occurring patterns are don't-cares), then pay the kick with
   `Z w if m` (w holds v again).  Price = number of rebuild ANDs per shot.
3. Greedy cover of the relief ops, cheapest price class first, then most new relief ops; a candidate is refused if
   its span overlaps another drop of w, if its rebuild reads a wire that is dropped at that time, or if another
   chosen rebuild inside its span reads w.
4. If the cover is complete (and the AND budget allows it): insert, relabel to the target width, and the caller
   checks full-domain 4-mode equivalence (tests/equiv4).  Otherwise the circuit is returned unchanged and `info`
   holds the coverage, the price of the partial cover and the uncovered relief ops (a price table for Q-1).
"""
from __future__ import annotations

import bisect
import re

import numpy as np

from .kops import Circ, sims
from .relabel import segments, relabel
from . import smallfn as sf, register


def occupancy(c: Circ, segs):
    d = np.zeros(c.n + 1, np.int64)
    for _, s, e in segs:
        d[s] += 1
        d[e + 1] -= 1
    return np.cumsum(d)[:c.n]


def squeeze(lines: list[str], target=None, max_and=2, and_budget=60, kmax=6, log=print, info=None,
            apply=True) -> list[str]:
    info = {} if info is None else info
    c = Circ(lines)
    segs = segments(c)
    occ = occupancy(c, segs)
    peak = int(occ.max())
    target = peak - 1 if target is None else target
    relief = np.flatnonzero(occ > target)
    info.update(peak=peak, target=target, relief_ops=int(len(relief)))
    log('squeeze: peak %d, target %d, relief ops %d' % (peak, target, len(relief)))
    if not len(relief):
        return lines
    mac = list(c.macro())
    touch = {}
    for e, (a, b, ws) in enumerate(mac):
        for w in ws:
            touch.setdefault(w, []).append(e)
    # busy test: wire w busy at op i iff a segment of w covers i
    segw = {}
    for q, s, e in segs:
        segw.setdefault(q, []).append((s, e))
    for v in segw.values():
        v.sort()

    def busy(w, i):
        v = segw.get(w, [])
        k = bisect.bisect_right(v, (i, 1 << 60)) - 1
        return k >= 0 and v[k][0] <= i <= v[k][1]
    cands = []
    for w, tl in touch.items():
        for e1, e2 in zip(tl[:-1], tl[1:]):
            a, b = mac[e1][1], mac[e2][0]
            lo, hi = np.searchsorted(relief, a + 1), np.searchsorted(relief, b)
            if hi <= lo or not busy(w, a + 1):
                continue
            cands.append((w, a, b, frozenset(relief[lo:hi].tolist())))
    log('squeeze: %d idle stretches cover relief ops' % len(cands))
    want = {}
    for cd in cands:
        want.setdefault(cd[2], []).append(cd)
    ops, S = sims(c, phase=False, modes=(('zero', 0),))
    s = S[0]
    lanes = sf.Lanes(s.valid)
    rel = {}
    for i in range(c.n):
        if i in want:
            vals = {u: s.q[u] for u in range(c.nq)}
            for cd in want[i]:
                w = cd[0]
                v = s.q[w]
                oth = {u: a for u, a in vals.items() if u != w}
                r = sf.support_tt(oth, v, lanes, kmax)
                if r is None:
                    continue
                U, tt, care = r
                prog = sf.synth(tt, care, len(U), max_and)
                if prog is not None:
                    rel[cd] = (U, prog)
        s.step(i)
    good = [cd for cd in cands if cd in rel]
    hist = {}
    for cd in good:
        k = sf.n_and(rel[cd][1])
        hist[k] = hist.get(k, 0) + 1
    log('squeeze: rebuildable %d (by ANDs %s)' % (len(good), dict(sorted(hist.items()))))

    def supp(cd):
        return set(rel[cd][0])
    chosen, unc = [], set(relief.tolist())
    for price in range(max_and + 1):
        pool = [cd for cd in good if sf.n_and(rel[cd][1]) == price]
        while unc:
            best, bn = None, 0
            for cd in pool:
                nn = len(cd[3] & unc)
                if nn <= bn or cd in chosen:
                    continue
                w, a, b = cd[:3]
                R = supp(cd)
                ok = True
                for d in chosen:
                    dw, da, db = d[:3]
                    if (dw == w and not (b < da or db < a)) or (dw in R and da < b <= db) or \
                            (w in supp(d) and a < db <= b):
                        ok = False
                        break
                if ok:
                    best, bn = cd, nn
            if best is None:
                break
            chosen.append(best)
            unc -= best[3]
    n_ands = sum(sf.n_and(rel[cd][1]) for cd in chosen)
    info.update(candidates=len(cands), rebuildable=len(good), by_and=hist, chosen=len(chosen), chosen_ands=n_ands,
                uncovered=len(unc), uncovered_first=sorted(unc)[:20],
                covered=int(len(relief)) - len(unc),
                chosen_list=[(cd[0], cd[1], cd[2], sf.n_and(rel[cd][1]), len(cd[3])) for cd in chosen],
                rebuild_list=[(cd[0], cd[1], cd[2], sf.n_and(rel[cd][1]), len(cd[3])) for cd in good])
    log('squeeze: chosen %d drops (%d ANDs), relief ops uncovered %d of %d' % (len(chosen), n_ands, len(unc),
                                                                             len(relief)))
    if unc or not apply or n_ands > and_budget:
        log('squeeze: no child (%s)' % ('uncovered relief ops' if unc else 'AND budget' if apply else 'dry run'))
        return lines
    # child: insert the drops and rebuilds
    nb = 1 + max([max(b) for b in c.bs if b] + [-1])
    after, before = {}, {}
    for cd in sorted(chosen, key=lambda t: t[1]):
        w, a, b = cd[:3]
        m = nb
        nb += 1
        after.setdefault(a, []).append('HMR q%d b%d' % (w, m))
        U, prog = rel[cd]
        g, _ = sf.emit(prog, U, w)
        before.setdefault(b, []).extend(g + ['Z q%d if b%d' % (w, m)])
    out = [c.lines[i] for i in c.header]
    for k in range(c.n):
        out.extend(before.get(k, []))
        out.append(c.lines[c.opl[k]])
        out.extend(after.get(k, []))
    out = relabel(out, log=log, info=info.setdefault('relabel', {}))
    return out


@register('squeeze', scope='circuit')
def _pass(lines, ctx=None, **kw):
    """Drop idle values (affine / small-function rebuild, kick paid after the rebuild) to reach width Q-1."""
    return squeeze(lines, **kw)
