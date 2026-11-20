"""relabel: time-dependent wire relabelling to the minimum width by interval colouring (own code).

Design credit: team ThemBones, inv_i39_relabel.py / invsqrt_fk_relabel.py (Apache-2.0), in particular the
multi-outcome busy rule.

1. Busy segments.  The unit is a top-level event (one op, or one whole conditioned block = one macro op touching
   every wire used inside it).  A wire opens a segment at the first event that touches it and closes it at the
   first touching event after which it is zero on EVERY input (all 3,133,452 x) under all four HMR outcome
   settings at once: outcomes all 0, all 1, random seed 1, random seed 2 (tests/sim.py; the single-outcome rule
   is unsound for the outcome-1 paths).  Register wires (REGISTER / APPEND_TO_REGISTER) are busy from op 0; open
   segments run to the last op.
2. Colouring.  Each register keeps its own label for its first and its last segment (x in, x out).  All other
   segments, sorted by (start, end), get the lowest label free over their whole span (first fit; optimal for
   interval graphs up to the pinned register segments).  The peak overlap of the segments is a lower bound for
   any relabelling under this busy rule; the pass reports both.
3. Rewrite: every qN token of an op is replaced by the label of the segment of N that contains the op.
The output is the same circuit up to a time-dependent wire permutation applied where the old wire is |0>.
"""
from __future__ import annotations

import bisect
import re

from . import register
from .kops import Circ, sims, MODES

_QT = re.compile(r'\bq(\d+)\b')


def segments(c: Circ, modes=MODES):
    ops, S = sims(c, phase=False, modes=modes)
    regs = set(c.regs)
    open_ = {q: 0 for q in regs}
    segs = []
    for a, b, ws in c.macro():
        for q in ws:
            open_.setdefault(q, a)
        for s in S:
            for k in range(a, b + 1):
                s.step(k)
        for q in ws:
            if q in open_ and not any(s.q[q].any() for s in S):
                segs.append((q, open_.pop(q), b))
    end = c.n - 1
    for q, s0 in open_.items():
        segs.append((q, s0, end))
    return segs


def peak_overlap(segs) -> int:
    ev = sorted([(s, 1) for _, s, _ in segs] + [(e + 1, -1) for _, _, e in segs])
    cur = pk = 0
    for _, d in ev:
        cur += d
        pk = max(pk, cur)
    return pk


def colour(segs, regs):
    first, last = {}, {}
    for seg in segs:
        q, s, e = seg
        if q in regs:
            if q not in first or s < first[q][1]:
                first[q] = seg
            if q not in last or e > last[q][2]:
                last[q] = seg
    lab = {}
    taken = {}                                     # label -> sorted list of (s, e)
    for seg in set(first.values()) | set(last.values()):
        lab[seg] = seg[0]
        taken.setdefault(seg[0], []).append((seg[1], seg[2]))
    for v in taken.values():
        v.sort()

    def free(l, s, e):
        iv = taken.get(l, ())
        k = bisect.bisect_left(iv, (s, -1))
        if k < len(iv) and iv[k][0] <= e:
            return False
        if k > 0 and iv[k - 1][1] >= s:
            return False
        return True
    for seg in sorted((g for g in segs if g not in lab), key=lambda t: (t[1], t[2])):
        _, s, e = seg
        l = 0
        while not free(l, s, e):
            l += 1
        bisect.insort(taken.setdefault(l, []), (s, e))
        lab[seg] = l
    return lab


def relabel(lines: list[str], log=None, modes=MODES, info=None) -> list[str]:
    c = Circ(lines)
    segs = segments(c, modes)
    lab = colour(segs, set(c.regs))
    by = {}
    for (q, s, e), l in lab.items():
        by.setdefault(q, []).append((s, e, l))
    for v in by.values():
        v.sort()
    starts = {q: [t[0] for t in v] for q, v in by.items()}

    def L(q, i):
        v = by[q]
        k = bisect.bisect_right(starts[q], i) - 1
        s, e, l = v[k]
        if not (s <= i <= e):
            raise AssertionError('wire q%d used outside its segments at op %d' % (q, i))
        return l
    out = list(c.lines)
    for k, li in enumerate(c.opl):
        if c.qs[k]:
            out[li] = _QT.sub(lambda m: 'q%d' % L(int(m.group(1)), k), c.lines[li])
    used = 1 + max(lab.values())
    pk = peak_overlap(segs)
    if info is not None:
        info.update(wires_before=c.nq, peak_busy=pk, labels_after=used, segments=len(segs))
    if log:
        log('relabel: wires %d -> %d labels (peak busy %d, %d segments)' % (c.nq, used, pk, len(segs)))
    return out


@register('relabel', scope='circuit')
def _pass(lines, ctx=None, **kw):
    """Relabel wires to the peak busy width (interval colouring, 4-outcome busy rule)."""
    return relabel(lines, **kw)
