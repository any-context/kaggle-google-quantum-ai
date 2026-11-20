"""hmr_early: move X-measurements (HMR q b) back to just after the last event that touches q or b (own code).

Design credit: team ThemBones, r63_inv_ghost_early.py (Apache-2.0; they move the END retire run of q18..q21).
Ours is generic: every HMR whose wire is in `wires` (None = every wire) moves back over top-level ops and whole
conditioned blocks that touch neither its wire nor its bit (an X-measurement commutes with them: same value of q
at the measurement, same outcome-phase (-1)^(b q), and nothing reads b in between).  HMRs inside a conditioned block
stay inside it (they only move within their block, never across its PUSH/POP).
Width effect only: the gate list is a permutation of the input.
"""
from __future__ import annotations

from . import register
from .kops import Circ


def hmr_early(lines: list[str], wires=None, which='all', log=None) -> list[str]:
    """which='all': every HMR of the named wires; 'first': only the first HMR of each named wire."""
    c = Circ(lines)
    W = None if wires is None else {int(str(w).lstrip('q')) for w in wires}
    ops = list(range(c.n))                     # current order of op indices
    moved = {}
    pos = {o: i for i, o in enumerate(ops)}
    seen = set()
    for h in range(c.n):
        if c.kind[h] != 'HMR':
            continue
        q, b = c.qs[h][0], c.bs[h][0]
        if W is not None and q not in W:
            continue
        if which == 'first' and q in seen:
            continue
        seen.add(q)
        i = pos[h]
        j = i
        d0 = c.depth[h]
        steps = 0
        while j > 0:
            p = ops[j - 1]
            if c.kind[p] == 'PUSH_CONDITION':
                if c.depth[p] < d0:
                    break                       # the start of our own block
            if c.kind[p] == 'POP_CONDITION':
                # a whole block at our level: hop it if it touches neither q nor b
                o = c.match[p]
                lo = pos[o]
                seg = ops[lo:j]
                if any(q in c.qs[t] or b in c.bs[t] for t in seg):
                    break
                ops[lo:j + 1] = [h] + seg
                for t, o2 in enumerate(ops[lo:j + 1]):
                    pos[o2] = lo + t
                j = lo
                steps += len(seg)
                continue
            if q in c.qs[p] or b in c.bs[p]:
                break
            ops[j - 1], ops[j] = h, p
            pos[h], pos[p] = j - 1, j
            j -= 1
            steps += 1
        if steps:
            moved[h] = steps
    assert c.header == list(range(len(c.header))), 'header lines must lead'
    hdr = [c.lines[i] for i in c.header]
    res = hdr + [c.lines[c.opl[o]] for o in ops]
    if log:
        log('hmr_early: moved %d HMRs back, %d op-steps in all' % (len(moved), sum(moved.values())))
    return res


@register('hmr_early', scope='circuit')
def _pass(lines, ctx=None, **kw):
    """Move HMRs back to just after the last touch of their wire / bit."""
    return hmr_early(lines, **kw)
