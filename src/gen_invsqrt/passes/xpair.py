"""xpair: delete pairs `X q ... X q` (both unconditioned, in the same condition-block instance) with no op in between
that touches q (own code; design credit team ThemBones, inv_i39_xpair.py, Apache-2.0).

X X = I on q and the ops in between do not act on q (no control, no target, no diagonal, no measurement), so the
state, the phase and the Toffoli count are unchanged; q is no longer busy over the span, which can lower the width.
"""
from __future__ import annotations

from . import register
from .kops import Circ


def xpair(lines: list[str], log=None) -> list[str]:
    c = Circ(lines)
    open_x = {}                  # wire -> (op index, block instance id)
    inst, stack, nxt = 0, [], 1
    drop = set()
    for k in range(c.n):
        kd = c.kind[k]
        if kd == 'PUSH_CONDITION':
            stack.append(inst); inst = nxt; nxt += 1
            continue
        if kd == 'POP_CONDITION':
            inst = stack.pop()
            continue
        if kd == 'X' and not c.bs[k]:
            q = c.qs[k][0]
            o = open_x.pop(q, None)
            if o is not None and o[1] == inst:
                drop.update((o[0], k))
                continue
            open_x[q] = (k, inst)
            continue
        for q in c.qs[k]:
            open_x.pop(q, None)
    dl = {c.opl[k] for k in drop}
    if log:
        log('xpair: removed %d X pairs' % (len(drop) // 2))
    return [l for i, l in enumerate(c.lines) if i not in dl]


@register('xpair', scope='circuit')
def _pass(lines, ctx=None, **kw):
    """Remove X..X pairs with no touch of the wire in between."""
    return xpair(lines, **kw)
