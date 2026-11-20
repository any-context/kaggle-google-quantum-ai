"""q21 edits of the K6 circuit (re-applied from maoxin123's public a4d46b17, Apache-2.0, "QCC v27"; the dead-write fix was
first published by Asterios Panoras, e46d90c3). Content-matched, on the 46Q K6 kmx text (4560ac0c, lines 3316-3427):

  1. dead write: `CCX q16 q20 q21` ... `HMR q21 bM` (q21 not touched in between) -> `HMR q21 bM` + `CZ q16 q20 if bM` at the
     CCX, the later HMR deleted. Same phase on every branch (X-basis measurement right after the Toffoli = the Toffoli's
     phase kick as a conditioned CZ), -1 Toffoli.
  2. cached AND: the pair `CCX q10 q11 q13` ... `CCX q10 q11 q13` (q10, q11 unchanged in between, q21 free after edit 1) ->
     `CCX q10 q11 q21` + `CX q21 q13` / `CX q21 q13` + `HMR q21 bN` + `CZ q10 q11 if bN`, -1 Toffoli.

Every precondition is checked on the text (raises if the window is not found); the result still needs the exact proof /
official verifier.
"""
from __future__ import annotations

import re

from . import register

_BIT = re.compile(r'\bb(\d+)\b')


def _refs(line: str) -> set[str]:
    return set(t for t in line.replace(',', ' ').split() if t[:1] == 'q' and t[1:].isdigit())


def _depth(lines):
    d, out = 0, []
    for l in lines:
        out.append(d)
        k = l.split(' ', 1)[0]
        if k == 'PUSH_CONDITION':
            d += 1
        elif k == 'POP_CONDITION':
            d -= 1
    return out


def _window(L, dep, a, window):
    # dead write: next line touching q21 must be its HMR
    d = next(i for i in range(a + 1, min(len(L), a + window)) if 'q21' in _refs(L[i]))
    m = re.fullmatch(r'HMR q21 (b\d+)', L[d].strip())
    assert m, 'next q21 use after the CCX is not an HMR: %r' % L[d]
    bM = m.group(1)
    assert dep[a] == 0 and dep[d] == 0, 'condition depth'
    assert not any(re.search(r'\b%s\b' % bM, L[i]) for i in range(a + 1, d)), 'bit read in between'
    # cached AND: two CCX q10 q11 q13 in (a, d), q10/q11 not targeted between them, q21 untouched between a and d
    pair = [i for i in range(a + 1, d) if L[i].strip() == 'CCX q10 q11 q13']
    assert len(pair) == 2, 'CCX q10 q11 q13 pair not found (%d)' % len(pair)
    b, c = pair
    assert all(dep[i] == 0 for i in range(b, c + 1)), 'conditioned op between the pair'
    assert _same_values(L[b + 1:c], ('q10', 'q11')), 'q10/q11 values differ at the two CCX'
    return a, b, c, d, bM


def _same_values(ops, wires) -> bool:
    """GF(2)-affine symbolic run over ops (CX / X exact; anything else that writes a wire makes it unknown):
    True iff every wire in `wires` ends as the same affine form it started with."""
    val = {}                                     # wire -> (frozenset of start wires, const); missing = itself
    fresh = [0]

    def get(w):
        return val.get(w, (frozenset([w]), 0))
    for l in ops:
        t = l.split()
        if not t:
            continue
        k = t[0]
        if k == 'CX' and len(t) == 3:
            (sa, ca), (sb, cb) = get(t[1]), get(t[2])
            val[t[2]] = (sa ^ sb, ca ^ cb)
        elif k == 'X' and len(t) == 2:
            sa, ca = get(t[1])
            val[t[1]] = (sa, ca ^ 1)
        elif k in ('CZ', 'Z', 'Z_POW', 'S', 'T', 'CCZ') or k.startswith(('PUSH', 'POP')):
            continue                             # diagonal: values unchanged
        else:
            for w in t[1:]:                      # conservative: every wire operand of any other op becomes unknown
                if w[:1] == 'q' and w[1:].isdigit() and not (k == 'CCX' and w != t[3]):
                    fresh[0] += 1
                    val[w] = (frozenset(['?%d' % fresh[0]]), 0)
    return all(get(w) == (frozenset([w]), 0) for w in wires)


def apply_q21(lines: list[str], window: int = 200) -> tuple[list[str], dict]:
    L = list(lines)
    dep = _depth(L)
    found = []
    for a in (i for i, l in enumerate(L) if l.strip() == 'CCX q16 q20 q21'):
        try:
            found.append(_window(L, dep, a, window))
        except (AssertionError, StopIteration):
            pass
    if len(found) != 1:
        raise AssertionError('q21 window matched %d times (want 1)' % len(found))
    a, b, c, d, bM = found[0]
    used = [int(x) for l in L for x in _BIT.findall(l)]
    bN = 'b%d' % (max(used) + 1)
    new = {a: ['HMR q21 %s' % bM, 'CZ q16 q20 if %s' % bM],
           b: ['CCX q10 q11 q21', 'CX q21 q13'],
           c: ['CX q21 q13', 'HMR q21 %s' % bN, 'CZ q10 q11 if %s' % bN],
           d: []}
    out = []
    for i, l in enumerate(L):
        out.extend(new.get(i, [l]))
    return out, dict(lines=[a + 1, b + 1, c + 1, d + 1], bits=[bM, bN], expected_toffoli_saving=2)


@register('q21_k6', scope='circuit')
def apply(lines, ctx, **opts):
    """K6 q21 dead-write fix + cached AND (maoxin a4d46b17), -2 Toffoli."""
    out, _ = apply_q21(lines)
    return out


if __name__ == '__main__':
    import json
    import sys
    src, dst = sys.argv[1:3]
    lines = open(src).read().rstrip('\n').split('\n')
    out, rep = apply_q21(lines)
    open(dst, 'w').write('\n'.join(out) + '\n')
    print(json.dumps(rep))
