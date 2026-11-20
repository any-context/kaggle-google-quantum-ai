"""leaf19 pass (own code): replace every provably clean 20-Toffoli GF(2^6) inverse leaf by the 19-Toffoli leaf.

Idea and the 19-Toffoli block: manwithacat "HW-31" history-cached GF(2^6) inverse (vqcc-hedge-wizardry, Apache-2.0);
our earlier port onto the 890-Q line: build/evo39/public-sweep (3 extra sites with an R prefix). Templates
(templates/leaf20_template.txt, 718 ops; templates/leaf19_template.txt, 1058 ops) use the roles of that port:
inputs q852..q857, outputs q858..q863, helpers q865..q874, record bits b49780..b49782.

Exactness:
1. Block level (checked at import by tests and at run time by `prove_templates`): over all 64 inputs and all HMR
   outcome vectors, with outputs + helpers at 0, both blocks give the same basis state on all 22 wires and the same
   phase, independent of the outcomes (blocks.block_function). Both leave inputs, put x^-1 on the outputs and
   return helpers to 0.
2. Site level (content match on the generated circuit, never by position alone): the 718 op codes match and the
   operand labels match the template by one injective relabelling; the condition depth is 0 at the site; every
   output / helper wire is clean at entry: its last touch before the site is an R or an unconditioned HMR at depth 0,
   or it is a never-touched non-input wire (>= 840). Helpers that the old leaf itself resets with R as its first
   touch on that wire (roles 865..872) may be unproven: the new block is then prefixed with R on them (the old
   block does exactly that first). Record bits: after the block, the first access of each of the 3 bits must be a
   write (HMR) or none, so their final values are unobservable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import blocks as B, kmb as K

DATA = Path(__file__).resolve().parents[1] / 'templates'
NIN = 840


def templates():
    old = B.parse_kmx((DATA / 'leaf20_template.txt').read_text())
    new = B.parse_kmx((DATA / 'leaf19_template.txt').read_text())
    return old, new


def prove_templates(old, new):
    ws = sorted({q for r in old + new for q in r[1]})
    ins = [f'q{i}' for i in range(852, 858)]
    so, po = B.block_function(old, ws, ins)
    sn, pn = B.block_function(new, ws, ins)
    assert (so == sn).all() and (po == pn).all(), 'leaf templates differ'
    return dict(wires=len(ws), equal=True)


def _r_first_roles(old):
    first = {}
    for c, qs, *_ in old:
        for q in qs:
            first.setdefault(q, c)
    return {q for q, c in first.items() if c == 0x12}


def find_sites(k: K.Kmb, old, log=print):
    ops = k.ops
    pat = bytes(c for c, *_ in old)
    buf = ops.tobytes()
    hits, p = [], buf.find(pat)
    while p >= 0:
        hits.append(p)
        p = buf.find(pat, p + 1)
    log(f'leaf19: {len(hits)} op-code matches of the 718-op leaf')
    if not hits:
        return [], dict(matches=0)
    idx = K.operand_index(ops)
    delta = np.zeros(len(ops) + 1, np.int32)
    delta[1:][ops == K.PUSH_CONDITION] = 1
    delta[1:][ops == K.POP_CONDITION] = -1
    depth = np.cumsum(delta)               # depth[j] = depth before op j
    roles_in = {f'q{i}' for i in range(852, 858)}
    rfirst = _r_first_roles(old)
    sites, refused = [], dict(labels=0, depth=0, dirty=0, bits=0)
    for p in hits:
        recs = B.decode(k, p, p + len(old), idx)
        m = B.match_labels(old, recs)
        if m is None:
            refused['labels'] += 1
            continue
        qm, bm = m
        if depth[p] != 0:
            refused['depth'] += 1
            continue
        sites.append(dict(p=p, qm=qm, bm=bm))
    # clean-at-entry: last touch of each non-input role before p
    need = {}
    for s in sites:
        for role, w in s['qm'].items():
            if role not in roles_in:
                need.setdefault(w, []).append(s['p'])
    last = _last_touch(k, idx, depth, need)
    bneed = {}
    for s in sites:
        for b in s['bm'].values():
            bneed.setdefault(b, []).append(s['p'] + len(old))
    nextb = _next_bit_access(k, idx, bneed)
    good = []
    for s in sites:
        prefix, ok = [], True
        for role, w in sorted(s['qm'].items()):
            if role in roles_in:
                continue
            kind = last[(w, s['p'])]
            clean = kind in ('R', 'HMR0') or (kind == 'never' and w >= NIN)
            if not clean:
                if role in rfirst:
                    prefix.append((0x12, (w,), None, None))
                else:
                    ok = False
        if not ok:
            refused['dirty'] += 1
            continue
        if any(nextb[(b, s['p'] + len(old))] == 'read' for b in s['bm'].values()):
            refused['bits'] += 1
            continue
        s['prefix'] = prefix
        good.append(s)
    log(f'leaf19: {len(good)} sites ({sum(1 for s in good if s["prefix"])} with an R prefix), refused {refused}')
    return good, refused


def _last_touch(k, idx, depth, need):
    """need: wire -> list of op positions; returns {(wire, pos): 'R' | 'HMR0' | 'never' | 'other'}."""
    out = {}
    ops = k.ops
    i3, i2, i1, _, _ = idx
    cls = ops & 0x30
    pos3 = np.flatnonzero(cls == 0x30); pos2 = np.flatnonzero(cls == 0x20); pos1 = np.flatnonzero(cls == 0x10)
    for w, plist in need.items():
        t = np.concatenate([pos3[(k.s['qqq0'] == w) | (k.s['qqq1'] == w) | (k.s['qqq2'] == w)],
                            pos2[(k.s['qq0'] == w) | (k.s['qq1'] == w)], pos1[k.s['q0'] == w]])
        t.sort()
        for p in plist:
            j = np.searchsorted(t, p) - 1
            if j < 0:
                out[(w, p)] = 'never'
                continue
            q = int(t[j]); c = int(ops[q])
            if c == 0x12 and depth[q] == 0:
                out[(w, p)] = 'R'
            elif c == 0x50 and depth[q] == 0:
                out[(w, p)] = 'HMR0'
            else:
                out[(w, p)] = 'other'
    return out


def _next_bit_access(k, idx, need):
    """need: bit -> list of positions; {(bit, pos): 'write' | 'read' | 'none'} for the first access at >= pos."""
    ops = k.ops
    ib = np.flatnonzero((ops & 0x40) != 0)
    ic = np.flatnonzero((ops & 0x80) != 0)
    out = {}
    for b, plist in need.items():
        wr = ib[k.s['b0'] == b]; rd = ic[k.s['bc'] == b]
        for p in plist:
            jw = np.searchsorted(wr, p); jr = np.searchsorted(rd, p)
            nw = wr[jw] if jw < len(wr) else None
            nr = rd[jr] if jr < len(rd) else None
            if nr is None:
                out[(b, p)] = 'write' if nw is not None else 'none'
            elif nw is None or nr <= nw:   # a read at the same op as a write reads first (conditioned HMR)
                out[(b, p)] = 'read'
            else:
                out[(b, p)] = 'write'
    return out


def run(k: K.Kmb, log=print):
    old, new = templates()
    proof = prove_templates(old, new)
    sites, refused = find_sites(k, old, log=log)
    edits = {}
    for s in sites:
        edits[s['p']] = (s['p'] + len(old), s['prefix'] + B.relabel(new, s['qm'], s['bm']))
    if edits:
        k = B.splice(k, edits)
    return k, dict(sites=len(sites), refused=refused, proof=proof,
                   ops=[[s['p'], len(s['prefix'])] for s in sites])
