"""Measure-first pass (own code; idea credited to manwithacat / James Barlow qhdl_measure_first and arsen123's
qcc-public-frontier audit, both Apache-2.0; the identity is also in our older text tool tools/dqi_measure_first.py).

Rewrite, at every site where it is exact:

    CCX a b t   (op p)            HMR t m        (op p)
    ...  (nothing touches t,  =>  CZ a b if m    (op p+1)
          nothing touches m)      ...
    HMR t m     (op h)            (op h removed)

Why it is exact: on a basis state the CCX leaves t ^ ab on t; the HMR at h records m and applies the phase
(-1)^(m (t ^ ab)) = (-1)^(m t) (-1)^(m ab).  Measuring at p gives (-1)^(m t) and resets t; the m-conditioned CZ at the
CCX's own position gives (-1)^(m ab) on the same a, b.  t is untouched in (p, h), so its later state is |0> either
way; m is untouched in (p, h), so moving its write earlier is invisible.  One Toffoli-like op less a site, op count
unchanged (CCX -> HMR + CZ_IF, HMR at h removed).

Site conditions checked here: op p is an unconditioned CCX (0x31) with target t; op h is an unconditioned HMR (0x50)
on t; the last op touching t before h is p; no op in (p, h) reads or writes bit m; the condition-stack depth
(PUSH_CONDITION / POP_CONDITION) is 0 at p and at h (so the moved HMR is not placed under a condition).

Implementation: vectorised over the whole .kmb (85M ops in ~1 min, peak ~6 GB): one sorted key array
(qubit << 27 | op) for last-touch, one (bit << 27 | op) for the bit window, then a slice-based stream rebuild.
"""
from __future__ import annotations

import numpy as np

from .. import kmb as K

SHIFT = 27  # op indices < 2**27 (134M)


def _op_index_of_class(ops, mask_fn):
    return np.flatnonzero(mask_fn(ops)).astype(np.int64)


def find_sites(k: K.Kmb, log=print):
    ops = k.ops
    n = len(ops)
    assert n < (1 << SHIFT)
    cls = ops & 0x30
    i3 = np.flatnonzero(cls == 0x30).astype(np.int64)
    i2 = np.flatnonzero(cls == 0x20).astype(np.int64)
    i1 = np.flatnonzero(cls == 0x10).astype(np.int64)
    # --- last touch per qubit: sorted keys qubit<<SHIFT | op
    keys = np.concatenate([
        (k.s['qqq0'].astype(np.int64) << SHIFT) | i3, (k.s['qqq1'].astype(np.int64) << SHIFT) | i3,
        (k.s['qqq2'].astype(np.int64) << SHIFT) | i3,
        (k.s['qq0'].astype(np.int64) << SHIFT) | i2, (k.s['qq1'].astype(np.int64) << SHIFT) | i2,
        (k.s['q0'].astype(np.int64) << SHIFT) | i1])
    keys.sort(kind='stable')
    # HMR ops (unconditioned)
    hmr_sel = ops[i1] == K.HMR
    h_ops = i1[hmr_sel]
    h_q = k.s['q0'][hmr_sel].astype(np.int64)
    hk = (h_q << SHIFT) | h_ops
    pos = np.searchsorted(keys, hk)
    assert np.all(keys[pos] == hk)
    prev = keys[np.maximum(pos - 1, 0)]
    ok = (pos > 0) & ((prev >> SHIFT) == h_q)
    p_ops = prev & ((1 << SHIFT) - 1)
    ok &= ops[p_ops] == K.CCX
    del keys, prev, pos
    cand = np.flatnonzero(ok)
    # target slot check: qqq2 of op p is t
    j3 = np.searchsorted(i3, p_ops[cand])
    ok_t = k.s['qqq2'][j3].astype(np.int64) == h_q[cand]
    cand, j3 = cand[ok_t], j3[ok_t]
    log(f'measure_first: {len(h_ops)} HMR, {int(ok.sum())} with a CCX as last touch, {len(cand)} with CCX target = t')
    # --- condition depth at p and h
    delta = np.zeros(n, dtype=np.int8)
    delta[ops == K.PUSH_CONDITION] = 1
    delta[ops == K.POP_CONDITION] = -1
    depth_after = np.cumsum(delta, dtype=np.int32)
    depth_before = depth_after - delta
    del delta, depth_after
    P = p_ops[cand]
    H = h_ops[cand]
    d_ok = (depth_before[P] == 0) & (depth_before[H] == 0)
    del depth_before
    # --- bit m of the HMR
    ib = np.flatnonzero((ops & 0x40) != 0).astype(np.int64)
    ic = np.flatnonzero((ops & 0x80) != 0).astype(np.int64)
    hb = np.searchsorted(ib, H)
    assert np.all(ib[hb] == H)
    M = k.s['b0'][hb].astype(np.int64)
    bkeys = np.concatenate([(k.s['b0'].astype(np.int64) << SHIFT) | ib, (k.s['bc'].astype(np.int64) << SHIFT) | ic])
    bkeys.sort()
    lo = np.searchsorted(bkeys, (M << SHIFT) | (P + 1))
    hi = np.searchsorted(bkeys, (M << SHIFT) | H)
    b_ok = hi == lo
    del bkeys
    sites = []
    refused = dict(depth=int((~d_ok).sum()), bit=int((d_ok & ~b_ok).sum()))
    for c, j, p, h, m, good in zip(cand.tolist(), j3.tolist(), P.tolist(), H.tolist(), M.tolist(),
                                   (d_ok & b_ok).tolist()):
        if not good:
            continue
        a, b, t = int(k.s['qqq0'][j]), int(k.s['qqq1'][j]), int(k.s['qqq2'][j])
        sites.append(dict(p=p, h=h, a=a, b=b, t=t, m=m))
    log(f'measure_first: {len(sites)} sites, refused {refused}')
    return sites, refused


def apply_sites(k: K.Kmb, sites) -> K.Kmb:
    """Rebuild the streams with every site rewritten (sites must be disjoint in their p / h positions)."""
    ops = k.ops
    # edits: position -> replacement op records (None = delete). An op record = (code, qubits, b0, bc).
    edits = {}
    for s in sites:
        assert s['p'] not in edits and s['h'] not in edits
        edits[s['p']] = [(K.HMR, (s['t'],), s['m'], None), (K.CZ | K.IF, (s['a'], s['b']), None, s['m'])]
        edits[s['h']] = []
    order = sorted(edits)
    names = ('qqq0', 'qqq1', 'qqq2', 'qq0', 'qq1', 'q0', 'b0', 'bc')
    cls = ops & 0x30
    # running stream cursors
    cur = dict(op=0, c3=0, c2=0, c1=0, cb=0, cc=0)
    out_ops, out = [], {nm: [] for nm in names}

    def copy_until(e):
        a = cur['op']
        seg = ops[a:e]
        n3 = int(np.count_nonzero((seg & 0x30) == 0x30)); n2 = int(np.count_nonzero((seg & 0x30) == 0x20))
        n1 = int(np.count_nonzero((seg & 0x30) == 0x10)); nb = int(np.count_nonzero(seg & 0x40))
        nc = int(np.count_nonzero(seg & 0x80))
        out_ops.append(seg)
        for nm, key, cnt in (('qqq0', 'c3', n3), ('qqq1', 'c3', n3), ('qqq2', 'c3', n3), ('qq0', 'c2', n2),
                             ('qq1', 'c2', n2), ('q0', 'c1', n1), ('b0', 'cb', nb), ('bc', 'cc', nc)):
            out[nm].append(k.s[nm][cur[key]:cur[key] + cnt])
        for key, cnt in (('c3', n3), ('c2', n2), ('c1', n1), ('cb', nb), ('cc', nc)):
            cur[key] += cnt
        cur['op'] = e

    def skip_one():
        t = int(ops[cur['op']])
        c = t & 0x30
        assert (t & 0x7F) != K.Z_POW and t != K.INFO_TAG
        if c == 0x30: cur['c3'] += 1
        elif c == 0x20: cur['c2'] += 1
        elif c == 0x10: cur['c1'] += 1
        if t & 0x40: cur['cb'] += 1
        if t & 0x80: cur['cc'] += 1
        cur['op'] += 1

    def emit(code, qs, b0, bc):
        out_ops.append(np.array([code], np.uint8))
        slots = {3: ('qqq0', 'qqq1', 'qqq2'), 2: ('qq0', 'qq1'), 1: ('q0',)}[len(qs)]
        assert (code & 0x30) == {3: 0x30, 2: 0x20, 1: 0x10}[len(qs)]
        for nm, q in zip(slots, qs):
            out[nm].append(np.array([q], np.uint32))
        assert (b0 is not None) == bool(code & 0x40) and (bc is not None) == bool(code & 0x80)
        if b0 is not None: out['b0'].append(np.array([b0], np.uint32))
        if bc is not None: out['bc'].append(np.array([bc], np.uint32))

    for e in order:
        copy_until(e)
        skip_one()
        for rec in edits[e]:
            emit(*rec)
    copy_until(len(ops))
    new_s = {nm: np.concatenate(out[nm]).astype('<u4') for nm in names}
    return K.Kmb(k.num_qubits, k.num_bits, k.registers_raw, k.num_registers, np.concatenate(out_ops), new_s,
                 k.angles_raw, k.tag_ends, k.tag_chars, meta=dict(k.meta))


def run(k: K.Kmb, max_rounds: int = 1, log=print):
    """Apply the pass; with max_rounds > 1 rescan until no site is left. Returns (new kmb, info)."""
    info = dict(rounds=[])
    for r in range(max_rounds):
        sites, refused = find_sites(k, log=log)
        info['rounds'].append(dict(sites=len(sites), refused=refused,
                                   ops=[[s['p'], s['h'], s['a'], s['b'], s['t'], s['m']] for s in sites]))
        if not sites:
            break
        k = apply_sites(k, sites)
    return k, info
