"""smallfn: rebuild a value that is an exact function of a few live wires with the fewest ANDs (own code).

Design credit: team ThemBones, invsqrt_pp_smallfn.py (Apache-2.0): support search on sample lanes, exact truth
table with don't-cares (patterns that never occur), programs aff / one AND / two ANDs.

support_tt(vals, v, kmax): vals = {wire: uint64 array (all inputs, bit-sliced)}, v = target array.
    Greedy smallest support (<= kmax wires) on 4,096 sample lanes, then the exact truth table on ALL inputs.
    -> (U, tt, care) with tt / care as python ints over the 2^n patterns, or None if v is not a function of U.
synth(tt, care, n, max_and=2): cheapest program ('aff', L) | ('one', L, A, B) | ('two', L, A, B, C, D);
    a form is (mask over the n support variables, constant).
emit(prog, sup, w): kmx lines that write f into the zero wire w; support wires restored.  -> (lines, n_and)
"""
from __future__ import annotations

import itertools

import numpy as np

NLANE = 4096


class Lanes:
    """Fixed sample lanes over the valid inputs."""
    def __init__(self, valid: np.ndarray, seed=11):
        bits = np.unpackbits(valid.view(np.uint8), bitorder='little').astype(bool)
        idx = np.flatnonzero(bits)
        self.n_valid = len(idx)
        self.valid = valid
        lanes = np.sort(np.random.default_rng(seed).choice(idx, size=min(NLANE, len(idx)), replace=False))
        self.w, self.b = lanes // 64, (lanes % 64).astype(np.uint64)

    def sample(self, a: np.ndarray) -> np.ndarray:
        return ((a[self.w] >> self.b) & np.uint64(1)).astype(np.int64)


def _bits(a, valid):
    return np.unpackbits((a & valid).view(np.uint8), bitorder='little').astype(np.int64)


def support_tt(vals: dict, v: np.ndarray, lanes: Lanes, kmax=6):
    cands = [u for u, a in vals.items() if a.any()]
    if not cands:
        return None
    X = np.array([lanes.sample(vals[u]) for u in cands])
    vs = lanes.sample(v)
    sup, key = [], np.zeros(len(vs), np.int64)
    bc = None
    for _ in range(kmax):
        best, bc, bkey = None, None, None
        for t in range(len(cands)):
            if t in sup:
                continue
            k2 = key * 2 + X[t]
            c = len(set(k2[vs == 0].tolist()) & set(k2[vs == 1].tolist()))
            if bc is None or c < bc:
                best, bc, bkey = t, c, k2
        if best is None:
            break
        sup.append(best)
        key = bkey
        if bc == 0:
            break
    if bc != 0:
        return None
    U = [cands[t] for t in sup]
    valid = lanes.valid
    n = len(U)
    # exact truth table on all inputs, bit-sliced: lanes of pattern p = AND_j (u_j or not u_j)
    tt = care = 0
    pats = [valid]
    for j, u in enumerate(U):
        a1 = vals[u]
        pats = [m & ~a1 for m in pats] + [m & a1 for m in pats]     # index bit j = value of u_j
    for p, m in enumerate(pats):
        if not m.any():
            continue
        care |= 1 << p
        on = m & v
        if on.any():
            if (on ^ m).any():
                return None                     # v not a function of U on all inputs
            tt |= 1 << p
    return U, tt, care


def _form_tt(n, mask, const):
    t = 0
    for p in range(1 << n):
        if (bin(p & mask).count('1') + const) & 1:
            t |= 1 << p
    return t


def synth(tt, care, n, max_and=2):
    forms = {(m, c): _form_tt(n, m, c) & care for m in range(1 << n) for c in (0, 1)}
    aff = {}
    for k, t in forms.items():
        aff.setdefault(t, k)
    f = tt & care
    if f in aff:
        return ('aff', aff[f])
    if max_and < 1:
        return None
    nonc = [k for k in forms if k[0]]
    prods = {}
    for a, b in itertools.combinations(nonc, 2):
        if a[0] == b[0]:
            continue
        prods.setdefault(forms[a] & forms[b], (a, b))
    for p, (a, b) in prods.items():
        if f ^ p in aff:
            return ('one', aff[f ^ p], a, b)
    if max_and < 2:
        return None
    for p1, (a, b) in prods.items():
        r = f ^ p1
        for av, L in aff.items():
            p2 = r ^ av
            if p2 in prods:
                c, d = prods[p2]
                return ('two', L, a, b, c, d)
    return None


def n_and(prog) -> int:
    return {'aff': 0, 'one': 1, 'two': 2}[prog[0]]


def emit(prog, sup, w):
    n = len(sup)
    out = []

    def affine_into(form, tgt):
        m, c = form
        for j in range(n):
            if m >> j & 1:
                out.append('CX q%d q%d' % (sup[j], tgt))
        if c:
            out.append('X q%d' % tgt)

    def expose(cur, form, avoid):
        """make some support wire p != avoid hold the affine form; cur[j] = (mask, const) held by wire j."""
        m, c = form
        # elimination: write m as XOR of cur masks
        piv = []
        for j in range(n):
            v, tg = cur[j][0], 1 << j
            for pb, pv, pt in piv:
                if v >> pb & 1:
                    v ^= pv; tg ^= pt
            if v:
                piv.append((v.bit_length() - 1, v, tg))
        t, comb = m, 0
        for pb, pv, pt in piv:
            if t >> pb & 1:
                t ^= pv; comb ^= pt
        assert t == 0
        js = sorted((j for j in range(n) if comb >> j & 1), key=lambda j: j == avoid)
        p = js[0]
        assert p != avoid
        seq = []
        for j in js[1:]:
            seq.append('CX q%d q%d' % (sup[j], sup[p]))
            cur[p] = (cur[p][0] ^ cur[j][0], cur[p][1] ^ cur[j][1])
        if cur[p][1] != c:
            seq.append('X q%d' % sup[p])
            cur[p] = (cur[p][0], cur[p][1] ^ 1)
        return p, seq

    def product(a, b):
        cur = [(1 << j, 0) for j in range(n)]
        pa, sa = expose(cur, a, None)
        pb, sb = expose(cur, b, pa)
        out.extend(sa + sb)
        out.append('CCX q%d q%d q%d' % (sup[pa], sup[pb], w))
        out.extend(reversed(sb))
        out.extend(reversed(sa))
    k = prog[0]
    affine_into(prog[1], w)
    if k in ('one', 'two'):
        product(prog[2], prog[3])
    if k == 'two':
        product(prog[4], prog[5])
    return out, n_and(prog)
