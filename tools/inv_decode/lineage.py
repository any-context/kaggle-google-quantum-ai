"""inv_decode.lineage -- family test by stage-internal values (own code).

    lineage.py TARGET.kmx A.kmx B.kmx [--step 10] [--names a,b] [--out lineage.json]

Every distinct wire value of TARGET (every STEP ops, HMR outcomes 0 so values are deterministic) is classified by
membership in the GF(2) affine span of the state of circuit A / circuit B at ANY of their checkpoints: both / A-only /
B-only / neither.  Common mathematical values (normalised n, the 8-bit root, ...) land in 'both'; only values that
one family produces and the other does not discriminate.

Soundness: screening runs on a domain subset (all x < 8192, i.e. every k >= 4 class complete, + 128 random 64-input
words) with a 256-coordinate projection.  A negative there is a negative on the full domain (subset); every screening
positive is re-checked exactly on the screening domain and every one-family positive on the FULL domain
(3,133,452 inputs) at its matched op.  Result json: per value {op, wire, a, b} (matched op or -1, full-domain).
Used by build/gen/inv-q37-gen (P32X 8befe348 vs TB39 c639a045 and P28).
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from gen_invsqrt.tests.sim import MAXX, Sim, parse  # noqa: E402

NWF = (MAXX + 63) // 64


def screen_words(seed: int = 11):
    rng = np.random.default_rng(seed)
    W = np.unique(np.concatenate([np.arange(128), rng.choice(np.arange(128, NWF), 128, replace=False)]))
    proj = np.sort(rng.choice(len(W) * 64, 256, replace=False))
    return W, proj


def record(ops, step, word_idx=None):
    S = Sim(ops, seed=1, hmr='zero', phase=False, word_idx=word_idx)
    cps, st = [], []
    for i in range(len(ops) + 1):
        if i % step == 0 or i == len(ops):
            cps.append(i); st.append(S.q.copy())
        if i < len(ops):
            S.step(i)
    return np.array(cps), np.array(st), S.valid.copy()


def project(st, proj):
    bits = np.unpackbits(st.view(np.uint8), axis=-1, bitorder='little')[..., proj]
    return np.ascontiguousarray(np.packbits(bits, axis=-1, bitorder='little')).view(np.uint64)


def rref(rows):
    """rows: iterable of uint64 vectors -> list of (word, bit, row) in reduced row echelon form (GF(2))."""
    piv = []
    for v in rows:
        v = v.copy()
        for (w, b, r) in piv:
            if (v[w] >> np.uint64(b)) & np.uint64(1):
                v ^= r
        nz = np.flatnonzero(v)
        if len(nz) == 0:
            continue
        w = nz[0]; b = int(v[w]).bit_length() - 1
        for t in range(len(piv)):
            pw, pb, pr = piv[t]
            if (pr[w] >> np.uint64(b)) & np.uint64(1):
                piv[t] = (pw, pb, pr ^ v)
        piv.append((w, b, v))
    return piv


def member(piv, V):
    """V (m, words) -> bool (m,): row of V in the span of piv."""
    R = V.copy()
    for (w, b, r) in piv:
        sel = ((R[:, w] >> np.uint64(b)) & np.uint64(1)).astype(bool)
        R[sel] ^= r
    return ~R.any(axis=1)


def _pyint_basis(rows):
    B = {}
    for r in rows:
        for p in sorted(B, reverse=True):
            if (r >> p) & 1:
                r ^= B[p]
        if r:
            B[r.bit_length() - 1] = r
    return B


def _pyint_in(B, r):
    for p in sorted(B, reverse=True):
        if (r >> p) & 1:
            r ^= B[p]
    return r == 0


def classify(target, refs, step=10, seed=11, log=print):
    W, proj = screen_words(seed)
    ops_t = parse(Path(target).read_text().split('\n'))[0]
    cps, st, valid = record(ops_t, step, W)
    onep = project(valid[None], proj)[0]
    seen = {}
    for ci, op in enumerate(cps):
        for w in range(st.shape[1]):
            v = st[ci, w]
            if not v.any() or (v == valid).all():
                continue
            c = v if not (v[0] & np.uint64(1)) else (v ^ valid)
            seen.setdefault(c.tobytes(), (int(op), w, c))
    keys = list(seen)
    full = np.array([seen[k][2] for k in keys]); V = project(full, proj)
    log(f'target distinct values {len(keys)}')
    hits = {}
    for name, path in refs.items():
        ops_r = parse(Path(path).read_text().split('\n'))[0]
        rc, rs, _ = record(ops_r, step, W)
        Rp = project(rs, proj)
        hit = np.full(len(keys), -1)
        for ci in range(len(rc)):
            m = member(rref(np.vstack([Rp[ci], onep[None]])), V) & (hit < 0)
            if not m.any():
                continue
            B = _pyint_basis([int.from_bytes(rs[ci, w].tobytes(), 'little') for w in range(rs.shape[1])]
                             + [int.from_bytes(valid.tobytes(), 'little')])
            for j in np.flatnonzero(m):
                if _pyint_in(B, int.from_bytes(full[j].tobytes(), 'little')):
                    hit[j] = rc[ci]
        hits[name] = hit
        log(f'{name}: in-span values (screen) {int((hit >= 0).sum())}')
    res = [{'op': seen[k][0], 'wire': int(seen[k][1]), **{n: int(hits[n][j]) for n in refs}} for j, k in enumerate(keys)]
    # full-domain confirmation of one-family positives
    names = list(refs)
    sel = [i for i, r in enumerate(res) if sum(r[n] >= 0 for n in names) == 1]
    need = collections.defaultdict(list)
    for i in sel:
        need[res[i]['op']].append(i)
    vals = {}
    for op, S in _walk(ops_t, need):
        for i in need[op]:
            vals[i] = S.q[res[i]['wire']].copy()
    for name, path in refs.items():
        ops_r = parse(Path(path).read_text().split('\n'))[0]
        pts = collections.defaultdict(list)
        for i in sel:
            if res[i][name] >= 0:
                pts[res[i][name]].append(i)
        for op, S in _walk(ops_r, pts):
            piv = rref(list(S.q) + [S.valid])
            for i in pts[op]:
                if not member(piv, vals[i][None])[0]:
                    res[i][name] = -1          # screening false positive (rare inputs)
    log(f'one-family values confirmed on the full domain: {sum(1 for i in sel if any(res[i][n] >= 0 for n in names))}'
        f' of {len(sel)}')
    return res


def _walk(ops, points):
    S = Sim(ops, seed=1, hmr='zero', phase=False)
    j = 0
    for p in sorted(set(points)):
        while j < p:
            S.step(j); j += 1
        yield p, S


def summary(res, names, bins, labels):
    C = collections.defaultdict(collections.Counter)
    for r in res:
        s = next(labels[i] for i in range(len(labels)) if bins[i] <= r['op'] < bins[i + 1])
        C[s][''.join(n[0].upper() if r[n] >= 0 else '-' for n in names)] += 1
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target'); ap.add_argument('a'); ap.add_argument('b')
    ap.add_argument('--names', default='a,b'); ap.add_argument('--step', type=int, default=10)
    ap.add_argument('--out', default='lineage.json')
    o = ap.parse_args()
    na, nb = o.names.split(',')
    res = classify(o.target, {na: o.a, nb: o.b}, o.step)
    json.dump(res, open(o.out, 'w'))
    C = collections.Counter(''.join('1' if r[n] >= 0 else '0' for n in (na, nb)) for r in res)
    print(f'both {C["11"]}  {na}-only {C["10"]}  {nb}-only {C["01"]}  neither {C["00"]}')


if __name__ == '__main__':
    main()
