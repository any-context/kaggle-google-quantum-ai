#!/usr/bin/env python3
"""Re-derive ThemBones' FC18-M9 device (cfg "_fc18m9" -> ~/qcc/ws/invsqrt_fc/s18/cub/m9dev.json), which the generator
dataset references but does not ship.

Method = the team's own tools, re-implemented on our full-domain simulator (gen_invsqrt.tests.sim):
  invsqrt_fc_s18m9frame.py: simulate the emitted circuit on ALL inputs up to row 24's digit-23 X-measurement (HMR on
      the generator's `top` wire, bit m9) and tabulate the measured wire against the 16 role wires v0..v6, d, t0..t7;
  invsqrt_fc_s18m9q.py: with the three affine forms fixed (from invsqrt_fc18_patch_m9.py's docstring:
      L1 = v4^d, L2 = v4^v5^t7^d^1, L3 = v3^v4), solve top = Q + L1 L2 L3 for the quadratic Q by GF(2) elimination over
      the reached patterns (free variables 0, back substitution), verify on every pattern, emit the device in role names.
The wire roles come from an emit with a dummy device and FC18_M9DBG=1 ("FC18-M9 wires: top .. d .. v [..] tgt [..]").

    .venv/bin/python src/gen_invsqrt/tb39_m9dev.py EMIT.kmx 'top=36,d=37,v=15..21,t=12,13,14,26,30,34,32,28' OUT.json
        [--order wire|role]     (spec input order; m9frame lists the support in wire order -> default wire)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen_invsqrt.tests import sim as S  # noqa: E402

FORMS = ('v4^d', 'v4^v5^t7^d^1', 'v3^v4')


def parse_roles(spec: str) -> dict:
    out = {}
    for part in spec.split(';') if ';' in spec else [spec]:
        pass
    # format: top=36,d=37,v=15..21,t=12,13,14,...
    toks = spec.replace(' ', '').split(',')
    key = None
    vals: dict[str, list[int]] = {}
    for t in toks:
        if '=' in t:
            key, t = t.split('=')
            vals[key] = []
        if '..' in t:
            a, b = map(int, t.split('..'))
            vals[key] += list(range(a, b + 1))
        else:
            vals[key].append(int(t))
    out['top'] = vals['top'][0]
    out['d'] = vals['d'][0]
    for j, w in enumerate(vals['v']):
        out['v%d' % j] = w
    for j, w in enumerate(vals['t'][:8]):
        out['t%d' % j] = w
    return out


def find_hmr(lines, top: int):
    """the HMR on `top` that is followed (within 13 lines) by a CCZ under its bit (the device's gated CCZ)."""
    hits = []
    for i, l in enumerate(lines):
        t = l.split()
        if t[:2] == ['HMR', 'q%d' % top]:
            b = t[2]
            if any(w.startswith('CCZ') and w.endswith('if ' + b) for w in lines[i + 1:i + 14]):
                hits.append(i)
    if len(hits) != 1:
        raise SystemExit('expected one device HMR on q%d, found %s' % (top, hits))
    return hits[0]


def derive(kmx: str, roles: dict, order: str = 'wire', forms=FORMS, min_terms: bool = False) -> dict:
    lines = Path(kmx).read_text().split('\n')
    li = find_hmr(lines, roles['top'])
    ops, src = S.parse(lines)
    k = src.index(li)
    sim = S.Sim(ops, hmr='zero', phase=False)
    for i in range(k):
        sim.step(i)
    names = [r for r in roles if r != 'top']
    if order == 'wire':
        names.sort(key=lambda r: roles[r])
    elif order == 'vdt':   # v0..v6, d, t0..t7 (the term order of Diana's v155 m9form.json)
        names.sort(key=lambda r: ('vdt'.index(r[0]), int(r[1:] or 0)))
    n = len(names)
    valid = np.unpackbits(sim.valid.view(np.uint8), bitorder='little').astype(bool)
    cols = [np.unpackbits(sim.q[roles[r]].view(np.uint8), bitorder='little')[valid].astype(np.int64) for r in names]
    tg = np.unpackbits(sim.q[roles['top']].view(np.uint8), bitorder='little')[valid].astype(np.int64)
    key = np.zeros(len(tg), np.int64)
    for j, c in enumerate(cols):
        key |= c << j
    o = np.argsort(key, kind='stable')
    ks, ts = key[o], tg[o]
    st = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    mx, mn = np.maximum.reduceat(ts, st), np.minimum.reduceat(ts, st)
    if not np.array_equal(mx, mn):
        raise SystemExit('the measured wire is NOT a function of the 16 role wires')
    rows = list(zip(ks[st].tolist(), mn.tolist()))
    idx = {r: j for j, r in enumerate(names)}

    def form(s):
        ws, kk = [], 0
        for t in s.split('^'):
            if t == '1':
                kk ^= 1
            else:
                ws.append(idx[t])
        return ws, kk
    Ls = [form(f) for f in forms]
    mons = [()] + [(j,) for j in range(n)] + list(itertools.combinations(range(n), 2))
    eq = []
    for p, y in rows:
        b = [(p >> j) & 1 for j in range(n)]
        prod = 1
        for ws, kk in Ls:
            prod &= (sum(b[j] for j in ws) + kk) & 1
        vec = 0
        for i, m in enumerate(mons):
            if all(b[j] for j in m):
                vec |= 1 << i
        eq.append((vec, (y ^ prod) & 1))
    piv = {}
    for vec, rhs in eq:
        while vec:
            h = vec.bit_length() - 1
            if h not in piv:
                piv[h] = (vec, rhs)
                break
            pv, pr = piv[h]
            vec ^= pv
            rhs ^= pr
        else:
            if rhs:
                raise SystemExit('NOT quadratic after the product')
    q = 0
    for h in sorted(piv):
        pv, pr = piv[h]
        low = pv & ((1 << h) - 1)
        if pr ^ (bin(low & q).count('1') & 1):
            q |= 1 << h
    for vec, rhs in eq:
        assert (bin(vec & q).count('1') & 1) == rhs
    if min_terms:   # pick the solution with the fewest CZ (then Z) terms in the coset q + null space
        fr = [i for i in range(len(mons)) if i not in piv]
        basis = []
        for f in fr:
            z = 1 << f
            for h in sorted(piv):
                pv, _ = piv[h]
                low = pv & ((1 << h) - 1)
                if bin(low & z).count('1') & 1:
                    z |= 1 << h
            assert all((bin(vec & z).count('1') & 1) == 0 for vec, _ in eq)
            basis.append(z)
        best = None
        for m in range(1 << len(basis)):
            qq = q
            for j, z in enumerate(basis):
                if (m >> j) & 1:
                    qq ^= z
            nq = sum(1 for i in range(len(mons)) if (qq >> i) & 1 and len(mons[i]) == 2)
            nl = sum(1 for i in range(len(mons)) if (qq >> i) & 1 and len(mons[i]) == 1)
            if best is None or (nq, nl) < best[0]:
                best = ((nq, nl), qq)
        q = best[1]
    terms = [mons[i] for i in range(len(mons)) if (q >> i) & 1]
    R = lambda j: names[j]  # noqa: E731
    free = len(mons) - len(piv)
    return dict(forms=[[[R(j) for j in ws], kk] for ws, kk in Ls],
                quad=[[R(m[0]), R(m[1])] for m in terms if len(m) == 2],
                lin=[R(m[0]) for m in terms if len(m) == 1],
                const=int(() in terms), spec='re-derived by gen_invsqrt/tb39_m9dev.py from %s line %d (order %s)' % (
                    Path(kmx).name, li + 1, order), rows=len(rows), free_monomials=free)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kmx')
    ap.add_argument('roles')
    ap.add_argument('out')
    ap.add_argument('--order', default='wire', choices=('wire', 'role', 'vdt'))
    ap.add_argument('--forms', default=','.join(FORMS),
                    help='the three affine forms L1,L2,L3 (default: ThemBones\' docstring forms; Diana v155 uses '
                         '"v4^v5^d^t7^1,v3^v4,v3^d")')
    ap.add_argument('--min-terms', action='store_true',
                    help='choose the free monomials to minimise the CZ then Z count (default: free monomials 0)')
    a = ap.parse_args()
    dev = derive(a.kmx, parse_roles(a.roles), a.order, forms=tuple(a.forms.split(',')), min_terms=a.min_terms)
    Path(a.out).write_text(json.dumps(dev, indent=1) + '\n')
    print('device: %d CZ, %d Z, sign %d; rows %d; free monomials %d' % (
        len(dev['quad']), len(dev['lin']), dev['const'], dev['rows'], dev['free_monomials']))
    print(json.dumps(dev))


if __name__ == '__main__':
    main()
