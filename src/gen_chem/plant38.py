"""plant38: give the dead cells of the word table values that make engine38 loaders cheaper (own code, 2026-12-01).

Background (build/evo46/xor-plant/NOTES.md). In the 3|8 view (a = l' + 8 hp) an address-only loader for
delta_k costs about 4 + creations + products, and creations = dim span{A_j, B_j} mod the free high' functions.
The A_j, B_j are the coordinates of the mixed columns F_hp (hp = 1..152), so every linear relation

    sum_{hp in S} F_hp = 0     with   XOR_{hp in S} hp = 0        (S a set of full columns 1..151)

puts all A_j, B_j into one more hyperplane that does not contain a free function (x3, h0..h6 are the bits of hp):
one creation fewer. A dead cell (free_cells.dead_cells) may hold any value, so relations can be planted exactly:
the metrics of the table do not change.

Planting one relation is a GF(2) linear system. Choose a group G of columns whose dead cells are still unused;
unknowns = the allowed changes of the dead cells in G (changes that keep every separable output relation of the
two loaders that see the cell) and a combination mu of the frozen columns; equations =
sum_{G} F_hp(x) + sum_{frozen} mu_hp F_hp = 0 and the XOR condition (8 bits). Columns of G are frozen afterwards.

    cd src && ../.venv/bin/python -m gen_chem.plant38 IN.npz OUT.npz --slots 14 [--own k|k-1|both] [--report R.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from gen_chem import free_cells as fc

J, BROT = 5, 7
NOUT = J * BROT
NA = 1219
NHP = 153               # hp = 0..152, hp = 152 has l' = 0, 1, 2


# ------------------------------------------------------------------------------------------- small GF(2) helpers
class Elim:
    """GF(2) span of ints with the combination of every row (pivot = top bit)."""

    def __init__(self):
        self.rows = {}

    def reduce(self, v, comb=0):
        while v:
            p = v.bit_length() - 1
            r = self.rows.get(p)
            if r is None:
                return v, comb
            v ^= r[0]
            comb ^= r[1]
        return 0, comb

    def add(self, v, comb=0):
        v, comb = self.reduce(v, comb)
        if v:
            self.rows[v.bit_length() - 1] = (v, comb)
            return True
        return False

    def dim(self):
        return len(self.rows)


def nullspace(vecs, n):
    """basis of {x in F2^n : sum_i x_i vecs[i] = 0} (ints over the n inputs)."""
    e = Elim()
    out = []
    for i, v in enumerate(vecs):
        r, comb = e.reduce(v, 1 << i)
        if r:
            e.rows[r.bit_length() - 1] = (r, comb)
        else:
            out.append(comb)
    return out


# ------------------------------------------------------------------------------------------- table views
def delta_ints(words, k):
    """(NA,) python ints: 35-bit delta_k(a), bit 7 j + b."""
    W = np.asarray(words, dtype=np.int64)
    B = W[:, J * k:J * k + J]
    if k:
        B = B ^ W[:, J * k - J:J * k]
    out = [0] * NA
    for a in range(NA):
        v = 0
        for j in range(J):
            v |= int(B[a, j]) << (BROT * j)
        out[a] = v
    return out


def mixed_columns(D):
    """F[hp] for hp = 0..152: int with bit (o * 7 + l' - 1) = mixed part of output o at (l', hp); F[0] = 0.
    hp = 152 has only l' = 1, 2 (other cells 0)."""
    F = [0] * NHP
    d00 = D[0]
    for hp in range(1, NHP):
        base = 8 * hp
        d0h = D[base]
        v = 0
        for lp in range(1, 8):
            a = base + lp
            if a >= NA:
                break
            m = D[a] ^ d0h ^ D[lp] ^ d00                 # 35-bit
            o = 0
            while m:
                if m & 1:
                    v |= 1 << (o * 7 + lp - 1)
                m >>= 1
                o += 1
        F[hp] = v
    return F


def out_kernel(D):
    """basis of {c : c . delta is separable in 3|8} as 35-bit ints."""
    # mixed vector of output o over the cells (l', hp)
    vec = [0] * NOUT
    d00 = D[0]
    idx = 0
    for hp in range(1, NHP):
        base = 8 * hp
        for lp in range(1, 8):
            a = base + lp
            if a >= NA:
                break
            m = D[a] ^ D[base] ^ D[lp] ^ d00
            o = 0
            while m:
                if m & 1:
                    vec[o] |= 1 << idx
                m >>= 1
                o += 1
            idx += 1
    return nullspace(vec, NOUT)


def effect(lp, e):
    """change of F[hp] when delta(l', hp) changes by the 35-bit e (hp >= 1)."""
    v = 0
    o = 0
    lps = range(1, 8) if lp == 0 else (lp,)
    while e:
        if e & 1:
            for x in lps:
                v |= 1 << (o * 7 + x - 1)
        e >>= 1
        o += 1
    return v


def free_vectors(words, dead, batch, kernels):
    """allowed changes of the dead cells of `batch`: {(a, j): [35-bit e, ...]} with c . e = 0 for every relation c
    of the loaders that see the cell (kernels: list of relation bases)."""
    rel = [c for K in kernels for c in K]
    out = {}
    for a in range(NA):
        for j in range(J):
            if not dead[a, J * batch + j]:
                continue
            rows = [(c >> (BROT * j)) & 127 for c in rel]
            # nullspace of the relation rows inside the 7 bits of word j
            e = Elim()
            for r in rows:
                e.add(r)
            piv = set(e.rows)
            basis = []
            for b in range(BROT):
                if b in piv:
                    continue
                x = 1 << b                              # free bit b = 1, solve the pivots (top-down rows)
                for p in sorted(e.rows):
                    r = e.rows[p][0]
                    if bin(r & x & ~(1 << p)).count("1") & 1:
                        x |= 1 << p
                basis.append(x << (BROT * j))
            # check
            for x in basis:
                assert all(bin(c & x).count("1") % 2 == 0 for c in rel)
            if basis:
                out[(a, j)] = basis
    return out


HP_BITS = 8


def moments(hp, quad=True):
    """the 8 bits of hp and (quad) the 28 products of two of them: a relation whose support has XOR of these = 0
    is orthogonal to the free high' functions and to every quadratic monomial engine38 puts in its first window."""
    v = hp
    if quad:
        n = HP_BITS
        for i in range(8):
            for j in range(i + 1, 8):
                if (hp >> i & 1) and (hp >> j & 1):
                    v |= 1 << n
                n += 1
    return v


def est_creations(F, quad=True):
    """dim(row space of the mixed matrix over hp = 1..152 + free functions + quadratic monomials) - 8: the number
    of high' functions a loader has to create when its first window holds every quadratic monomial."""
    rows = {}
    nrow = max(v.bit_length() for v in F) if any(F) else 0
    vecs = []
    for r in range(nrow):
        v = 0
        for hp in range(1, NHP):
            if F[hp] >> r & 1:
                v |= 1 << hp
        if v:
            vecs.append(v)
    free = []
    for b in range(HP_BITS + (28 if quad else 0)):
        v = 0
        for hp in range(1, NHP):
            if moments(hp, quad) >> b & 1:
                v |= 1 << hp
        free.append(v)
    e = Elim()
    for v in free[:HP_BITS]:
        e.add(v)
    nf = e.dim()
    for v in free[HP_BITS:] + vecs:
        e.add(v)
    return e.dim() - nf


def col_rank(F, upto=152):
    e = Elim()
    return sum(1 for hp in range(1, upto) if e.add(F[hp]))


# ------------------------------------------------------------------------------------------- sign gauge
M75 = (1 << 75) - 1


def gauge_basis(tree_edges, gfrom):
    """exact sign gauge elements (free_cells.sign_gauge: bit e = sin flip, bit 75 + e = cos flip of edge e) that
    negate no word of a batch < gfrom and leave batch 0 untouched. A word changes as
    w -> (-1)^(s ^ c) w + 64 c (mod 128); the decoded vector keeps its direction (global sign only)."""
    G = fc.sign_gauge(tree_edges)
    cons = []
    low = (1 << (J * gfrom)) - 1
    for g in G:
        n, c = (g & M75) ^ (g >> 75), g >> 75
        cons.append((n & low) | ((c & ((1 << J) - 1)) << 75))
    out = []
    for comb in nullspace(cons, len(G)):
        g = 0
        for i in range(len(G)):
            if comb >> i & 1:
                g ^= G[i]
        out.append(g)
    return out


def _bits75(x):
    return np.array([(x >> t) & 1 for t in range(75)], dtype=np.int64)


def gauge_vectors(words, k, hp, G, kernels):
    """column gauge vectors of slot k: every gauge element of G applied to the 8 addresses of column hp.
    Kept: combinations that leave every output relation of every loader separable (the relation value changes by
    the same bit on the whole column) and have independent effects on F_hp of slot k.
    Returns [(changes [(a, t, xor7)], effect)]."""
    addrs = list(range(8 * hp, min(8 * hp + 8, NA)))
    Wc = np.asarray(words[addrs], dtype=np.int64)                      # (n, 75)
    recs = []
    for g in G:
        s, c = _bits75(g & M75), _bits75(g >> 75)
        n = s ^ c
        W2 = (np.where(n[None, :] == 1, -Wc, Wc) + 64 * c[None, :]) % 128
        Dw = Wc ^ W2                                                   # (n, 75) 7-bit xors
        viol = 0
        nb = 0
        for kk in range(1, 15):
            dd = Dw[:, J * kk:J * kk + J] ^ Dw[:, J * kk - J:J * kk]
            ints = [sum(int(dd[i, j]) << (BROT * j) for j in range(J)) for i in range(len(addrs))]
            for cc in kernels[kk]:
                p0 = bin(cc & ints[0]).count("1") & 1
                for x in ints[1:]:
                    if (bin(cc & x).count("1") & 1) != p0:
                        viol |= 1 << nb
                    nb += 1
        dd = Dw[:, J * k:J * k + J] ^ Dw[:, J * k - J:J * k]
        eff = 0
        for i, a in enumerate(addrs):
            v = sum(int(dd[i, j]) << (BROT * j) for j in range(J))
            if v:
                eff ^= effect(a & 7, v)
        recs.append((viol, eff, Dw))
    out = []
    E = Elim()
    for comb in nullspace([r[0] for r in recs], len(recs)):
        eff = 0
        Dw = np.zeros_like(Wc)
        for i in range(len(recs)):
            if comb >> i & 1:
                eff ^= recs[i][1]
                Dw ^= recs[i][2]
        if E.add(eff):
            ch = [(addrs[i], int(t), int(Dw[i, t])) for i, t in zip(*np.nonzero(Dw))]
            out.append((ch, eff))
    return out


# ------------------------------------------------------------------------------------------- planting
class Slot:
    """free vectors of one loader: dead cells of the batches in `own` and (gauge_from is not None) column gauge
    vectors that negate only batches >= gauge_from. Every free vector = (changes [(a, t, xor7)], effect on F_hp)."""

    def __init__(self, words, dead, k, own, tree_edges=None, gauge_from=None, log=print):
        self.k = k
        self.log = log
        self.words = np.asarray(words, dtype=np.int64).copy()
        self.dead = dead
        self.own = [b for b in own if 0 <= b < 15]
        self.D = delta_ints(self.words, k)
        self.F = mixed_columns(self.D)
        kernels = {kk: out_kernel(delta_ints(self.words, kk)) for kk in range(1, 15)}
        self.kernels = kernels
        self.fv = {}                                    # hp -> list of (changes, effect)
        for b in self.own:
            ks = [kernels[b]] + ([kernels[b + 1]] if b + 1 < 15 else [])
            for (a, j), basis in free_vectors(self.words, dead, b, ks).items():
                hp, lp = a >> 3, a & 7
                if hp == 0 or hp >= 152:
                    continue
                for e in basis:
                    self.fv.setdefault(hp, []).append(([(a, J * b + j, (e >> (BROT * j)) & 127)], effect(lp, e)))
        self.ngauge = 0
        if gauge_from is not None:
            G = gauge_basis(tree_edges, gauge_from)
            for hp in range(1, 152):
                gv = gauge_vectors(self.words, k, hp, G, kernels)
                self.ngauge += len(gv)
                if gv:
                    self.fv.setdefault(hp, []).extend(gv)

    def plant(self, min_free=1, order="rich", max_group=151, quad=True, prune=True, seed=None):
        """greedy relation planting on a copy. Returns (words, relations).
        order: 'rich' / 'poor' (number of free vectors) or 'rand' (poor first with seeded noise).
        prune: after a group solves, columns are dropped again (richest first) while the system stays solvable,
        so their free vectors remain for later relations."""
        import random as _random
        fv = self.fv
        words = self.words.copy()
        F = list(self.F)
        U = [hp for hp in fv if len(fv[hp]) >= min_free]
        if order == "rich":
            U.sort(key=lambda h: (-len(fv[h]), h))
        elif order == "poor":
            U.sort(key=lambda h: (len(fv[h]), h))
        else:
            rng = _random.Random(seed)
            U.sort(key=lambda h: (len(fv[h]) * (1 + 0.6 * rng.random()), h))
        frozen = [hp for hp in range(1, 152) if hp not in set(U)]
        rels = []
        W_F = NOUT * 7                                   # 245 bits of F, then the moment bits of hp
        aug = lambda hp: F[hp] | (moments(hp, quad) << W_F)

        def solve(G, E0, nfz):
            E = Elim()
            E.rows = dict(E0.rows)
            rhs = 0
            xs = []
            for hp in G:
                rhs ^= aug(hp)
                for i, t in enumerate(fv[hp]):
                    E.add(t[1], 1 << (nfz + len(xs)))
                    xs.append((hp, i))
            r, comb = E.reduce(rhs)
            return (comb, xs) if r == 0 else None

        pool = list(U)
        while pool:
            E0 = Elim()
            for i, hp in enumerate(frozen):
                E0.add(aug(hp), 1 << i)
            nfz = len(frozen)
            # shortest solvable prefix (incremental)
            E = Elim()
            E.rows = dict(E0.rows)
            G = []
            rhs = 0
            nx = 0
            ok = False
            for hp in pool[:max_group]:
                G.append(hp)
                rhs ^= aug(hp)
                for t in fv[hp]:
                    E.add(t[1], 1 << (nfz + nx))
                    nx += 1
                if E.reduce(rhs)[0] == 0:
                    ok = True
                    break
            if not ok:
                break
            if prune and len(G) > 1:
                for hp in sorted(G, key=lambda h: -len(fv[h])):
                    if len(G) == 1:
                        break
                    G2 = [h for h in G if h != hp]
                    if solve(G2, E0, nfz) is not None:
                        G = G2
            solved, xs = solve(G, E0, nfz)
            for n, (hp, i) in enumerate(xs):
                if solved >> (nfz + n) & 1:
                    ch, eff = fv[hp][i]
                    for a, t, x in ch:
                        words[a, t] ^= x
                    F[hp] ^= eff
            mu = [frozen[i] for i in range(nfz) if solved >> i & 1]
            S = sorted(G + mu)
            tot = 0
            xr = 0
            for hp in S:
                tot ^= F[hp]
                xr ^= moments(hp, quad)
            assert tot == 0 and xr == 0, "planted relation does not hold"
            rels.append(S)
            frozen += G
            gs = set(G)
            pool = [h for h in pool if h not in gs]
        # the incremental F must equal the table's
        assert mixed_columns(delta_ints(words, self.k))[1:152] == F[1:152], "effect bookkeeping is wrong"
        return words, rels


def plant_slot(words, dead, k, own, tree_edges=None, gauge_from=None, log=print, grid=None, nrand=4):
    """best of a small grid of (min_free, order); returns (words, info) or None."""
    s = Slot(words, dead, k, own, tree_edges=tree_edges, gauge_from=gauge_from, log=log)
    if not s.fv:
        return None
    best = None
    grid = grid or ([(m, "poor", None) for m in (1, 3, 6, 10, 15, 20)] + [(1, "rich", None)]
                    + [(m, "rand", sd) for m in (1, 6, 12) for sd in range(nrand)])
    for min_free, order, seed in grid:
        w2, rels = s.plant(min_free=min_free, order=order, seed=seed)
        F2 = mixed_columns(delta_ints(w2, k))
        cr = est_creations(F2)
        info = dict(k=k, own=list(own), gauge_from=gauge_from, min_free=min_free, order=order, relations=len(rels),
                    est_creations=cr, col_rank=col_rank(F2), nfree=sum(len(v) for v in s.fv.values()),
                    ngauge=s.ngauge, ncols=len(s.fv))
        if best is None or cr < best[1]["est_creations"]:
            best = (w2, info)
    # every output relation of every loader must survive
    for kk in range(1, 15):
        assert len(out_kernel(delta_ints(best[0], kk))) >= len(s.kernels[kk]), f"lost an output relation at k{kk}"
    return best


PLANS = {
    # slot -> (own batches, gauge_from); loaders are processed in ascending order
    "own": {k: ([k], None) for k in range(1, 15)},
    "wired": {2: ([1, 2], None), 3: ([3], None), 4: ([4], None), 6: ([5, 6], None), 8: ([7, 8], None),
              9: ([9], None), 10: ([10], None), 12: ([11, 12], None), 13: ([13], None), 14: ([14], None)},
    "wired+gauge": {2: ([1, 2], 1), 3: ([3], 3), 4: ([4], 4), 6: ([5, 6], 5), 8: ([7, 8], 7), 9: ([9], 9),
                    10: ([10], 10), 12: ([11, 12], 11), 13: ([13], 13), 14: ([14], 14)},
}


def plant_table(d, plan, log=print, nrand=4):
    words = np.asarray(d["angle_words"], dtype=np.int64)
    edges = d["tree_edges"]
    dead = fc.dead_cells(words, edges)
    infos = []
    for k in sorted(plan):
        own, gfrom = plan[k]
        res = plant_slot(words, dead, k, own, tree_edges=edges, gauge_from=gfrom, log=log, nrand=nrand)
        if res is None:
            continue
        words, info = res
        infos.append(info)
        log(f"k{k}: {info}")
    assert np.array_equal(fc.dead_cells(words, edges), dead), "the dead pattern changed"
    assert np.array_equal(words[:, :J], np.asarray(d["angle_words"], dtype=np.int64)[:, :J]), "batch 0 changed"
    return words, infos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("out")
    ap.add_argument("--plan", default="wired+gauge", choices=sorted(PLANS))
    ap.add_argument("--slots", type=int, nargs="*", help="restrict the plan to these loaders")
    ap.add_argument("--report")
    ap.add_argument("--nrand", type=int, default=4, help="random column orders per min_free value")
    a = ap.parse_args()
    d = dict(np.load(a.npz))
    plan = PLANS[a.plan]
    if a.slots:
        plan = {k: v for k, v in plan.items() if k in a.slots}
    words, infos = plant_table(d, plan, log=lambda *x: print(*x, flush=True), nrand=a.nrand)
    print("relations", sum(i["relations"] for i in infos), {i["k"]: i["relations"] for i in infos})
    d["angle_words"] = words.astype(d["angle_words"].dtype)
    np.savez(a.out, **d)
    if a.report:
        Path(a.report).write_text(json.dumps(infos, indent=1))


if __name__ == "__main__":
    main()
