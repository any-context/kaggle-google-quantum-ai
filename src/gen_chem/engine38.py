"""engine38: own Eq. 72 compliant chem loader engine in the 3|8 view, compiled from the angle words only.

Own code (2026-11-24, build/gen/gen-chem-engine/NOTES.md). No public loader circuit or product plan is read: the input is
the word table (`angle_words`) and the slot k; the output is an address-only (z-linear) XOR oracle for
delta[k] = batch[k] ^ batch[k-1] (batch[-1] = 0).

Geometry. Address a = l' + 8 hp, low' = bits {0,1,2} (8 points), high' = (bit 3, h) (153 columns, hp = 152 has the
3 cells l' = 0, 1, 2). A word bit f is split f = low'(l') + high'(hp) + mixed(l', hp); the mixed part
m(l', hp) = f + f(0, hp) + f(l', 0) + f(0, 0) lives on l' = 1..7 (L = F2^7) and hp = 1..152.

Cost model (pure 3|8 engine). Workspace = 4 low' ANDs (x0x1, x0x2, x1x2, x0x1x2: every low' function is then a
linear form) + a sliding window of at most 78 high' caches (128 - 11 selection - 35 words - 4). A product
(y1 + A)(y2 + B) (y low', A, B high' forms over the window) has mixed part y1 (x) B + y2 (x) A. Every AND is fanned out
to the words; the output layer is re-solved exactly on all 1219 addresses. Toffolis = 4 + creations + products,
creations >= dim span{A_j, B_j} mod the 9 free functions (const, x3, h0..h6), which is 143 here.

Decomposition (the R view). Choose a basis O of the mixed output span (|O| = 30 for the kept slots). Column h of the
target tensor is F_h in O (x) L (|O| x 7 bits); R = span{F_h : h < 151} (dim 151; the partial column hp = 152 only
constrains l' = 1, 2). Products with output-use vectors c_j and low pairs Y_j = <y1_j, y2_j> realise the target iff
    R  subset of  V = sum_j c_j (x) Y_j      (and F_151 in V + {cells l' >= 3}),
then A_j[h], B_j[h] are read off column by column (one GF(2) solve per column). So the product count is the number of
"pieces" c (x) Y needed to cover R. `decompose` grows V greedily: S = R + V, a piece has waste w = dim(piece mod S)
and must be independent mod V; zero-waste pieces are found exactly (kernel of c -> rho_S(c (x) y1), rho_S(c (x) y2) for
all 2667 Y), waste-1 / waste-2 pieces are chosen by a potential (number of Y with a zero-waste piece afterwards) among
candidates drawn with a fixed seed. P = (r + total waste) / 2.

Schedule. Products in decomposition order; before each product its A, B cosets are created (one AND each: u . v = c
mod W, u random in the window, v solved linearly) and when the window is full the direction needed latest
(subspace Belady: largest prefix of the future needs whose span meets the window in a proper subspace) is
released by measurement (phase = quadratic form over the remaining window, CZ / Z only). Builder, release and the
output layer are gen_chem.retime38's.

    cd src && ../.venv/bin/python -m gen_chem.engine38 WORDS.npz K OUT.kmb [--seed S] [--ncand N]
"""
from __future__ import annotations

import argparse
import json
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from gen_chem import dewire as dw
from gen_chem import retime38 as rt

NA = dw.NA
NH = rt.NH
CAP_H = rt.QCAP - rt.WS0 - rt.NLOW          # 78


# ------------------------------------------------------------------------------------------- target tensor
def targets(words: np.ndarray, k: int) -> list:
    return [x ^ y for x, y in zip(dw.batch_tts(words, k), dw.batch_tts(words, k - 1))]


def tt_bits(tt: int) -> np.ndarray:
    b = np.frombuffer(tt.to_bytes((NA + 7) // 8, "little"), dtype=np.uint8)
    return np.unpackbits(b, bitorder="little")[:NA]


def mixed_of(tt: int) -> np.ndarray:
    """7 x 152 mixed part (rows l' = 1..7, cols hp = 1..152; cells l' >= 3 at hp = 152 are 0 = don't care)."""
    v = tt_bits(tt)
    M = np.zeros((8, 153), np.uint8)
    a = np.arange(NA)
    M[a & 7, a >> 3] = v
    m = (M ^ M[0:1] ^ M[:, 0:1] ^ M[0, 0])[1:, 1:].copy()
    m[2:, 151] = 0
    return m


class Tensor38:
    def __init__(self, words, k):
        self.k = k
        self.target = targets(words, k)
        self.mx = [mixed_of(t) for t in self.target]
        e = rt.Elim()
        self.O = []
        for i, m in enumerate(self.mx):
            if e.add(self._mvec(m)):
                self.O.append(i)
        self.nO = len(self.O)
        self.n = 7 * self.nO
        self.cols = []
        for h in range(152):
            v = 0
            for oi, o in enumerate(self.O):
                for l in range(7):
                    if self.mx[o][l, h]:
                        v |= 1 << (oi * 7 + l)
            self.cols.append(v)
        self.mask151 = sum(3 << (oi * 7) for oi in range(self.nO))     # l' = 1, 2 cells of column hp = 152

    @staticmethod
    def _mvec(m):
        return int.from_bytes(np.packbits(m.flatten(), bitorder="little").tobytes(), "little")

    def ten(self, c, y):
        v = 0
        oi = 0
        while c:
            if c & 1:
                v |= y << (oi * 7)
            c >>= 1
            oi += 1
        return v


# ------------------------------------------------------------------------------------------- decomposition
YS = [(a, b) for a in range(1, 128) for b in range(a + 1, 128) if (a ^ b) > b]


def kernel(vecs):
    rows = {}
    out = []
    for i, v in enumerate(vecs):
        comb = 1 << i
        while v:
            p = v.bit_length() - 1
            r = rows.get(p)
            if r is None:
                rows[p] = (v, comb)
                break
            v ^= r[0]
            comb ^= r[1]
        if not v:
            out.append(comb)
    return out


def _comb(row, c):
    v = 0
    i = 0
    while c:
        if c & 1:
            v ^= row[i]
        c >>= 1
        i += 1
    return v


def _copy(E: rt.Elim) -> rt.Elim:
    E2 = rt.Elim()
    E2.rows = dict(E.rows)
    E2.n = E.n
    return E2


class Decomposer:
    def __init__(self, T: Tensor38, seed=0, ncand=8, log=print, zw_pot=0, zw_deficit=60):
        self.T = T
        self.rng = random.Random(seed)
        self.ncand = ncand
        self.log = log
        self.zw_pot = zw_pot            # > 0: zero-waste piece chosen by lookahead among zw_pot candidates
        self.zw_deficit = zw_deficit    # ... once the deficit is at most this

    def n_zero_pieces(self, S, V):
        """lookahead potential: number of distinct low pairs Y that still carry a zero-waste piece."""
        zw = self.zero_waste(self.rho(S), self.rho(V))
        return len({(a, b) for _, a, b in zw})

    def rho(self, E):
        T = self.T
        base = [[E.reduce(1 << (oi * 7 + l))[0] for l in range(7)] for oi in range(T.nO)]
        tab = [None] * 128
        for y in range(1, 128):
            row = []
            for oi in range(T.nO):
                v = 0
                for l in range(7):
                    if y >> l & 1:
                        v ^= base[oi][l]
                row.append(v)
            tab[y] = row
        return tab

    def zero_waste(self, rS, rV):
        n = self.T.n
        out = []
        for (a, b) in YS:
            K = kernel([x | (y << n) for x, y in zip(rS[a], rS[b])])
            if not K:
                continue
            if len(K) <= 6:
                cands = []
                for m in range(1, 1 << len(K)):
                    c = 0
                    for i in range(len(K)):
                        if m >> i & 1:
                            c ^= K[i]
                    cands.append(c)
            else:
                cands = K
            for c in cands:
                va, vb = _comb(rV[a], c), _comb(rV[b], c)
                if va and vb and va != vb:
                    out.append((c, a, b))
        return out

    def n_zero_y(self, S):
        rS = self.rho(S)
        n = self.T.n
        return sum(1 for (a, b) in YS if kernel([x | (y << n) for x, y in zip(rS[a], rS[b])]))

    def run(self, stages=None):
        """stages: list of target subspaces (lists of vectors) covered in turn; default [R]."""
        T = self.T
        R = T.cols[:151]
        stages = list(stages or []) + [R]
        self.r = rt.span_of(R).dim()
        V = rt.Elim()
        pieces = []
        self.stage_ends = []
        for tgt in stages:
            S = _copy(V)
            for v in tgt:
                S.add(v)
            self._cover(S, V, pieces)
            self.stage_ends.append(len(pieces))
        self.V = V
        return pieces

    def _cover(self, S, V, pieces):
        T = self.T
        t0 = time.time()
        while S.dim() > V.dim():
            rS, rV = self.rho(S), self.rho(V)
            zw = self.zero_waste(rS, rV)
            if zw:
                if self.zw_pot and len(zw) > 1 and S.dim() - V.dim() <= self.zw_deficit:
                    cand = [zw[self.rng.randrange(len(zw))] for _ in range(self.zw_pot)]

                    def pot0(t):
                        V2 = _copy(V)
                        V2.add(T.ten(t[0], t[1]))
                        V2.add(T.ten(t[0], t[2]))
                        return self.n_zero_pieces(S, V2)
                    c, a, b = max(cand, key=pot0)
                else:
                    c, a, b = zw[self.rng.randrange(len(zw))]
                w = 0
            else:
                w1 = []
                for y1 in range(1, 128):
                    for c in kernel(rS[y1]):
                        for y2 in range(1, 128):
                            if y2 == y1 or not _comb(rS[y2], c):
                                continue
                            va, vb = _comb(rV[y1], c), _comb(rV[y2], c)
                            if va and vb and va != vb:
                                w1.append((c, y1, y2))
                if w1:
                    cand = [w1[self.rng.randrange(len(w1))] for _ in range(self.ncand)]
                    w = 1
                else:
                    cand = [(self.rng.randrange(1, 1 << T.nO),) + YS[self.rng.randrange(len(YS))]
                            for _ in range(self.ncand)]

                    def indep(t):
                        V2 = _copy(V)
                        return V2.add(T.ten(t[0], t[1])) and V2.add(T.ten(t[0], t[2]))
                    cand = [t for t in cand if indep(t)] or [t for t in (
                        (self.rng.randrange(1, 1 << T.nO),) + YS[self.rng.randrange(len(YS))]
                        for _ in range(64 * self.ncand)) if indep(t)][:1]
                    w = 2

                def pot(t):
                    S2 = _copy(S)
                    S2.add(T.ten(t[0], t[1]))
                    S2.add(T.ten(t[0], t[2]))
                    return self.n_zero_y(S2)
                c, a, b = max(cand, key=pot)
            for y in (a, b):
                S.add(T.ten(c, y))
                assert V.add(T.ten(c, y))
            pieces.append((c, a, b, w))
            if w or len(pieces) % 16 == 0:
                self.log(f"  P={len(pieces)} waste {w} deficit {S.dim() - V.dim()} codim {T.n - S.dim()} "
                         f"{time.time() - t0:.0f}s")


# ------------------------------------------------------------------------------------------- high' parts
def solve_highs(T: Tensor38, pieces, early=(), W1=None):
    """A_j, B_j (153-bit high' vectors, bit hp, A(0) = 0) with sum_j c_j (x) (y1 B_j + y2 A_j) = F_h for every h.
    early: piece indices whose A, B must lie in span(W1) (153-bit vectors incl. the free functions); their values at
    the partial column hp = 152 are fixed accordingly and the masked column-151 system is solved for the rest."""
    if early:
        return _solve_highs_early(T, pieces, list(early), W1)
    vecs = []
    for c, y1, y2, _ in pieces:
        vecs += [T.ten(c, y1), T.ten(c, y2)]
    E = rt.Elim()
    for v in vecs:
        assert E.add(v), "pieces not independent"
    Em = rt.Elim()
    for v in vecs:
        Em.add(v & T.mask151)
    P = len(pieces)
    A = [0] * P
    B = [0] * P
    for h in range(152):
        if h < 151:
            r, comb = E.reduce(T.cols[h])
        else:
            r, comb = Em.reduce(T.cols[h] & T.mask151)
            # Em labels are positions in vecs (all added, possibly dependent: labels = insertion index)
        if r:
            raise RuntimeError(f"column {h} not covered")
        for i in range(2 * P):
            if comb >> i & 1:
                j, s = divmod(i, 2)
                if s == 0:
                    B[j] |= 1 << (h + 1)
                else:
                    A[j] |= 1 << (h + 1)
    return A, B


def _solve_highs_early(T, pieces, early, W1):
    P = len(pieces)
    vecs = []
    for c, y1, y2, _ in pieces:
        vecs += [T.ten(c, y1), T.ten(c, y2)]
    E = rt.Elim()
    for v in vecs:
        assert E.add(v), "pieces not independent"
    A = [0] * P
    B = [0] * P
    for h in range(151):
        r, comb = E.reduce(T.cols[h])
        if r:
            raise RuntimeError(f"column {h} not covered")
        for i in range(2 * P):
            if comb >> i & 1:
                j, s_ = divmod(i, 2)
                if s_ == 0:
                    B[j] |= 1 << (h + 1)
                else:
                    A[j] |= 1 << (h + 1)
    # restriction map W1 -> hp < 152 must be injective; complete early A, B at hp = 152 from W1
    lo = (1 << 152) - 1
    Er = rt.Elim()
    for w in W1:
        Er.add(w & lo)
    fixed = {}
    for j in early:
        for s_, X in ((0, B), (1, A)):
            r, comb = Er.reduce(X[j] & lo)
            if r:
                raise RuntimeError(f"early piece {j}: high part not in W1 on hp < 152")
            full = 0
            for i in range(len(W1)):
                if comb >> i & 1:
                    full ^= W1[i]
            fixed[2 * j + s_] = full >> 152 & 1
    # masked column-151 system with the fixed coefficients moved to the right-hand side
    rhs = T.cols[151] & T.mask151
    for i, bit in fixed.items():
        if bit:
            rhs ^= vecs[i] & T.mask151
    free_idx = [i for i in range(2 * P) if i not in fixed]
    Em = rt.Elim()
    for i in free_idx:
        Em.add(vecs[i] & T.mask151)
    r, comb = Em.reduce(rhs)
    if r:
        raise RuntimeError("partial column not solvable with the early constraints")
    coef = dict(fixed)
    for t, i in enumerate(free_idx):
        coef[i] = comb >> t & 1
    for i, bit in coef.items():
        if bit:
            j, s_ = divmod(i, 2)
            if s_ == 0:
                B[j] |= 1 << 152
            else:
                A[j] |= 1 << 152
    return A, B


def product_tts(pieces, A, B):
    out = []
    for (c, y1, y2, _), a, b in zip(pieces, A, B):
        fa = rt.l2tt((y1 << 1) & 0xFF) ^ rt.h2tt(a)
        fb = rt.l2tt((y2 << 1) & 0xFF) ^ rt.h2tt(b)
        out.append((fa, fb, a, b))
    return out


# ------------------------------------------------------------------------------------------- schedule + emit
class Scheduler:
    def __init__(self, prods, target, seed=0, cap=CAP_H, n_anchor=12, log=print):
        self.prods = prods
        self.target = target
        self.rng = random.Random(seed)
        self.cap = cap
        self.log = log
        self.freev = [v for _, v in rt.free_h()]
        self.b = rt.Builder(self.rng, log=log)
        self.creations = 0
        self.random_creations = 0
        self.n_anchor = n_anchor
        self.anchor = []          # first created caches (qubits): never released before the end
        self.temps = []
        self.temp_cands = 40      # greedy choice of end temps (1 = first random candidate)

    def in_window(self, v):
        return rt.in_span(rt.span_of(self.freev + self.b.hspan()), v)

    def keep_for(self, t, extra=()):
        """largest prefix of the future needs whose span meets the window in a proper subspace -> that meet."""
        anc = [self.b.hq[q] for q in self.anchor]
        needs = anc + list(extra) + [v for p in self.prods[t:] for v in (p[2], p[3])]
        W = self.b.hspan()
        lo, hi, best = 0, len(needs), None
        while lo <= hi:
            mid = (lo + hi) // 2
            K = rt.intersect(W, self.freev + needs[:mid])
            K = rt.basis(K, self.freev)
            if len(K) < len(W):
                best, lo = K, mid + 1
            else:
                hi = mid - 1
        return best

    def make_room(self, t, extra=()):
        while self.b.hdim() >= self.cap:
            keep = self.keep_for(t, extra)
            if keep is None:
                raise RuntimeError("window full of needed directions")
            self.b.rotate_release(keep)

    def create(self, v, t):
        """bring the coset v + W into the window (one AND), building reachability first if needed."""
        while not self.in_window(v):
            self.make_room(t, extra=(v,))
            before = set(self.b.hq)
            try:
                self.b.create_coset(v, tries=96)
                self.creations += 1
            except RuntimeError:
                self._random_create(t)
            if len(self.anchor) < self.n_anchor:
                self.anchor += [q for q in self.b.hq if q not in before]

    def _random_create(self, t):
        """one AND of two random window forms that adds a new direction of the near-future needs if possible."""
        eh, bl = self.b.helim()
        vecs = [v for _, v in bl]
        for _ in range(400):
            u = 0
            w = 0
            for v in vecs:
                if self.rng.random() < 0.5:
                    u ^= v
                if self.rng.random() < 0.5:
                    w ^= v
            if not u or not w:
                continue
            r, _ = eh.reduce(u & w)
            if r:
                self.b.create_and(rt.h2tt(u), rt.h2tt(w))
                self.creations += 1
                self.random_creations += 1
                return
        raise RuntimeError("no new direction reachable")

    def run(self):
        for t, (fa, fb, a, b) in enumerate(self.prods):
            for v in (a, b):
                self.create(v, t)
            self.b.product(fa, fb)
        self.final_release()
        self.b.release_low()
        sols = rt.solve_outputs(self.b.atoms, self.target)
        if sols is None:
            raise RuntimeError("outputs not in the span of the atoms")
        text = rt.render(self.b, sols)
        return text

    def final_release(self):
        b = self.b
        anc = set(self.anchor)
        while len(b.hq) > len(anc):
            done = False
            for q in sorted(b.hq, key=lambda x: -x):
                if q in anc:
                    continue
                if b.release(q):
                    done = True
                    break
            if not done:
                self._temp_and(anc)
        for q in reversed(self.anchor):
            if not b.release(q):
                raise RuntimeError("anchor release failed")

    def _temp_and(self, anc):
        """stuck final release: one AND of two random live forms on a fresh qubit (released last, LIFO)."""
        b = self.b
        if len(self.temps) >= 30:
            raise RuntimeError(f"final release stuck with {len(b.hq)} caches")
        eh, bl = b.helim()
        vecs = [v for _, v in rt.free_h()][1:] + [b.hq[q] for q in self.anchor]   # forms that stay live
        stuck = [q for q in b.hq if q not in anc]
        allv = [v for _, v in rt.free_h()] + list(b.hq.values())

        def n_free(t):
            """how many stuck caches become releasable (quadratic over the rest + t)."""
            cnt = 0
            for q in stuck:
                rest = [v for v in allv if v != b.hq[q]] + [t]
                E = rt.Elim()
                for i in range(len(rest)):
                    E.add(rest[i])
                    for j in range(i + 1, len(rest)):
                        E.add(rest[i] & rest[j])
                cnt += rt.in_span(E, b.hq[q])
            return cnt
        cands = []
        for _ in range(400):
            u = w = 0
            for v in vecs:
                if self.rng.random() < 0.5:
                    u ^= v
                if self.rng.random() < 0.5:
                    w ^= v
            if u and w and eh.reduce(u & w)[0]:
                cands.append((u, w))
                if len(cands) >= self.temp_cands:
                    break
        if not cands:
            raise RuntimeError("no temp AND")
        u, w = max(cands, key=lambda p: n_free(p[0] & p[1])) if len(cands) > 1 else cands[0]
        q = b.create_and(rt.h2tt(u), rt.h2tt(w))
        self.temps.append(q)
        self.anchor.append(q)
        anc.add(q)
        self.creations += 1


# ------------------------------------------------------------------------------------------- steered first window
LO152 = (1 << 152) - 1


def q2_pairs():
    """quadratic monomials x_i x_j of the 8 free linear high' functions (x3, h0..h6), independent mod free."""
    lin = [v for lab, v in rt.free_h() if lab is not None]
    E = rt.span_of([v for _, v in rt.free_h()])
    out = []
    for i in range(len(lin)):
        for j in range(i + 1, len(lin)):
            if E.add(lin[i] & lin[j]):
                out.append((lin[i], lin[j]))
    return out


CSRC = Path(__file__).resolve().parent / "csrc" / "cutsearch.c"
CBIN = Path(__file__).resolve().parents[2] / "build" / "gen" / "gen-chem-engine" / "bin" / "cutsearch"


CSRC2 = Path(__file__).resolve().parent / "csrc" / "cutsearch2.c"
CBIN2 = Path(__file__).resolve().parents[2] / "build" / "gen" / "chem-minrank" / "bin" / "cutsearch2"


def cutsearch2_bin():
    if not CBIN2.exists() or CBIN2.stat().st_mtime < CSRC2.stat().st_mtime:
        CBIN2.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-pthread", "-o", str(CBIN2), str(CSRC2)], check=True)
    return str(CBIN2)


def cutsearch_bin():
    if not CBIN.exists() or CBIN.stat().st_mtime < CSRC.stat().st_mtime:
        CBIN.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcc", "-O3", "-o", str(CBIN), str(CSRC)], check=True)
    return str(CBIN)


class Steer:
    """first window W1 = free + Q2 + cuts, each cut e (one or two ANDs of window forms) chosen so that
    T(W1) = F(W1^perp) (on hp < 152) shrinks onto G = V_late cap R without losing covered directions.
    Single-AND cuts: random u + linear w (`tries`); for |W| >= cmin an exhaustive Gray-code search over u in a
    seeded generator span (csrc/cutsearch.c, at most 2^csteps steps); else a 2-AND cut."""

    def __init__(self, T, late_vecs, rng, tries=400, maxand=2, cmin=48, csteps=27, log=print,
                 search="gray", junk=0, threads=8, csteps2=34, junk_lin=-2, junk_fallback=False):
        self.cmin, self.csteps = cmin, csteps
        self.search, self.junk, self.threads, self.csteps2, self.junk_lin = search, junk, threads, csteps2, junk_lin
        self.junk_fallback = junk_fallback
        self.stats = {"lin": 0, "c": 0, "two": 0, "csteps": 0, "junk": 0, "released": 0}
        self.T = T
        self.rng = rng
        self.tries = tries
        self.maxand = maxand
        self.log = log
        self.EG = rt.span_of(rt.intersect(late_vecs, T.cols[:151]))
        self.e = 151 - self.EG.dim()
        self.free = [v for _, v in rt.free_h()]
        self.q2 = q2_pairs()
        self.W = self.free + [a & b for a, b in self.q2]
        self.cuts = []

    def _Fphi(self, phi):
        v = 0
        hp = 1
        x = phi >> 1
        while x:
            if x & 1:
                v ^= self.T.cols[hp - 1]
            x >>= 1
            hp += 1
        return v

    def zspace(self):
        ann = rt.annihilator([w & LO152 for w in self.W], n=152)
        imgs = [self.EG.reduce(self._Fphi(phi))[0] for phi in ann]
        K = kernel(imgs)
        good = []
        for comb in K:
            x = 0
            for i in range(len(ann)):
                if comb >> i & 1:
                    x ^= ann[i]
            good.append(x)
        return rt.annihilator(good, n=152), len(ann) - len(good)

    def _add_junk(self, EZ):
        """one AND u . w of two random window forms OUTSIDE Z: |W| + 1, codim(Z) - 1 (m - n drops by 2)."""
        for _ in range(1000):
            u = w = 0
            for v in self.W[1:]:
                if self.rng.random() < 0.5:
                    u ^= v
                if self.rng.random() < 0.5:
                    w ^= v
            if u and w and EZ.reduce((u & w) & LO152)[0]:
                return [(u, w)], u & w
        raise RuntimeError("no junk product")

    def _release_junk(self, Z0):
        """drop the junk directions: W := W cap Z0 (Z0 = free + Q2 + D, the useful space fixed at the start)."""
        EZ0 = rt.span_of(Z0)
        imgs = [EZ0.reduce(w & LO152)[0] for w in self.W]
        Y = []
        for comb in kernel(imgs):
            x = 0
            for i in range(len(self.W)):
                if comb >> i & 1:
                    x ^= self.W[i]
            Y.append(x)
        keep = rt.basis(Y, self.free)
        nrel = len(self.W) - len(self.free) - len(keep)
        self.W = self.free + keep
        self.cuts.append(("release", keep))
        self.stats["released"] += nrel
        self.njunk = 0
        return nrel

    def run(self):
        Z0 = None
        self.njunk = 0
        while True:
            Z, delta = self.zspace()
            if Z0 is None:
                Z0 = Z
                EZ = rt.span_of(Z)
                for _ in range(self.junk):
                    pairs, ev = self._add_junk(EZ)
                    self.cuts.append(pairs)
                    self.W.append(ev)
                    self.njunk += 1
                    self.stats["junk"] += 1
                    EZ.add(ev & LO152)
                Z, delta = self.zspace()
            n = len(self.W)
            m = 152 - n - delta
            if self.njunk and (delta == 0 or m - n + 2 * self.njunk <= self.junk_lin
                               or n - len(self.free) >= CAP_H - 1):
                self.log(f"  release {self._release_junk(Z0)} junk at |W| = {n}, delta {delta}")
                continue
            if delta == 0:
                return self.cuts
            EZ = rt.span_of(Z)
            EW = rt.span_of([w & LO152 for w in self.W])
            found = self._linear(EZ, EW, 1, min(self.tries, 200))
            if found:
                self.stats["lin"] += 1
            elif self.search == "gray2":
                found = self._csearch2(EZ, EW)
                if found:
                    self.stats["c"] += 1
                elif self.junk_fallback:
                    # no single-AND cut within 2^csteps2: one junk AND (m - n - 2) instead of a 2-AND cut (m - n - 1)
                    pairs, ev = self._add_junk(EZ)
                    self.cuts.append(pairs)
                    self.W.append(ev)
                    self.njunk += 1
                    self.stats["junk"] += 1
                    ex = " (exhaustive: no single-AND cut exists)" if getattr(self, "last_exhaustive", False) else ""
                    self.log(f"  junk (fallback) at |W| {n} m-n {m - n}{ex}")
                    continue
            elif self.search == "gray" and len(self.W) >= self.cmin:
                found = self._csearch(EZ, EW, Z)
                if found:
                    self.stats["c"] += 1
            if not found:
                found = self._linear(EZ, EW, 1, self.tries) or self._linear(EZ, EW, 2, self.tries)
                if found:
                    self.stats["two" if len(found[0]) > 1 else "lin"] += 1
            if not found:
                raise RuntimeError(f"steer stuck at |W| = {len(self.W)}, delta = {delta}")
            pairs, ev = found
            self.cuts.append(pairs)
            self.W.append(ev)
            self.log(f"  cut |W| {n} m-n {m - n}: {len(pairs)} AND, delta {delta - 1} {self.stats}")

    def _pick(self, us, prods, comb, EW):
        ev = 0
        for i in range(len(prods)):
            if comb >> i & 1:
                ev ^= prods[i]
        if not EW.reduce(ev & LO152)[0]:
            return None
        pairs = []
        for ui, u in enumerate(us):
            w = 0
            for i in range(len(self.W)):
                if comb >> (ui * len(self.W) + i) & 1:
                    w ^= self.W[i]
            if w and (u & w):
                pairs.append((u, w))
        return pairs, ev

    def _linear(self, EZ, EW, a, tries):
        for _ in range(tries):
            us = []
            for _ in range(a):
                u = 0
                for v in self.W[1:]:
                    if self.rng.random() < 0.5:
                        u ^= v
                us.append(u)
            prods = [u & b for u in us for b in self.W]
            for comb in kernel([EZ.reduce(x & LO152)[0] for x in prods]):
                got = self._pick(us, prods, comb, EW)
                if got:
                    return got
        return None

    def _csearch(self, EZ, EW, Z):
        n = len(self.W)
        piv = set(EZ.rows)
        npos = [p for p in range(152) if p not in piv]
        m = len(npos)
        if m > 128:
            return None

        pivw = set(EW.rows)
        nposw = [p for p in range(152) if p not in pivw]
        if len(nposw) > 128:
            return None

        def comp(x, E=EZ, pos=npos):
            r = E.reduce(x & LO152)[0]
            v = 0
            for i, p in enumerate(pos):
                if r >> p & 1:
                    v |= 1 << i
            return v
        ngen = min(n - 1, 40)
        U = []
        for _ in range(ngen):
            u = 0
            for v in self.W[1:]:
                if self.rng.random() < 0.5:
                    u ^= v
            U.append(u)
        buf = [struct.pack("<iiiiq", n, m, ngen, 16, 1 << min(ngen, self.csteps))]
        for u in U:
            for b in self.W:
                x = comp(u & b)
                y = comp(u & b, EW, nposw)
                buf.append(struct.pack("<QQQQ", x & (2 ** 64 - 1), x >> 64, y & (2 ** 64 - 1), y >> 64))
        out = subprocess.run([cutsearch_bin()], input=b"".join(buf), capture_output=True, check=True).stdout
        lines = out.decode().split()
        self.stats["csteps"] += int(lines[-1])
        for tok in lines[:-2]:
            t = int(tok)
            g = t ^ (t >> 1)
            u = 0
            for kk in range(ngen):
                if g >> kk & 1:
                    u ^= U[kk]
            prods = [u & b for b in self.W]
            for comb in kernel([EZ.reduce(x & LO152)[0] for x in prods]):
                got = self._pick([u], prods, comb, EW)
                if got:
                    return got
        return None


    def _csearch2(self, EZ, EW):
        """exact Gray-code search over the whole u-space W / const (<= 62 generators), multithreaded C
        (csrc/cutsearch2.c), at most 2^csteps2 steps; returns a single-AND cut or None."""
        piv = set(EZ.rows)
        npos = [p for p in range(152) if p not in piv]
        pivw = set(EW.rows)
        nposw = [p for p in range(152) if p not in pivw]
        if len(npos) > 128 or len(nposw) > 128:
            return None

        def comp(x, E, pos):
            r = E.reduce(x & LO152)[0]
            v = 0
            for i, p in enumerate(pos):
                if r >> p & 1:
                    v |= 1 << i
            return v
        basis_ = self.W[1:]
        N = len(basis_)
        if N <= 62:
            U = list(reversed(basis_))           # newest directions first in the Gray order
        else:
            U = []
            for _ in range(62):
                u = 0
                for v in basis_:
                    if self.rng.random() < 0.5:
                        u ^= v
                U.append(u)
        g = len(U)
        # hits come in planes: u . w in Z \ W makes w and u + w hits too (u . (u + w) = u + u . w, constants change
        # the product only by W).  A plane always meets the hyperplane span(U_0..U_{g-2}), i.e. Gray steps
        # t < 2^(g-1): that prefix is EXHAUSTIVE when U is a basis of W / const (N <= 62), and the lowest-chunk
        # hits are the same as for the full 2^g space.
        lg = min(g - 1 if N <= 62 else g, self.csteps2)
        self.last_exhaustive = N <= 62 and lg == g - 1
        buf = [struct.pack("<iiiiq", N, g, self.threads, 18, 1 << lg)]
        for u in U:
            for b in basis_:
                x = comp(u & b, EZ, npos)
                y = comp(u & b, EW, nposw)
                buf.append(struct.pack("<QQQQ", x & (2 ** 64 - 1), x >> 64, y & (2 ** 64 - 1), y >> 64))
        out = subprocess.run([cutsearch2_bin()], input=b"".join(buf), capture_output=True, check=True).stdout
        lines = out.decode().split()
        self.stats["csteps"] += int(lines[-1])
        for tok in lines[:-2]:
            t = int(tok)
            gg = t ^ (t >> 1)
            u = 0
            for kk in range(g):
                if gg >> kk & 1:
                    u ^= U[kk]
            prods = [u & b for b in self.W]
            for comb in kernel([EZ.reduce(x & LO152)[0] for x in prods]):
                got = self._pick([u], prods, comb, EW)
                if got:
                    return got
        return None


class Builder2(rt.Builder):
    def create_multi(self, pairs):
        """new cache qubit := sum of ANDs u_i w_i (pure high' forms, 153-bit vectors), one CCX each."""
        if not self.free_q:
            raise RuntimeError("workspace full")
        forms = [(self.form_of(rt.h2tt(u)), self.form_of(rt.h2tt(w))) for u, w in pairs]
        assert all(A is not None and B is not None for A, B in forms)
        q = self.free_q.pop()
        val = 0
        for (A, B), (u, w) in zip(forms, pairs):
            self.with_controls(A, B, lambda c1, c2: self._ccx(c1, c2, q))
            val ^= rt.h2tt(u & w)
        y, H, pure = rt.split(val)
        assert pure and y == 0
        self.hq[q] = H
        self._atom("cache", val, q)
        return q


class Scheduler2(Scheduler):
    """Q2 + steered cuts (first window), early products inside it, then the late products with a sliding window."""

    def __init__(self, early_prods, late_prods, q2, cuts, target, seed=0, cap=CAP_H, n_anchor=0, log=print,
                 anchor_idx=None, tower=False, anchor_vecs=()):
        self.early, self.late = early_prods, late_prods
        self.q2, self.cuts = q2, cuts
        super().__init__(late_prods, target, seed=seed, cap=cap, n_anchor=0, log=log)
        self.b = Builder2(self.rng, log=log)
        self.n_q2_anchor = n_anchor
        self.anchor_idx = set(range(n_anchor)) if anchor_idx is None else set(anchor_idx)
        self.tower = tower
        self.anchor_vecs = list(anchor_vecs)
        self.extra_and = 0
        self.junk_released = 0

    def run(self):
        b = self.b
        q2q = []
        for i, (u, w) in enumerate(self.q2):
            q = b.create_and(rt.h2tt(u), rt.h2tt(w))
            self.creations += 1
            q2q.append(q)
            if i in self.anchor_idx:
                self.anchor.append(q)
        for v in self.anchor_vecs:          # dense anchors: Q2 combinations formed by CX on the Q2 qubits
            E = rt.Elim()
            for q in q2q:
                E.add(b.hq[q])
            r, comb = E.reduce(v)
            assert r == 0, "anchor not in Q2"
            sup = [q2q[i] for i in range(len(q2q)) if comb >> i & 1]
            base = [q for q in sup if q not in self.anchor][0]
            for q in sup:
                if q != base:
                    b.ops.append(f"CX q{q} q{base}")
                    b.hq[base] ^= b.hq[q]
            assert b.hq[base] == v
            self.anchor.append(base)
        for item in self.cuts:
            if isinstance(item, tuple) and item[0] == "release":
                keep = item[1]
                while b.hdim() > len(keep):
                    b.rotate_release(keep)
                    self.junk_released += 1
                continue
            if b.hdim() >= self.cap:
                raise RuntimeError("first window over the cap")
            b.create_multi(item)
            self.creations += 1
            self.extra_and += len(item) - 1
        for fa, fb, a, bb in self.early:
            assert self.in_window(a) and self.in_window(bb), "early product outside W1"
            b.product(fa, fb)
        for t, (fa, fb, a, bb) in enumerate(self.late):
            for v in (a, bb):
                self.create(v, t)
            b.product(fa, fb)
        if self.tower:
            self.final_release_tower()
        self.final_release()
        b.release_low()
        sols = rt.solve_outputs(b.atoms, self.target)
        if sols is None:
            raise RuntimeError("outputs not in the span of the atoms")
        return rt.render(b, sols)

    def final_release_tower(self):
        """end side: U = closure of free + anchors under 'window cap Quad(U)' (a release flag inside the final
        window); release a complement of U first (every content is a quadratic form over a window that still holds
        U), then final_release drops U level by level."""
        b = self.b
        U = self.freev + [b.hq[q] for q in self.anchor]
        W = self.freev + b.hspan()
        levels = [len(U)]
        while True:
            Q = [r[0] for r in quad_span(U).rows.values()]
            new = rt.basis(rt.intersect(W, Q), U)
            if not new:
                break
            U = U + new
            levels.append(len(U))
        nf = len(self.freev)
        self.tower_dim = len(U) - nf
        self.log(f"  end tower: anchors {len(self.anchor)}, closure {len(U) - nf} of {b.hdim()} caches, "
                 f"levels {[x - nf for x in levels]}, Quad(U) {quad_span(U).dim()}")
        # top down: complement of U, then each level above the anchors (keep = everything below it)
        for top in [len(U)] + levels[-2::-1]:
            keep = U[nf:top]
            while b.hdim() > len(keep):
                try:
                    b.rotate_release(keep)
                except (RuntimeError, AssertionError):
                    return


def quad_span(vs):
    E = rt.Elim()
    for i in range(len(vs)):
        E.add(vs[i])
        for j in range(i + 1, len(vs)):
            E.add(vs[i] & vs[j])
    return E


def choose_anchors_dense(q2, a, seed=0, ncand=300):
    """a vectors of span(Q2), greedy: each maximises dim Quad(free + anchors) over ncand seeded random
    combinations (dense anchors reach the bound 35 + 8 a + a(a-1)/2; monomials overlap)."""
    free = [v for _, v in rt.free_h()]
    vecs = [x & y for x, y in q2]
    rng = random.Random(seed)
    chosen = []
    for _ in range(a):
        best, bv = -1, None
        for _ in range(ncand):
            m = rng.getrandbits(len(vecs)) or 1
            v = 0
            for i in range(len(vecs)):
                if m >> i & 1:
                    v ^= vecs[i]
            d = quad_span(free + chosen + [v]).dim()
            if d > best:
                best, bv = d, v
        chosen.append(bv)
    return chosen


def choose_anchors(q2, a):
    """greedy: a Q2 monomials maximising dim Quad(free + anchors) (deterministic, ties -> lowest index)."""
    free = [v for _, v in rt.free_h()]
    chosen = []
    for _ in range(a):
        best, bi = -1, None
        for i in range(len(q2)):
            if i in chosen:
                continue
            d = quad_span(free + [q2[j][0] & q2[j][1] for j in chosen + [i]]).dim()
            if d > best:
                best, bi = d, i
        chosen.append(bi)
    return chosen


def compile_slot_v2(words, k, seed=0, ncand=8, L=None, tries=400, maxand=2, n_anchor=0, log=print,
                    search="gray", junk=0, threads=8, csteps2=33, dense_anchors=0, tower=False, cache=None,
                    junk_fallback=False):
    """v2 (defaults, the 2026-11-24 morning build) or v3 (search='gray2', dense_anchors=5, tower=True): exact
    multithreaded cut search, optional junk, dense Q2 anchors + release flag at the end.  cache: pickle path that
    stores / reuses the decomposition and the steered first window (they do not depend on the schedule options)."""
    import pickle
    T = Tensor38(words, k)
    log(f"k{k}: |O| = {T.nO}")
    if cache and Path(cache).exists():
        d = pickle.load(open(cache, "rb"))
        pieces, L, W1, q2, cuts, r = d["pieces"], d["L"], d["W"], d["q2"], d["cuts"], d.get("r", 151)
        log(f"  cached steering {cache}: P {len(pieces)}")
    else:
        D = Decomposer(T, seed=seed, ncand=ncand, log=log)
        pieces = D.run()
        r = D.r
        P = len(pieces)
        if L is None:
            L = max(0, P - 26)          # 26 early pieces (k1: 71 late, as in the v2 build)
            if search == "gray2":
                # more early pieces -> larger deficit e -> larger Z -> smaller m - n (easier cuts); W1 = 26 + e <= cap
                for early in range(27, 40):
                    lv = [T.ten(c, y) for c, a, b_, _ in pieces[:P - early] for y in (a, b_)]
                    e = 151 - rt.span_of(rt.intersect(lv, T.cols[:151])).dim()
                    if 26 + e > CAP_H:
                        break
                    L = P - early
        late_vecs = [T.ten(c, y) for c, a, b_, _ in pieces[:L] for y in (a, b_)]
        st = Steer(T, late_vecs, random.Random(seed + 1), tries=tries, maxand=maxand, log=log, search=search,
                   junk=junk, threads=threads, csteps2=csteps2, junk_fallback=junk_fallback)
        log(f"  P {P}, late {L}, early {P - L}, deficit e {st.e}")
        cuts = st.run()
        W1, q2 = st.W, st.q2
        if cache:
            pickle.dump(dict(pieces=pieces, L=L, W=W1, q2=q2, cuts=cuts, r=r, stats=st.stats), open(cache, "wb"))
    P = len(pieces)
    A, B = solve_highs(T, pieces, early=range(L, P), W1=W1)
    prods = product_tts(pieces, A, B)
    av = choose_anchors_dense(q2, dense_anchors) if dense_anchors else ()
    sc = Scheduler2(prods[L:], prods[:L], q2, cuts, T.target, seed=seed, n_anchor=n_anchor, log=log,
                    tower=tower, anchor_vecs=av, anchor_idx=None if not dense_anchors else [])
    text = sc.run()
    cl = [c for c in cuts if not (isinstance(c, tuple) and c[0] == "release")]
    info = dict(k=k, nO=T.nO, r=r, products=P, late=L, cuts=len(cl), q2=len(q2),
                cut_ands=sum(len(c) for c in cl), creations=sc.creations, extra_and=sc.extra_and,
                random_creations=sc.random_creations, temps=len(sc.temps), anchors=len(sc.anchor) - len(sc.temps),
                tower=getattr(sc, "tower_dim", None),
                toffoli=sum(1 for ln in text.splitlines() if ln.startswith("CCX")))
    return text, info, pieces


def compile_slot(words, k, seed=0, ncand=8, log=print):
    T = Tensor38(words, k)
    log(f"k{k}: |O| = {T.nO}")
    D = Decomposer(T, seed=seed, ncand=ncand, log=log)
    pieces = D.run()
    A, B = solve_highs(T, pieces)
    prods = product_tts(pieces, A, B)
    sc = Scheduler(prods, T.target, seed=seed, log=log)
    text = sc.run()
    info = dict(k=k, nO=T.nO, r=D.r, products=len(pieces), creations=sc.creations,
                random_creations=sc.random_creations,
                toffoli=sum(1 for ln in text.splitlines() if ln.startswith("CCX")),
                waste=[p[3] for p in pieces])
    return text, info, pieces


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz")
    ap.add_argument("k", type=int)
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ncand", type=int, default=8)
    ap.add_argument("--json")
    ap.add_argument("--v1", action="store_true", help="old schedule (no steered first window)")
    ap.add_argument("--late", type=int, default=None)
    ap.add_argument("--tries", type=int, default=400)
    ap.add_argument("--anchor", type=int, default=0)
    ap.add_argument("--v3", action="store_true", help="exact gray2 cut search + 5 dense anchors + end release flag")
    ap.add_argument("--junk", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--csteps2", type=int, default=33, help="log2 cap of the exact search per cut")
    ap.add_argument("--dense", type=int, default=5, help="dense anchors (v3)")
    ap.add_argument("--cache", help="pickle of the decomposition + steering (written if missing)")
    a = ap.parse_args()
    km = dw._kickmix()
    words = np.load(a.npz)["angle_words"]
    if a.v1:
        text, info, pieces = compile_slot(words, a.k, seed=a.seed, ncand=a.ncand)
    else:
        v3 = dict(search="gray2", junk=a.junk, threads=a.threads, csteps2=a.csteps2, dense_anchors=a.dense,
                  tower=True, junk_fallback=True) if a.v3 else {}
        text, info, pieces = compile_slot_v2(words, a.k, seed=a.seed, ncand=a.ncand, L=a.late, tries=a.tries,
                                             n_anchor=a.anchor, cache=a.cache, **v3)
    circ = km.Circuit(text)
    circ.to_file(a.out, format="kmb")
    info.update(qubits=circ.num_qubits, toffoli_like=int(circ.operation_statistics().num_toffoli_like))
    print({k_: v for k_, v in info.items() if k_ != "waste"})
    if a.json:
        info["pieces"] = [list(p) for p in pieces]
        with open(a.json, "w") as f:
            json.dump(info, f)


if __name__ == "__main__":
    main()
