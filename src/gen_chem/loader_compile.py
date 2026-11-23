"""loader_compile: compile the angle words into the 15 ANGLE_k loader circuits (dfthcsos XOR oracles).

Own code (2026-11-21). Ideas credited in README.md (public descriptions of paired product plans: marculera,
maoxin123, ThemBones / danishlynxthembones, almondlabs; all Apache-2.0); no public circuit, plan or relation
file is read: everything below is computed from the word table.

Contract (data/verifiers/dfthcsos/scoreinfra/circuits.py): circuit k maps |a>|z> -> |a>|z ^ f_k(a)> with
f_k = batch(k-1) ^ batch(k) for z = batch(k-1) (forward) and z = batch(k) (reverse); workspace clean, no phase.

Scheme (address a = l + 16 h, l = 4 low bits, h = 7 high bits, h <= 76):
  * output kernel: every c with c.f_k(a) = 0 for all a. One pivot bit per kernel vector is not loaded; it holds
    c.z (the same on both passes) during the circuit and is completed by CX at the end. Kernel functions c.z
    that depend on l only are free low forms ("wires").
  * caches (one AND each, measurement uncompute): a full low-function basis (16 functions; AND products of
    available low forms) and a full high-function basis on the 77 high points (standard monomials).
  * mixed part: T = sum_m m(l) (x) G_m(h) over the 15 non-constant low monomials m. The monomials are cut into
    blocks; for block b, W_b = span of the high columns of T_b (mod constants), and the features are rank-one
    tensors y (x) e (y in GF(2)^|b|, e an output combination) that lie in W_b. When the rank-one elements span
    W_b, |W_b| features suffice. Two features with the same e share one Toffoli:
        CCX(u1 + s2, u2 + s1 -> e) = e (u1 s1 + u2 s2) + e u1 u2 + e s1 s2,
    the last two terms are a low-only and a high-only function and are absorbed with the rest of the residual
    (free CX from the caches).
  * the residual f - sum(products) is low-only + high-only per output (checked exactly on all 1219 addresses)
    and is written with CX gates.
Toffoli count of loader k = #products + #high cache + #low cache. Deterministic for a fixed seed.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

import numpy as np

try:
    from . import gf2
    from .free_cells import complete_row76
except ImportError:  # run as a script
    import gf2  # type: ignore
    from free_cells import complete_row76  # type: ignore

NSEL, BROT, J = 11, 7, 5
NOUT = BROT * J
NLO, NHB = 4, 7
NH = 77            # high points 0..76 (1219 = 76*16 + 3)
LOMASK = 0xF


# ------------------------------------------------------------------------------------------- table helpers
def batch_bits(words: np.ndarray, k: int) -> np.ndarray:
    """(A,) int: the 35 bits of batch k (word j bit b at 7j+b); batch -1 = 0."""
    A = words.shape[0]
    if k < 0:
        return np.zeros(A, dtype=object)
    cols = words[:, J * k:J * k + J].astype(np.int64)
    if cols.shape[1] < J:  # zero padding
        cols = np.concatenate([cols, np.zeros((A, J - cols.shape[1]), np.int64)], axis=1)
    out = np.zeros(A, dtype=object)
    for j in range(J):
        out = out + (cols[:, j].astype(object) << (BROT * j))
    return out


def lo_mono_tt(m: int) -> int:
    """truth table (16 bits over l) of the low monomial prod_{i in m} x_i."""
    return sum(1 << l for l in range(16) if l & m == m)


def mobius16(vals):
    """vals[l] (ints) -> coefficients c[m] with vals[l] = XOR_{m subset l} c[m]."""
    c = list(vals)
    for b in range(4):
        for l in range(16):
            if l >> b & 1:
                c[l] ^= c[l ^ (1 << b)]
    return c


# ------------------------------------------------------------------------------------------- circuit text
class Emitter:
    def __init__(self, nfixed: int):
        self.lines = []
        self.nq = nfixed
        self.ntof = 0

    def new(self) -> int:
        q = self.nq
        self.nq += 1
        return q

    def cx(self, c, t):
        self.lines.append(f"CX q{c} q{t}")

    def x(self, t):
        self.lines.append(f"X q{t}")

    def ccx(self, a, b, t):
        self.lines.append(f"CCX q{a} q{b} q{t}")
        self.ntof += 1

    def hmr_fix(self, q, a, b):
        self.lines.append(f"HMR q{q} b0")
        self.lines.append(f"CZ q{a} q{b} if b0")

    def text(self) -> str:
        head = []
        for i in range(NSEL):
            head.append(f"APPEND_TO_REGISTER q{i} r0")
        head.append('REGISTER r0 "selection"')
        for j in range(J):
            for b in range(BROT):
                head.append(f"APPEND_TO_REGISTER q{NSEL + BROT * j + b} r{j + 1}")
            head.append(f'REGISTER r{j + 1} "word_{j}"')
        return "\n".join(head + self.lines) + "\n"


def wq(o: int) -> int:
    """qubit of output bit o."""
    return NSEL + o


# ------------------------------------------------------------------------------------------- forms
@dataclass
class Form:
    """an available function = XOR of qubits (mask over qubit ids) + const."""
    qmask: int
    const: int = 0

    def __xor__(self, o):
        return Form(self.qmask ^ o.qmask, self.const ^ o.const)


class FormSpace:
    """A space of functions given by truth-table ints, each basis element realised by a Form."""

    def __init__(self, nbits):
        self.nbits = nbits
        self.e = gf2.Echelon()
        self.forms = []
        self.tts = []

    def add(self, tt: int, form: Form) -> bool:
        if self.e.add(tt, len(self.forms)):
            self.forms.append(form)
            self.tts.append(tt)
            return True
        return False

    def form_of(self, tt: int) -> Form:
        comb = self.e.express(tt)
        if comb is None:
            raise ValueError("function outside the cached span")
        f = Form(0, 0)
        i = 0
        while comb:
            if comb & 1:
                f = f ^ self.forms[i]
            comb >>= 1
            i += 1
        return f


# ------------------------------------------------------------------------------------------- compiler
@dataclass
class Plan:
    k: int
    blocks: list
    features: list = field(default_factory=list)   # (block index, y, e)
    pairs: list = field(default_factory=list)      # (fi, fj)
    singles: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)


class LoaderCompiler:
    def __init__(self, words: np.ndarray, k: int, seed: int = 0, log=None, address_only: bool = False,
                 row76: str = "affine"):
        """address_only: Eq. 72 XOR-oracle mode (SCORING_README "What a submission must do"): no word bit is ever
        a control (no wires), so the circuit maps |a>|z> -> |a>|z ^ f_k(a)> for EVERY z, not only on the chain."""
        self.address_only = address_only
        self.row76 = row76   # completion of the 13 missing cells h = 76, l >= 3 (free_cells.complete_row76)
        self.words = np.asarray(words)
        self.A = self.words.shape[0]
        assert self.A == 1219, self.A
        self.k = k
        self.rng = random.Random(1000003 * seed + k)
        self.log = log or (lambda *a: None)
        a = np.arange(self.A)
        self.l = a & 15
        self.h = a >> 4
        self.Z = batch_bits(self.words, k - 1)
        self.B = batch_bits(self.words, k)
        self.F = np.array([int(x) ^ int(y) for x, y in zip(self.Z, self.B)], dtype=object)

    # --- output kernel and wires
    def kernel(self):
        K = gf2.nullspace([int(v) for v in set(self.F.tolist())], NOUT)
        # lo-only wire subspace: c.Z depends on l only (exactly on all addresses)
        rows = []
        for a in range(self.A):
            a0 = int(self.l[a])  # address with the same l and h = 0
            d = int(self.Z[a]) ^ int(self.Z[a0])
            if d:
                rows.append(d)
        rows = gf2.span_basis(rows)
        # c in K with c.d = 0 for all d in rows -> subspace of K; coordinates in the K basis
        nK = len(K)
        cons = []
        for d in rows:
            cons.append(sum(gf2.parity(d & K[i]) << i for i in range(nK)))
        lo_coords = gf2.nullspace(cons, nK)
        lo_vecs = []
        for cvec in lo_coords:
            v = 0
            for i in range(nK):
                if cvec >> i & 1:
                    v ^= K[i]
            lo_vecs.append(v)
        # basis of K starting with the lo vectors, then reduced to distinct pivots (pivot = highest bit not used)
        basis = gf2.span_basis(lo_vecs + K)
        # reduced echelon with pivots: choose pivot = highest set bit, eliminate it from the others
        red = list(basis)
        pivots = []
        for i in range(len(red)):
            # pick pivot among bits of red[i] not pivots already; prefer bit 6 of a word (cosmetic)
            cand = [b for b in range(NOUT) if red[i] >> b & 1 and b not in pivots]
            cand.sort(key=lambda b: (b % BROT != BROT - 1, -b))
            p = cand[0]
            pivots.append(p)
            for j in range(len(red)):
                if j != i and red[j] >> p & 1:
                    red[j] ^= red[i]
        for i, c in enumerate(red):
            for j, p in enumerate(pivots):
                assert (c >> p & 1) == (i == j)
            assert all(gf2.parity(c & int(f)) == 0 for f in self.F)
        self.kvecs = red
        self.pivots = pivots
        self.free_out = [o for o in range(NOUT) if o not in pivots]
        # wire function of each kernel vector (c.Z over addresses) and its lo truth table if lo-only
        self.wires = []
        for c, p in zip(red, pivots):
            vals = [gf2.parity(c & int(z)) for z in self.Z]
            tt = 0
            ok = True
            for a in range(self.A):
                l = int(self.l[a])
                bit = (tt >> l) & 1
                if int(self.h[a]) == 0:
                    tt |= vals[a] << l
            for a in range(self.A):
                if ((tt >> int(self.l[a])) & 1) != vals[a]:
                    ok = False
                    break
            self.wires.append((p, tt if ok and not self.address_only else None))
        self.log(f"k{self.k}: kernel dim {len(red)}, lo wires {sum(t is not None and t != 0 for _, t in self.wires)}")

    # --- tensor
    def tensor(self, basis: str = "minrank"):
        """T[h][l] over the reduced outputs (h = 76 row filled affinely in (l0, l1)), and the 15 low coordinates
        self.coords = [(lo truth table y_i with y_i(0) = 0, column G_i[h] = phi_i(T)(h))] for a basis y_i of the
        low functions vanishing at 0 with dual functionals phi_i (even-weight sets of low points)."""
        fo = self.free_out
        self.nout = len(fo)

        def red(v):
            r = 0
            for i, o in enumerate(fo):
                if v >> o & 1:
                    r |= 1 << i
            return r

        T = [[0] * 16 for _ in range(NH)]
        for a in range(self.A):
            T[int(self.h[a])][int(self.l[a])] = red(int(self.F[a]))
        self.row76_used = complete_row76(T, self.A, mode=self.row76)
        self.T = T
        if basis == "monomial":
            G = [mobius16(T[h]) for h in range(NH)]
            self.coords = [(lo_mono_tt(m), [G[h][m] for h in range(NH)]) for m in range(1, 16)]
        else:
            self.coords = self._minrank_coords()
        self._project_D()

    def _project_D(self):
        """restrict the mixed part to its output span D (columns taken modulo their h = 0 value; the h = 0
        part is low-only and goes to the residual). Coordinates are then d = dim D bits."""
        vecs = [col[h] ^ col[0] for _, col in self.coords for h in range(NH)]
        self.dbasis = gf2.span_basis(vecs)
        ech = gf2.Echelon()
        for i, v in enumerate(self.dbasis):
            ech.add(v, i)
        self.nd = len(self.dbasis)
        newc = []
        for tt, col in self.coords:
            newc.append((tt, [ech.express(col[h] ^ col[0]) for h in range(NH)]))
        self.coords = newc

    def d_to_out(self, e: int) -> int:
        """d-coordinate vector -> reduced-output vector (bits over free_out indices)."""
        v = 0
        i = 0
        while e:
            if e & 1:
                v ^= self.dbasis[i]
            e >>= 1
            i += 1
        return v

    def _minrank_coords(self):
        """matroid greedy: the 15 independent even-weight functionals phi with the smallest slice ranks
        (rank of phi(T) as a high x output matrix modulo high constants), then the dual low basis."""
        n = self.nout
        T = self.T
        ONE = (1 << NH) - 1
        # hv[l][o]: 77-bit function of h
        hv = [[sum(((T[h][l] >> o) & 1) << h for h in range(NH)) for o in range(n)] for l in range(16)]
        ranked = []
        for phi in range(1, 1 << 16):
            if bin(phi).count("1") & 1:
                continue
            cols = [0] * n
            m = phi
            while m:
                l = (m & -m).bit_length() - 1
                m &= m - 1
                for o in range(n):
                    cols[o] ^= hv[l][o]
            r = gf2.rank(cols + [ONE]) - 1
            ranked.append((r, phi))
        ranked.sort()
        ech = gf2.Echelon()
        phis = []
        for r, phi in ranked:
            if ech.add(phi):
                phis.append(phi)
                if len(phis) == 15:
                    break
        # dual basis: y_i (16-bit tt with y_i(0) = 0) with parity(phi_j & y_i) = delta_ij
        # unknown y (15 bits over l = 1..15): M y = e_i with M[j] = phi_j restricted to l >= 1
        rows = [phi >> 1 for phi in phis]
        ys = []
        for i in range(15):
            # solve by brute linear algebra: augmented elimination
            aug = [(rows[j], 1 if j == i else 0) for j in range(15)]
            piv = {}
            for v, b in aug:
                for pb, (pv, pbb) in piv.items():
                    if v >> pb & 1:
                        v ^= pv
                        b ^= pbb
                if v:
                    pb = v.bit_length() - 1
                    for q in list(piv):
                        if piv[q][0] >> pb & 1:
                            piv[q] = (piv[q][0] ^ v, piv[q][1] ^ b)
                    piv[pb] = (v, b)
                else:
                    assert b == 0
            y = 0
            for pb, (v, b) in piv.items():
                if b:
                    y |= 1 << pb
            ys.append(y << 1)
        for i, y in enumerate(ys):
            for j, phi in enumerate(phis):
                assert gf2.parity(phi & y) == (i == j)
        coords = []
        for y, phi in zip(ys, phis):
            col = []
            for h in range(NH):
                v = 0
                m = phi
                while m:
                    l = (m & -m).bit_length() - 1
                    m &= m - 1
                    v ^= T[h][l]
                col.append(v)
            coords.append((y, col))
        self.phis = phis
        return coords

    # --- block analysis
    def block_info(self, ms, r=None):
        """r = None: keep every relation of the block (features = rank-ones in W_b); r = int: keep only r
        relations (a seeded random r-dim subspace of the annihilator), features = rank-ones in R^perp."""
        c = len(ms)
        n = self.nd
        cols = []
        for h in range(NH):
            v = 0
            for i, m in enumerate(ms):
                v |= self.coords[m][1][h] << (i * n)
            cols.append(v)
        c0 = cols[0]
        Wb = gf2.span_basis([x ^ c0 for x in cols[1:]])
        ann = gf2.nullspace(Wb, c * n)
        if r is not None and r < len(ann):
            # keep the per-coordinate (slice) relations, plus r extra seeded random relations of the block
            slice_rel = []
            for i, m in enumerate(ms):
                Ri = gf2.span_basis([self.coords[m][1][h] for h in range(NH)])
                for cvec in gf2.nullspace(Ri, n):
                    slice_rel.append(cvec << (i * n))
            ech = gf2.Echelon()
            for v in slice_rel:
                ech.add(v)
            extra = [a_ for a_ in ann if ech.residue(a_)]
            mixed = list(slice_rel)
            for _ in range(r):
                v = 0
                for a_ in extra:
                    if self.rng.random() < 0.5:
                        v ^= a_
                mixed.append(v)
            ann = gf2.span_basis(mixed)
        mask = (1 << n) - 1
        K = {}
        for y in range(1, 1 << c):
            rows = []
            for rho in ann:
                r = 0
                for i in range(c):
                    if y >> i & 1:
                        r ^= (rho >> (i * n)) & mask
                rows.append(r)
            K[y] = gf2.nullspace(rows, n)
        span = []
        for y, Ky in K.items():
            for e in Ky:
                span.append(self.embed(y, e, c))
        sd = gf2.rank(span)
        V = gf2.nullspace(ann, c * n)
        return dict(ms=tuple(ms), w=len(Wb), sd=sd, K=K, cols=cols, Wb=Wb, V=V, nrel=len(ann))

    def embed(self, y, e, c):
        n = self.nd
        v = 0
        for i in range(c):
            if y >> i & 1:
                v |= e << (i * n)
        return v

    def choose_blocks(self, sizes_options=((4, 4, 4, 3), (3, 3, 3, 3, 3)), rel=None):
        """deterministic block search over monomial coordinate subsets; returns the best partition found."""
        mons = list(range(15))
        cache = {}

        def info(ms):
            if ms not in cache:
                cache[ms] = self.block_info(ms, r=(rel or {}).get(len(ms)))
            return cache[ms]

        def cost(i):
            # features needed if spanned; unspanned blocks need extra rank-ones (estimate +2 per missing dim)
            return len(i["V"]) + 2 * (len(i["V"]) - i["sd"])

        best = None
        for sizes in sizes_options:
            # greedy DFS: fill the lowest uncovered monomial first, limited branching
            def dfs(left, sizes_left, acc, accc):
                nonlocal best
                if not sizes_left:
                    if best is None or accc < best[0]:
                        best = (accc, list(acc))
                    return
                if best is not None and accc >= best[0]:
                    return
                first = left[0]
                s = sizes_left[0]
                cands = []
                for rest in itertools.combinations(left[1:], s - 1):
                    ms = (first,) + rest
                    i = info(ms)
                    cands.append((cost(i), ms))
                cands.sort()
                for cst, ms in cands[:6]:
                    nl = [x for x in left if x not in ms]
                    dfs(nl, sizes_left[1:], acc + [ms], accc + cst)
            dfs(mons, list(sizes), [], 0)
        blocks = [info(ms) for ms in best[1]]
        self.log(f"k{self.k}: blocks {[(b['ms'], b['w'], b['sd']) for b in blocks]} est features {best[0]}")
        return blocks

    # --- augmentation of unspanned blocks
    def augment(self, b):
        """make the block's feature space V >= W_b spanned by rank-one elements (greedy, seeded)."""
        c = len(b["ms"])
        n = self.nd
        V = list(b["V"])
        K = b["K"]
        while True:
            span = []
            for y, Ky in K.items():
                for e in Ky:
                    span.append(self.embed(y, e, c))
            if gf2.rank(span) == len(gf2.span_basis(V)):
                break
            # add the rank-one (y, e) that maximises the new rank-one span (sampled candidates)
            best = None
            for _ in range(24):
                y = self.rng.randrange(1, 1 << c)
                e = self.rng.randrange(1, 1 << n)
                f = self.embed(y, e, c)
                if gf2.Echelon is None:
                    pass
                V2 = gf2.span_basis(V + [f])
                if len(V2) == len(gf2.span_basis(V)):
                    continue
                ann = gf2.nullspace(V2, c * n)
                K2 = {}
                tot = []
                mask = (1 << n) - 1
                for yy in range(1, 1 << c):
                    rows = []
                    for rho in ann:
                        r = 0
                        for i in range(c):
                            if yy >> i & 1:
                                r ^= (rho >> (i * n)) & mask
                        rows.append(r)
                    K2[yy] = gf2.nullspace(rows, n)
                    for ee in K2[yy]:
                        tot.append(self.embed(yy, ee, c))
                sd = gf2.rank(tot)
                gap = len(V2) - sd
                if best is None or gap < best[0]:
                    best = (gap, V2, K2)
            V, K = best[1], best[2]
        b["V"] = gf2.span_basis(V)
        b["K"] = K
        return b

    # --- feature selection with pairing
    def select(self, blocks):
        n = self.nd
        for b in blocks:
            if b["sd"] < len(b["V"]):
                self.augment(b)
            b["need"] = len(b["V"])
            b["ech"] = gf2.Echelon()
        points = [(bi, y) for bi, b in enumerate(blocks) for y in b["K"] if b["K"][y]]
        feats = []     # (bi, y, e)
        pairs = []
        rng = self.rng

        def bad_space(bi, y, I):
            """basis of {e in span(I): y (x) e in span(ech_b)} -> we test membership by sampling instead."""
            return None

        def stuck_space(b, y, I):
            """basis of {e in span(I) : y (x) e in span(features of block b)}."""
            c = len(b["ms"])
            res = [b["ech"].residue(self.embed(y, v, c)) for v in I]
            coef = gf2.nullspace_of_combinations(res)
            out = []
            for cm in coef:
                e = 0
                for j, v in enumerate(I):
                    if cm >> j & 1:
                        e ^= v
                out.append(e)
            return out

        def outside(I, Sb):
            """an element of span(I) outside span(Sb) (Sb a subspace of span(I)), or None."""
            ech = gf2.Echelon()
            for v in Sb:
                ech.add(v)
            for v in I:
                if not ech.contains(v):
                    return v
            return None

        def try_pair(p, q, tries=40):
            (bi, y), (bj, z) = p, q
            Bi, Bj = blocks[bi], blocks[bj]
            if len(Bi["ech"]) >= Bi["need"] or len(Bj["ech"]) >= Bj["need"]:
                return None
            if bi == bj and len(Bi["ech"]) + 2 > Bi["need"]:
                return None
            I = gf2.intersect(Bi["K"][y], Bj["K"][z], n)
            if not I:
                return None
            ci, cj = len(Bi["ms"]), len(Bj["ms"])
            if bi != bj:
                Sp = stuck_space(Bi, y, I)
                Sq = stuck_space(Bj, z, I)
                ep_ = gf2.Echelon()
                for v in Sp:
                    ep_.add(v)
                eq_ = gf2.Echelon()
                for v in Sq:
                    eq_.add(v)
                for _ in range(8):  # a random valid element (seeded) when one is easy to find
                    e = 0
                    for v in I:
                        if rng.random() < 0.5:
                            e ^= v
                    if e and not ep_.contains(e) and not eq_.contains(e):
                        return e
                a = outside(I, Sp)
                b_ = outside(I, Sq)
                if a is None or b_ is None:
                    return None
                ep = gf2.Echelon()
                for v in Sq:
                    ep.add(v)
                if not ep.contains(a):
                    return a
                eq = gf2.Echelon()
                for v in Sp:
                    eq.add(v)
                if not eq.contains(b_):
                    return b_
                return a ^ b_
            for _ in range(tries):
                e = 0
                while e == 0:
                    for v in I:
                        if rng.random() < 0.5:
                            e ^= v
                fi = self.embed(y, e, ci)
                fj = self.embed(z, e, cj)
                ok = Bi["ech"].reduce(fi)[0] != 0
                if ok:
                    t = gf2.Echelon()
                    t.rows = dict(Bi["ech"].rows)
                    t.n = Bi["ech"].n
                    t.add(fi)
                    ok = t.reduce(fj)[0] != 0
                if ok:
                    return e
            return None

        # greedy: repeatedly pair the block with the most remaining need with any other point
        progress = True
        while progress:
            progress = False
            order = sorted(range(len(blocks)), key=lambda i: -(blocks[i]["need"] - len(blocks[i]["ech"])))
            for bi in order:
                if len(blocks[bi]["ech"]) >= blocks[bi]["need"]:
                    continue
                pis = [p for p in points if p[0] == bi]
                rng.shuffle(pis)
                done = False
                qs = list(points)
                rng.shuffle(qs)
                qs.sort(key=lambda q: -(blocks[q[0]]["need"] - len(blocks[q[0]]["ech"])))
                for p in pis:
                    for q in qs:
                        if q == p:
                            continue
                        e = try_pair(p, q, tries=6)
                        if e is None:
                            continue
                        fi = len(feats)
                        feats.append((p[0], p[1], e))
                        blocks[p[0]]["ech"].add(self.embed(p[1], e, len(blocks[p[0]]["ms"])))
                        feats.append((q[0], q[1], e))
                        blocks[q[0]]["ech"].add(self.embed(q[1], e, len(blocks[q[0]]["ms"])))
                        pairs.append((fi, fi + 1))
                        done = True
                        break
                    if done:
                        break
                if done:
                    progress = True
                    break
        # tail repair: two blocks still short -> break one existing pair (x, y) and re-pair (b1, x), (b2, y)
        alive = [True] * len(feats)

        def rebuild(bi):
            ech = gf2.Echelon()
            c = len(blocks[bi]["ms"])
            for i, f in enumerate(feats):
                if alive[i] and f[0] == bi:
                    ech.add(self.embed(f[1], f[2], c))
            blocks[bi]["ech"] = ech

        def add_pair(p, q, e):
            fi = len(feats)
            for (bb, yy) in (p, q):
                feats.append((bb, yy, e))
                alive.append(True)
                blocks[bb]["ech"].add(self.embed(yy, e, len(blocks[bb]["ms"])))
            pairs.append((fi, fi + 1))

        def short_blocks():
            return [bi for bi, b in enumerate(blocks) if len(b["ech"]) < b["need"]]

        # (only for slice plans: with multi-point blocks the point-pair loops are too slow for what it gains)
        budget = 600 if all(len(b["ms"]) == 1 for b in blocks) else 0
        while budget > 0:
            sb = short_blocks()
            if sum(blocks[bi]["need"] - len(blocks[bi]["ech"]) for bi in sb) < 2:
                break
            fixed = False
            cand = [(b1, b2) for i, b1 in enumerate(sb) for b2 in sb[i:]
                    if b1 != b2 or blocks[b1]["need"] - len(blocks[b1]["ech"]) >= 2]
            for b1, b2 in cand:
                for pi in range(len(pairs) - 1, -1, -1):
                    fx, fy = pairs[pi]
                    if not (alive[fx] and alive[fy]):
                        continue
                    budget -= 1
                    if budget <= 0:
                        break
                    x, y = feats[fx][0], feats[fy][0]
                    alive[fx] = alive[fy] = False
                    rebuild(x)
                    if y != x:
                        rebuild(y)
                    ok = False
                    for (u1, v1), (u2, v2) in (((b1, x), (b2, y)), ((b1, y), (b2, x))):
                        P1 = [pt for pt in points if pt[0] == u1]
                        Q1 = [pt for pt in points if pt[0] == v1]
                        got1 = None
                        for p_ in P1:
                            for q_ in Q1:
                                if p_ == q_:
                                    continue
                                e = try_pair(p_, q_, tries=4)
                                if e is not None:
                                    got1 = (p_, q_, e)
                                    break
                            if got1:
                                break
                        if not got1:
                            continue
                        add_pair(*got1)
                        P2 = [pt for pt in points if pt[0] == u2]
                        Q2 = [pt for pt in points if pt[0] == v2]
                        got2 = None
                        for p_ in P2:
                            for q_ in Q2:
                                if p_ == q_:
                                    continue
                                e = try_pair(p_, q_, tries=4)
                                if e is not None:
                                    got2 = (p_, q_, e)
                                    break
                            if got2:
                                break
                        if got2:
                            add_pair(*got2)
                            ok = True
                            break
                        # undo got1
                        alive[-1] = alive[-2] = False
                        pairs.pop()
                        rebuild(got1[0][0])
                        rebuild(got1[1][0])
                    if ok:
                        pairs.remove((fx, fy))
                        fixed = True
                        break
                    alive[fx] = alive[fy] = True
                    rebuild(x)
                    if y != x:
                        rebuild(y)
                if fixed or budget <= 0:
                    break
            if not fixed:
                break
        # compact the feature list
        keep = [i for i in range(len(feats)) if alive[i]]
        remap = {old: new for new, old in enumerate(keep)}
        feats = [feats[i] for i in keep]
        pairs = [(remap[a_], remap[b_]) for a_, b_ in pairs if a_ in remap and b_ in remap]
        for bi in range(len(blocks)):
            rebuild(bi)
        singles = []
        for bi, b in enumerate(blocks):
            c = len(b["ms"])
            for y, Ky in b["K"].items():
                for e in Ky:
                    if len(b["ech"]) >= b["need"]:
                        break
                    if b["ech"].add(self.embed(y, e, c)):
                        singles.append(len(feats))
                        feats.append((bi, y, e))
            assert len(b["ech"]) == b["need"], (bi, len(b["ech"]), b["need"])
        return feats, pairs, singles

    # --- high functions of the features
    def hi_functions(self, blocks, feats):
        """s_f (77-bit truth tables over h, s_f(0) = 0) with T_b(h) - T_b(0) = sum_f s_f(h) f."""
        n = self.nd
        s = [0] * len(feats)
        for bi, b in enumerate(blocks):
            c = len(b["ms"])
            idx = [i for i, f in enumerate(feats) if f[0] == bi]
            ech = gf2.Echelon()
            for t, i in enumerate(idx):
                assert ech.add(self.embed(feats[i][1], feats[i][2], c), t)
            c0 = b["cols"][0]
            for h in range(1, NH):
                comb = ech.express(b["cols"][h] ^ c0)
                assert comb is not None
                t = 0
                while comb:
                    if comb & 1:
                        s[idx[t]] |= 1 << h
                    comb >>= 1
                    t += 1
        return s

    # --- full compile
    def compile(self, basis: str = "minrank", block_sizes=(1,) * 15, rel=None):
        """basis: 'minrank' (default) or 'monomial'; block_sizes: partition of the 15 low coordinates
        (default: slices, i.e. 15 blocks of one coordinate)."""
        self.kernel()
        self.tensor(basis)
        blocks = self.choose_blocks(sizes_options=(tuple(block_sizes),), rel=rel)
        feats, pairs, singles = self.select(blocks)
        s = self.hi_functions(blocks, feats)
        u = []
        for bi, y, e in feats:
            ms = blocks[bi]["ms"]
            tt = 0
            for i, m in enumerate(ms):
                if y >> i & 1:
                    tt ^= self.coords[m][0]
            u.append(tt)
        self.plan = dict(blocks=[b["ms"] for b in blocks], nfeat=len(feats), npairs=len(pairs),
                         nsingles=len(singles))
        return self.emit(feats, pairs, singles, u, s)

    # --- emission
    def emit(self, feats, pairs, singles, u, s):
        E = Emitter(NSEL + NOUT)
        A = self.A
        lvals = self.l
        hvals = self.h
        # 1. kernel pivots hold c.z
        for c, p in zip(self.kvecs, self.pivots):
            for o in range(NOUT):
                if o != p and c >> o & 1:
                    E.cx(wq(o), wq(p))
        # 2. low function space
        lo = FormSpace(16)
        lo.add(0xFFFF, Form(0, 1))
        for i in range(NLO):
            lo.add(sum(1 << l for l in range(16) if l >> i & 1), Form(1 << i))
        for p, tt in self.wires:
            if tt:
                lo.add(tt, Form(1 << wq(p)))
        uncompute = []   # (anc, formA, formB) in creation order
        sc1, sc2 = E.new(), E.new()

        def build(form, holder):
            m = form.qmask
            while m:
                q = (m & -m).bit_length() - 1
                m &= m - 1
                E.cx(q, holder)
            if form.const:
                E.x(holder)

        def single_qubit(form):
            if form.const == 0 and form.qmask and form.qmask & (form.qmask - 1) == 0:
                return form.qmask.bit_length() - 1
            return None

        def and_into(fa, fb, target):
            qa, qb = single_qubit(fa), single_qubit(fb)
            if qa is None:
                build(fa, sc1)
                qa = sc1
            if qb is None:
                build(fb, sc2)
                qb = sc2
            E.ccx(qa, qb, target)
            if qa == sc1:
                build(fa, sc1)
            if qb == sc2:
                build(fb, sc2)

        while len(lo.forms) < 16:
            tts = list(lo.tts)
            done = False
            for i in range(len(tts)):
                for j in range(i + 1, len(tts)):
                    p = tts[i] & tts[j]
                    if not lo.e.contains(p):
                        anc = E.new()
                        and_into(lo.forms[i], lo.forms[j], anc)
                        uncompute.append((anc, lo.forms[i], lo.forms[j]))
                        lo.add(p, Form(1 << anc))
                        done = True
                        break
                if done:
                    break
            assert done
        nlo = len(uncompute)
        # 3. high function space: standard monomials on h = 0..76, graded lex
        hi = FormSpace(NH)
        hvec = lambda m: sum(1 << h for h in range(NH) if h & m == m)
        monos = sorted(range(128), key=lambda m: (bin(m).count("1"), m))
        mono_q = {}
        for m in monos:
            tt = hvec(m)
            if hi.e.contains(tt):
                continue
            if m == 0:
                hi.add(tt, Form(0, 1))
                continue
            if bin(m).count("1") == 1:
                q = NLO + (m.bit_length() - 1)
                hi.add(tt, Form(1 << q))
                mono_q[m] = q
                continue
            # m = m' * x_v with m' standard (downward closed): pick the highest variable
            v = m.bit_length() - 1
            mp = m ^ (1 << v)
            if mp not in mono_q:
                # try another split
                for v in range(NHB):
                    if m >> v & 1 and (m ^ (1 << v)) in mono_q:
                        mp = m ^ (1 << v)
                        break
            assert mp in mono_q, m
            anc = E.new()
            E.ccx(mono_q[mp], NLO + v, anc)
            uncompute.append((anc, Form(1 << mono_q[mp]), Form(1 << (NLO + v))))
            hi.add(tt, Form(1 << anc))
            mono_q[m] = anc
        assert len(hi.forms) == NH
        nhi = len(uncompute) - nlo
        # 4. products
        prods = []  # (fa, fb, e) for the residual computation
        for fi, fj in pairs:
            (_, _, e) = feats[fi]
            assert feats[fj][2] == e
            prods.append((u[fi], s[fj], u[fj], s[fi], e))
        for fi in singles:
            prods.append((u[fi], 0, 0, s[fi], feats[fi][2]))
        prods = [(ua, sa, ub, sb, self.d_to_out(e)) for ua, sa, ub, sb, e in prods]
        for ua, sa, ub, sb, e in prods:
            ca = lo.form_of(ua) ^ hi.form_of(sa)
            cb = lo.form_of(ub) ^ hi.form_of(sb)
            outs = [self.free_out[i] for i in range(self.nout) if e >> i & 1]
            t = outs[0]
            for o in outs[1:]:
                E.cx(wq(t), wq(o))
            and_into(ca, cb, wq(t))
            for o in outs[1:]:
                E.cx(wq(t), wq(o))
        # 5. residual (exact, on all addresses)
        resid = [int(x) for x in self.F]
        lbit = lambda tt: np.array([(tt >> int(l)) & 1 for l in range(16)], np.uint8)[lvals]
        hbit = lambda tt: np.array([(tt >> h) & 1 for h in range(NH)], np.uint8)[hvals]
        for ua, sa, ub, sb, e in prods:
            va = lbit(ua) ^ hbit(sa)
            vb = lbit(ub) ^ hbit(sb)
            prod = va & vb
            eo = 0
            for i in range(self.nout):
                if e >> i & 1:
                    eo |= 1 << self.free_out[i]
            nz = np.nonzero(prod)[0]
            for a in nz:
                resid[a] ^= eo
        for o in self.free_out:
            r = np.array([(x >> o) & 1 for x in resid], np.uint8)
            Bh = np.zeros(NH, np.uint8)
            Bh[hvals[lvals == 0]] = r[lvals == 0]
            Al = np.zeros(16, np.uint8)
            h0 = hvals == 0
            Al[lvals[h0]] = r[h0] ^ Bh[0]
            if not np.array_equal(Al[lvals] ^ Bh[hvals], r):
                raise AssertionError(f"k{self.k}: residual of output {o} is not low + high")
            ftl = lo.form_of(sum(int(Al[l]) << l for l in range(16)))
            fth = hi.form_of(sum(int(Bh[h]) << h for h in range(NH)))
            f = ftl ^ fth
            m = f.qmask
            while m:
                q = (m & -m).bit_length() - 1
                m &= m - 1
                E.cx(q, wq(o))
            if f.const:
                E.x(wq(o))
        # 6. uncompute caches (reverse order), then complete the pivots
        for anc, fa, fb in reversed(uncompute):
            qa, qb = single_qubit(fa), single_qubit(fb)
            if qa is None:
                build(fa, sc1)
                qa = sc1
            if qb is None:
                build(fb, sc2)
                qb = sc2
            E.hmr_fix(anc, qa, qb)
            if qa == sc1:
                build(fa, sc1)
            if qb == sc2:
                build(fb, sc2)
        for c, p in zip(self.kvecs, self.pivots):
            for o in range(NOUT):
                if o != p and c >> o & 1:
                    E.cx(wq(o), wq(p))
        self.stats = dict(k=self.k, toffoli=E.ntof, products=len(prods), pairs=len(pairs), singles=len(singles),
                          lo_cache=nlo, hi_cache=nhi, qubits=E.nq, kernel=len(self.kvecs),
                          lo_wires=sum(1 for _, t in self.wires if t), blocks=self.plan["blocks"])
        return E.text(), self.stats


# ------------------------------------------------------------------------------------------- driver
# (block sizes, relations per block size) tried for every loader; the cheapest verified plan is kept.
# r = None keeps every relation of the block, r = int keeps the slice relations + r seeded extra ones.
DEFAULT_OPTIONS = (
    ((1,) * 15, None),
    ((3,) * 5, None),
    ((4, 4, 4, 3), {4: 11, 3: 0}),
    ((4, 4, 4, 3), {4: 12, 3: 0}),
    ((4, 4, 4, 3), {4: 13, 3: 0}),
    ((4, 4, 4, 3), {4: 15}),
    ((5, 5, 5), {5: 10}),
)


def compile_best(words, k, options=DEFAULT_OPTIONS, seeds=(0,), basis="minrank", log=None, address_only=False,
                 row76="affine"):
    """Compile loader k with every (option, seed); return (kmx text, stats) of the fewest Toffolis.
    Ties keep the first option in the list order (deterministic)."""
    best = None
    tried = []
    for oi, (sizes, rel) in enumerate(options):
        for seed in seeds:
            c = LoaderCompiler(words, k, seed=seed, address_only=address_only, row76=row76)
            try:
                txt, st = c.compile(basis=basis, block_sizes=sizes, rel=rel)
            except AssertionError as ex:  # a plan that cannot be completed (should not happen)
                tried.append((oi, seed, None))
                continue
            tried.append((oi, seed, st["toffoli"]))
            if best is None or st["toffoli"] < best[1]["toffoli"]:
                st = dict(st, option=oi, seed=seed, sizes=list(sizes), rel=rel)
                best = (txt, st)
    if log:
        log(f"k{k}: tried {tried} -> {best[1]['toffoli']} (option {best[1]['option']}, seed {best[1]['seed']})")
    best[1]["tried"] = tried
    return best


def compile_family(words, out_dir, options=DEFAULT_OPTIONS, seeds=(0,), ks=range(15), log=print, address_only=False,
                   row76="affine"):
    """Write angle_k_{k}.kmb (binary, kickmix writer) for every k; returns the per-loader stats."""
    import kickmix as km
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for k in ks:
        txt, st = compile_best(words, k, options=options, seeds=seeds, log=log, address_only=address_only,
                               row76=row76)
        km.Circuit(txt).to_file(str(out / f"angle_k_{k}.kmb"), format="kmb")
        stats[k] = st
    return stats


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="compile the 15 ANGLE_k loaders from an npz with angle_words")
    ap.add_argument("npz")
    ap.add_argument("out")
    ap.add_argument("--ks", default="0-14")
    ap.add_argument("--address-only", action="store_true", help="Eq. 72 XOR-oracle mode (no word bit as control)")
    ap.add_argument("--row76", default="affine", choices=("affine", "span"),
                    help="completion of the missing cells of row h = 76 (span: adds no mixed dimension)")
    a = ap.parse_args()
    lo_, hi_ = (int(x) for x in a.ks.split("-")) if "-" in a.ks else (int(a.ks), int(a.ks))
    words = np.load(a.npz)["angle_words"]
    st = compile_family(words, a.out, ks=range(lo_, hi_ + 1), address_only=a.address_only, row76=a.row76)
    print(json.dumps({k: {kk: v[kk] for kk in ("toffoli", "products", "lo_cache", "hi_cache", "qubits", "option")}
                      for k, v in st.items()}, indent=1))
