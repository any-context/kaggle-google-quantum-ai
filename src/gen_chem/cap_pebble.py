"""cap_pebble: fit a chain loader's own (cheaper) schedule into the 128-qubit cap as an Eq. 72 XOR oracle.

Own code (2026-11-23, build/gen/cap-pebble/NOTES.md). P32's maoxin loaders (3,357 T/pass) read the previous batch
only through the wires W_j = z_j5 ^ z_j6, which on the verifier's chain equal a low monomial m_j(l) = x_a x_b.
An address-only version needs m_j on its own z-free qubit: +1 AND per wire and +3 (kept slots) / +5 (wired slots)
live qubits on top of the source's 82 workspace qubits, i.e. 131 / 133 qubits (93 z-free dims at most fit).

This module keeps the source's own gates and qubit contents (its rank-level packing is what makes it cheap) and
removes the wire qubits where there is no room ("wire absorption"):
  1. `rewire`: every use of word j's bit-6 qubit (except the word-linear CX bit5 -> bit6 at both ends) is moved to
     a virtual qubit W_j holding m_j (CCX from the selection before its first use, measured uncompute after its
     last use). Exact (z-linear, loads delta_k) at 128 + #wires qubits.
  2. error model (`Absorber`): inside a wire's phantom interval W_j is not a qubit; every qubit carries an error
     bit E^j (our value = rewired value + E^j m_j). CX transports E; dropping "CX W_j -> x" sets E_x ^= 1; HMR and
     Z of an erroneous qubit get a free extra fixup CZ(x_a, x_b) (deferred to a point where the selection is
     affine); CCX / CZ controls must have E = 0. With the errors of the live workspace qubits at a window start
     as unknowns, every control use is one GF(2) linear row.
  3. windows (`plan`): per wire, maximal windows (latest end before the first inconsistent row = the fewest
     windows; a small branch over 'latest end' / 'latest end with an idle qubit'); at a window start the errors are
     re-set to a solution by ONE Toffoli (m_j into an idle qubit, CX fan-out, measured uncompute; 2 without an
     idle qubit). A wire is physical while an idle qubit exists (start of the circuit, and around direct control
     uses at the end), and switching physical -> phantom is free (CX fan-out of W_j, then measure it).
     Carrier blocks built ON a wire qubit are moved onto one of their own sources.
  4. `emit`: the source's gates (original classical bits renamed to fresh unique ones), the injections, the extra
     fixups; checked by xor_family (static z-linearity proof + simulation of delta_k at z = 0).

    cd src
    ../.venv/bin/python -m gen_chem.cap_pebble loader SRC.kmb WORDS.npz K OUT.kmb
    ../.venv/bin/python -m gen_chem.cap_pebble family SRC_DIR WORDS.npz OUT_DIR [--ks 1,5,7,11]
    ../.venv/bin/python gen_chem/tests/test_cap_pebble.py
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NSEL, BROT, J = 11, 7, 5
NOUT = BROT * J
WS0 = NSEL + NOUT
QCAP = 128
NA = 1219
BIT0 = 100000          # fresh classical bit names b100000...


def _kickmix():
    p = str(ROOT / "data" / "kickmix")
    if p not in sys.path:
        sys.path.insert(0, p)
    import kickmix as km  # noqa: E402
    return km


# ------------------------------------------------------------------------------------------- ops
@dataclass
class Op:
    name: str
    qs: list
    bit: str | None = None       # HMR/M/MR record
    cond: str | None = None      # "if bN"

    def text(self, m=None) -> str:
        qs = self.qs if m is None else [m(q) for q in self.qs]
        s = self.name + " " + " ".join(f"q{q}" for q in qs)
        if self.bit is not None:
            s += f" {self.bit}"
        if self.cond is not None:
            s += f" if {self.cond}"
        return s


def parse(circuit) -> list:
    ops = []
    for line in str(circuit).splitlines():
        w = line.split()
        if not w or w[0] in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        cond = None
        if "if" in w:
            i = w.index("if")
            cond = " ".join(w[i + 1:])
            w = w[:i]
        qs = [int(t[1:]) for t in w[1:] if t.startswith("q")]
        bits = [t for t in w[1:] if t.startswith("b")]
        name = w[0]
        if name in ("HMR", "MR", "M", "R"):
            assert len(qs) == 1 and len(bits) <= 1, line
            ops.append(Op(name, qs, bits[0] if bits else None, cond))
        else:
            ar = {"CX": 2, "CZ": 2, "CCX": 3, "CCZ": 3, "X": 1, "Z": 1, "SWAP": 2}[name]
            assert len(qs) % ar == 0 and not bits, line
            for i in range(0, len(qs), ar):
                ops.append(Op(name, qs[i:i + ar], None, cond))
    return ops


# ------------------------------------------------------------------------------------------- polynomials over sel
# quadratic polynomial = int bitmask: bit 0 const, bit 1+i x_i, bit QI[i][j] x_i x_j (i < j)
QI = [[0] * NSEL for _ in range(NSEL)]
_n = 1 + NSEL
for _i in range(NSEL):
    for _j in range(_i + 1, NSEL):
        QI[_i][_j] = QI[_j][_i] = _n
        _n += 1
LINMASK = (1 << (1 + NSEL)) - 1          # const + linear


def is_affine(p: int) -> bool:
    return p & ~LINMASK == 0


def lin_vars(p: int):
    return [i for i in range(NSEL) if p >> (1 + i) & 1]


def mul_affine(a: int, b: int) -> int:
    """product of two affine polys (x_i^2 = x_i)."""
    ca, cb = a & 1, b & 1
    va, vb = lin_vars(a), lin_vars(b)
    r = ca & cb
    if ca:
        r ^= b & ~1
    if cb:
        r ^= a & ~1
    for i in va:
        for j in vb:
            r ^= (1 << (1 + i)) if i == j else (1 << QI[i][j])
    return r


def quad_terms(p: int):
    out = []
    for i in range(NSEL):
        for j in range(i + 1, NSEL):
            if p >> QI[i][j] & 1:
                out.append((i, j))
    return out


def dickson(p: int):
    """p = sum_i l_i * l'_i + affine (l affine forms over sel, no const); minimal number of pairs (rank / 2).
    Returns (pairs, affine residual)."""
    pairs = []
    q = p
    while q & ~LINMASK:
        a, b = quad_terms(q)[0]
        La, Lb = 0, 0                 # q = x_a x_b + x_a La + x_b Lb + R
        for i, j in quad_terms(q):
            if (i, j) == (a, b):
                continue
            if a in (i, j):
                o = j if i == a else i
                La ^= 1 << (1 + o)
            elif b in (i, j):
                o = j if i == b else i
                Lb ^= 1 << (1 + o)
        u = (1 << (1 + a)) ^ Lb
        v = (1 << (1 + b)) ^ La
        pairs.append((u, v))
        q ^= mul_affine(u, v)
    assert is_affine(q)
    return pairs, q


def mc(p: int) -> int:
    return len(dickson(p)[0])


# ------------------------------------------------------------------------------------------- rewire
def wire_poly(words: np.ndarray, k: int, j: int) -> int:
    """the chain value of z_{j,5} ^ z_{j,6} (batch k-1) as a polynomial over the selection bits (low ANF)."""
    B = np.asarray(words, np.int64)[:, J * (k - 1) + j]
    v = ((B >> 5) ^ (B >> 6)) & 1
    a = np.arange(len(v))
    lo = a & 15
    tab = np.zeros(16, np.int64)
    tab[lo[:16]] = v[:16]
    if not np.array_equal(tab[lo], v):
        raise ValueError(f"k{k} wire {j}: not a low function on the chain")
    anf = list(tab)
    for b in range(4):
        for x in range(16):
            if x >> b & 1:
                anf[x] ^= anf[x ^ (1 << b)]
    p = 0
    for m in range(16):
        if not anf[m]:
            continue
        vs = [i for i in range(4) if m >> i & 1]
        if len(vs) == 0:
            p ^= 1
        elif len(vs) == 1:
            p ^= 1 << (1 + vs[0])
        elif len(vs) == 2:
            p ^= 1 << QI[vs[0]][vs[1]]
        else:
            raise ValueError(f"k{k} wire {j}: cubic wire monomial")
    return p


def rewire(ops: list, nq: int, words: np.ndarray, k: int):
    """move every non word-linear use of the bit-6 wire qubits onto fresh virtual qubits holding m_j.
    Returns (ops, nq_virtual, wires {virtual qubit: poly})."""
    b5 = {NSEL + BROT * j + 5: j for j in range(J)}
    b6 = {NSEL + BROT * j + 6: j for j in range(J)}
    used = sorted({b6[q] for o in ops for q in o.qs if q in b6
                   and not (o.name == "CX" and o.qs[0] in b5 and b5[o.qs[0]] == b6[o.qs[1]] and o.qs[1] == q)})
    if not used:
        return list(ops), nq, {}
    if k == 0:
        raise ValueError("k0 loaders read no previous batch")
    wq = {j: nq + n for n, j in enumerate(used)}
    polys = {wq[j]: wire_poly(words, k, j) for j in used}
    new = []
    first, last = {}, {}
    for o in ops:
        if o.name == "CX" and o.qs[0] in b5 and o.qs[1] in b6 and b5[o.qs[0]] == b6[o.qs[1]]:
            new.append(o)
            continue
        qs = [wq[b6[q]] if q in b6 and b6[q] in wq else q for q in o.qs]
        n = len(new)
        for q in qs:
            if q in polys:
                first.setdefault(q, n)
                last[q] = n
        new.append(Op(o.name, qs, o.bit, o.cond))
    nv = nq + len(used)
    bits = {w: f"b{BIT0 - 1 - (w - nq)}" for w in polys}
    # pass 1: computes at the start, uncomputes at the end (pristine selection) -> selection contents per op
    pre = [x for w, p in polys.items() for x in _compute_ops(p, w, None)]
    post = [x for w, p in polys.items() for x in _uncompute_ops(p, w, None, bits[w])]
    an = analyse(pre + new + post, nv)
    selc = an.selc[len(pre):len(pre) + len(new)] + [SEL_PRISTINE]
    # pass 2: compute just before the first use, uncompute just after the last use, at affine selection points
    ins = {}
    for w, p in polys.items():
        i = first[w]
        while selc[i] is None:
            i -= 1
        ins.setdefault(i, []).extend(_compute_ops(p, w, selc[i]))
        i = last[w] + 1
        while selc[i] is None:
            i += 1
        ins.setdefault(i, []).extend(_uncompute_ops(p, w, selc[i], bits[w]))
    out = []
    for n, o in enumerate(new):
        out.extend(ins.get(n, []))
        out.append(o)
    out.extend(ins.get(len(new), []))
    return out, nv, polys


# ------------------------------------------------------------------------------------------- selection-carrier gates
def _carrier_pair(u: int, v: int, selc):
    """carriers for the affine forms u, v (over x) given the selection qubits' current affine contents selc[i]
    (an invertible affine system). Returns (ops_build, c1, c2, ops_unbuild) with the product u v = value(c1)*value(c2)
    possibly after the rewrite (u, v) -> (u, u + v + 1) / (u + v + 1, v)."""
    # express a form in terms of current qubit contents: solve over GF(2)
    inv = _sel_inverse(selc)

    def expr(f):
        """qubit set S and const c with sum_{s in S} selc[s] + c = f."""
        lin = f & ~1
        S = 0
        for i in range(NSEL):
            if lin >> (1 + i) & 1:
                S ^= inv[i]
        c = f & 1
        for s in range(NSEL):
            if S >> s & 1:
                c ^= selc[s] & 1
        return S, c

    for a, b in ((u, v), (u, u ^ v ^ 1), (u ^ v ^ 1, v)):
        Sa, ca = expr(a)
        Sb, cb = expr(b)
        da, db = Sa & ~Sb, Sb & ~Sa
        if da and db:
            c1 = (da & -da).bit_length() - 1
            c2 = (db & -db).bit_length() - 1
            build = []
            for s in range(NSEL):
                if Sa >> s & 1 and s != c1:
                    build.append(Op("CX", [s, c1]))
            if ca:
                build.append(Op("X", [c1]))
            for s in range(NSEL):
                if Sb >> s & 1 and s != c2:
                    build.append(Op("CX", [s, c2]))
            if cb:
                build.append(Op("X", [c2]))
            return build, c1, c2, list(reversed(build))
    raise RuntimeError(f"no carrier pair for {u:#x} {v:#x}")


def _sel_inverse(selc):
    """inv[i] = bitmask of selection qubits whose contents sum (linear part) to x_i."""
    rows = []
    for s in range(NSEL):
        rows.append([(selc[s] >> 1) & ((1 << NSEL) - 1), 1 << s])
    inv = [None] * NSEL
    # gaussian elimination
    piv = {}
    for r in rows:
        v, t = r
        for b in sorted(piv, reverse=True):
            if v >> b & 1:
                v ^= piv[b][0]
                t ^= piv[b][1]
        if v == 0:
            raise RuntimeError("selection contents not invertible")
        hb = v.bit_length() - 1
        # reduce existing rows
        for b2 in list(piv):
            if piv[b2][0] >> hb & 1:
                piv[b2] = (piv[b2][0] ^ v, piv[b2][1] ^ t)
        piv[hb] = (v, t)
    for b, (v, t) in piv.items():
        # full reduction: make each pivot row a unit vector
        pass
    # back-substitute to unit vectors
    keys = sorted(piv)
    for b in keys:
        v, t = piv[b]
        for b2 in keys:
            if b2 != b and v >> b2 & 1:
                v ^= piv[b2][0]
                t ^= piv[b2][1]
        piv[b] = (v, t)
    for b in keys:
        v, t = piv[b]
        assert v == 1 << b, (b, v)
        inv[b] = t
    return inv


SEL_PRISTINE = [1 << (1 + i) for i in range(NSEL)]


def _compute_ops(p: int, q: int, selc):
    """fresh qubit q <- p (rank/2 CCX + CX/X)."""
    selc = SEL_PRISTINE if selc is None else selc
    pairs, res = dickson(p)
    out = []
    for u, v in pairs:
        b, c1, c2, ub = _carrier_pair(u, v, selc)
        out += b + [Op("CCX", [c1, c2, q])] + ub
    out += _affine_ops(res, q, selc)
    return out


def _affine_ops(res: int, q: int, selc):
    inv = _sel_inverse(selc)
    S = 0
    for i in range(NSEL):
        if res >> (1 + i) & 1:
            S ^= inv[i]
    c = res & 1
    out = []
    for s in range(NSEL):
        if S >> s & 1:
            out.append(Op("CX", [s, q]))
            c ^= selc[s] & 1
    if c:
        out.append(Op("X", [q]))
    return out


def _uncompute_ops(p: int, q: int, selc, bit: str):
    """measured uncompute of q holding p: strip the affine part, HMR, CZ fixups of the Dickson pairs."""
    selc = SEL_PRISTINE if selc is None else selc
    pairs, res = dickson(p)
    out = _affine_ops(res, q, selc)
    out.append(Op("HMR", [q], bit))
    for u, v in pairs:
        b, c1, c2, ub = _carrier_pair(u, v, selc)
        out += b + [Op("CZ", [c1, c2], None, bit)] + ub
    return out


# ------------------------------------------------------------------------------------------- symbolic analysis
@dataclass
class Analysis:
    nv: int
    acc: dict          # virtual ws qubit -> list of op indices
    content: dict      # (q, op index) -> (poly, nc, z) after op  (only at access times)
    selc: list         # per op index: selection contents before the op (list) or None if not affine
    live: np.ndarray   # per op: resident virtual ws qubits
    hmr_of: dict       # op index of HMR -> list of op indices of its conditioned fixups
    segments: dict     # q -> list of (start, end) op index ranges (inclusive) where q is non-zero/accessed


def analyse(ops: list, nv: int) -> Analysis:
    P = [0] * nv
    NC = [0] * nv
    Z = [0] * nv
    for i in range(NSEL):
        P[i] = 1 << (1 + i)
    for o in range(NOUT):
        Z[NSEL + o] = 1 << o
    natom = 0
    acc = {q: [] for q in range(WS0, nv)}
    content = {}
    selc = []
    last_bit_hmr = {}
    hmr_of = {}
    for n, o in enumerate(ops):
        sc = None
        if all(NC[i] == 0 and Z[i] == 0 and is_affine(P[i]) for i in range(NSEL)):
            sc = [P[i] for i in range(NSEL)]
        selc.append(sc)
        if o.cond is not None:
            hmr_of.setdefault(last_bit_hmr[o.cond], []).append(n)
        if o.name == "CX":
            c, t = o.qs
            P[t] ^= P[c]
            NC[t] ^= NC[c]
            Z[t] ^= Z[c]
        elif o.name == "X":
            P[o.qs[0]] ^= 1
        elif o.name == "CCX":
            a, b, t = o.qs
            assert Z[a] == 0 and Z[b] == 0, (n, o.text())
            if NC[a] == 0 and NC[b] == 0 and is_affine(P[a]) and is_affine(P[b]):
                P[t] ^= mul_affine(P[a], P[b])
            else:
                NC[t] ^= 1 << natom
                natom += 1
        elif o.name in ("HMR", "MR", "R"):
            q = o.qs[0]
            P[q] = NC[q] = Z[q] = 0
            if o.bit is not None:
                last_bit_hmr[o.bit] = n
                hmr_of.setdefault(n, [])
        elif o.name in ("CZ", "Z"):
            assert all(Z[q] == 0 for q in o.qs), (n, o.text())
        else:
            raise ValueError(o.text())
        for q in o.qs:
            if q >= WS0:
                acc[q].append(n)
                content[(q, n)] = (P[q], NC[q], Z[q])
    T = len(ops)
    diff = np.zeros(T + 1, np.int64)
    segments = {}
    for q, a in acc.items():
        segs = []
        start = None
        for n in a:
            if start is None:
                start = n
            p, nc, z = content[(q, n)]
            if p == 0 and nc == 0 and z == 0:
                segs.append((start, n))
                start = None
        if start is not None:
            raise RuntimeError(f"virtual qubit {q} not clean at the end")
        segments[q] = segs
        for s, e in segs:
            diff[s] += 1
            diff[e + 1] -= 1
    live = np.cumsum(diff)[:T]
    return Analysis(nv, acc, content, selc, live, hmr_of, segments)




# ------------------------------------------------------------------------------------------- wire absorption
# Error model. Our circuit = the rewired circuit with the wire qubits W_j absent ("phantom") inside [s, e).
# Every qubit q carries an error E_q in GF(2)^nw: E_q^j = 1 iff our q differs from the rewired q by m_j.
#   CX a -> b: E_b ^= E_a (a phantom W at rest has E = e_j: dropping CX W -> b leaves b off by m_j).
#   sensitive use (CCX / CCZ / CZ / Z operand): E must be 0.   HMR: free fixup CZ(m_j) per set bit.
#   injection (CCX of m_j's Dickson pair into q): E_q ^= e_j, 1 Toffoli.
# Inside a window the errors at its start are unknowns; every sensitive use is a GF(2) linear equation on them.
# A window ends where the system turns inconsistent; there the errors are re-set by injections (the transition).


class _Ech:
    """echelon rows (lin mask over unknowns) with an nw-bit right-hand side."""

    def __init__(self):
        self.rows = {}

    def add(self, lin: int, rhs: int) -> bool:
        while lin:
            p = lin.bit_length() - 1
            r = self.rows.get(p)
            if r is None:
                self.rows[p] = (lin, rhs)
                return True
            lin ^= r[0]
            rhs ^= r[1]
        return rhs == 0

    def solve(self, nunk: int, nw: int, prefer=None):
        """per wire j: a solution vector (int over unknowns); prefer[j] (an int) is returned when it solves."""
        # back substitution from low pivots: rows sorted by pivot ascending, free vars = 0 (or prefer)
        sols = []
        piv = sorted(self.rows)
        for j in range(nw):
            if prefer is not None and self.satisfies(prefer[j], j):
                sols.append(prefer[j])
                continue
            x = 0
            for p in piv:
                lin, rhs = self.rows[p]
                rest = lin & ~(1 << p)
                val = ((rhs >> j) & 1) ^ (bin(rest & x).count("1") & 1)
                if val:
                    x |= 1 << p
            assert self.satisfies(x, j)
            sols.append(x)
        return sols

    def satisfies(self, x: int, j: int) -> bool:
        for lin, rhs in self.rows.values():
            if (bin(lin & x).count("1") & 1) != ((rhs >> j) & 1):
                return False
        return True


SENSITIVE = ("CCX", "CCZ", "CZ")       # Z on an off-by-m_j qubit: extra phase (-1)^m_j, fixed for free


class Absorber:
    """wire absorption for one rewired loader (ops with virtual wire qubits nq..nv-1)."""

    def __init__(self, ops, nq, nv, polys, qcap=QCAP, log=print):
        self.ops, self.nq, self.nv, self.polys, self.qcap, self.log = ops, nq, nv, polys, qcap, log
        self.W = sorted(polys)
        self.nw = len(self.W)
        self.jof = {w: j for j, w in enumerate(self.W)}
        self.an = analyse(ops, nv)
        T = len(ops)
        self.T = T
        # per op: is each wire at rest (content == m_j) / inside a carrier block
        self.rest = {}
        an = self.an
        for w in self.W:
            arr = np.ones(T + 1, bool)
            acc = an.acc[w]
            for x, y in zip(acc, acc[1:]):
                p, nc, _ = an.content[(w, x)]
                if not (p == polys[w] and nc == 0):
                    arr[x + 1:y + 1] = False
            self.rest[w] = arr
        # occupancy of the physical qubits WS0..nq-1 per op (resident in the rewired circuit)
        occ = np.zeros((nq, T + 1), bool)
        for q in range(WS0, nq):
            for s0, e0 in an.segments[q]:
                occ[q, s0:e0 + 1] = True
        self.occ = occ
        self.aff = np.array([sc is not None for sc in an.selc] + [True])
        self.blocks = self._blocks()
        self.debug = False
        self.phantom_to_end = True
        self.trace = []

    # -- carrier blocks on wire qubits: W is a CX target (content != m_j) between build and unbuild
    def _blocks(self):
        an, ops = self.an, self.ops
        out = {}
        for w in self.W:
            acc = an.acc[w]
            cur = None
            for n in acc:
                o = ops[n]
                p, nc, _ = an.content[(w, n)]
                at_rest = p == self.polys[w] and nc == 0
                if cur is None and not at_rest and o.name == "CX" and o.qs[1] == w:
                    cur = [n]
                elif cur is not None:
                    cur.append(n)
                    if at_rest:
                        out.setdefault(w, []).append(cur)
                        cur = None
            assert cur is None
        # carrier per block: a ws source of a CX x -> W in the block, not accessed elsewhere in the block range
        self.block_of = {}     # op index -> (w, carrier)
        for w, bl in out.items():
            for b in bl:
                lo, hi = b[0], b[-1]
                srcs = [ops[n].qs[0] for n in b if ops[n].name == "CX" and ops[n].qs[1] == w]
                cands = [x for x in dict.fromkeys(srcs) if WS0 <= x < self.nq]
                pick = None
                for c in cands:
                    others = [n for n in self.an.acc[c] if lo <= n <= hi and n not in b]
                    if others:
                        continue
                    # every non-build W op must see c's CX applied an odd number of times
                    par = 0
                    ok = True
                    for n in b:
                        o = ops[n]
                        if o.name == "CX" and o.qs[1] == w:
                            if o.qs[0] == c:
                                par ^= 1
                        elif not par:
                            ok = False
                    if ok:
                        pick = c
                        break
                if pick is None:
                    raise RuntimeError(f"no carrier for the block on wire {w} at ops {lo}..{hi}")
                for n in range(lo, hi + 1):
                    self.block_of.setdefault(n, {})[w] = pick
        return out

    def in_block(self, n):
        return n in self.block_of

    def free_phys(self, n):
        """a physical workspace qubit idle at op n (between n-1 and n) in our circuit."""
        for q in range(self.qcap - 1, WS0 - 1, -1):
            if q >= self.nq or not (self.occ[q, n] or (n > 0 and self.occ[q, n - 1])):
                return q
        return None

    def eligible(self, n):
        return bool(self.aff[n]) and not self.in_block(n) and all(self.rest[w][n] for w in self.W) \
            if n < self.T else True

    # -- symbolic simulation of wire j's error component on [p, stop) with unknown errors at p
    def sim(self, p, stop, E0, j, unknown=True, final=False):
        """E0: dict qubit -> 0/1 (component j at p). If unknown: every ws qubit live across p gets an unknown.
        Returns (ech, f, uq, con) with f = first op whose row is inconsistent (or stop)."""
        ops, an = self.ops, self.an
        lin = [0] * self.nv
        con = [0] * self.nv
        uq = []
        for q, v in E0.items():
            con[q] = v
        if unknown:
            for q in range(WS0, self.nq):
                if self.occ[q, p] and (p == 0 or self.occ[q, p - 1]):
                    lin[q] = 1 << len(uq)
                    con[q] = 0
                    uq.append(q)
        wj = self.W[j]
        for w in self.W:
            lin[w] = 0
            con[w] = 1 if w == wj else 0
        ech = _Ech()
        segend = self._segend
        for n in range(p, stop):
            o = ops[n]
            if o.name == "CX":
                a, b = o.qs
                lin[b] ^= lin[a]
                con[b] ^= con[a]
            elif o.name in SENSITIVE:
                qs = o.qs[:2] if o.name == "CCX" else o.qs
                for q in qs:
                    if lin[q] or con[q]:
                        if not ech.add(lin[q], con[q]):
                            return ech, n, uq, None
            elif o.name in ("HMR", "MR", "R"):
                q = o.qs[0]
                if q not in self.polys:
                    lin[q] = con[q] = 0
            for q in segend.get(n, ()):
                if o.name not in ("HMR", "MR", "R") or o.qs[0] != q:
                    lin[q] = con[q] = 0          # cleaned by CX: residual m-error measured out (free)
            if self.rest[wj][n + 1]:             # a phantom wire at rest is exactly "off by m_j"
                lin[wj] = 0
                con[wj] = 1
        if final:                                # soft rows: no error left on the words / selection
            e2 = _Ech()
            e2.rows = dict(ech.rows)
            if all(e2.add(lin[q], con[q]) for q in range(WS0) if lin[q] or con[q]):
                ech = e2
        return ech, stop, uq, con

    def concrete(self, p, stop, E0, j):
        ech, f, uq, con = self.sim(p, stop, E0, j, unknown=False)
        assert f == stop, ("inconsistent concrete window", j, p, stop, f)
        return {q: 1 for q in range(self.nv) if con[q] and q not in self.polys}

    def _direct_uses(self, w):
        """ops where the wire is a control outside a carrier block (it must be physical there)."""
        out = []
        for n in self.an.acc[w]:
            o = self.ops[n]
            if w in self.block_of.get(n, {}):
                continue
            if o.name in SENSITIVE:
                ctl = o.qs[:2] if o.name == "CCX" else o.qs
                if w in ctl:
                    out.append(n)
        return out

    def _windows(self, j, s, e, final_rows, depth=5):
        """min-cost window cover of [s, e) for wire j (branching over 'latest end' / 'latest end with a free
        slot', `depth` levels deep, the rest greedy). Returns (cost, [(p, flips)], end_fix)."""
        memo = {}

        def run(p, Ej, d):
            ech, f, uq, con = self.sim(p, e, Ej, j, final=final_rows)
            ends = []
            if f >= e:
                ends = [e]
            else:
                end = endf = None
                for n in range(f, p, -1):
                    if self.eligible(n):
                        if end is None:
                            end = n
                        if self.free_phys(n) is not None:
                            endf = n
                            break
                if end is None:
                    raise RuntimeError(f"wire {j}: window at {p} cannot be extended (first conflict at {f})")
                ends = [end] if (endf is None or endf == end or d <= 0) else [end, endf]
                if d <= 0 and endf is not None and (end - endf) <= 0.1 * (end - p):
                    ends = [endf]
            best = None
            for end in ends:
                if end != f or f >= e:
                    ech2, f2, uq, _ = self.sim(p, end, Ej, j, final=final_rows and end >= e)
                    assert f2 == end, (p, end, f2)
                else:
                    ech2 = ech
                prev = sum(Ej.get(q, 0) << i for i, q in enumerate(uq))
                sol = ech2.solve(len(uq), 1, prefer=[prev])[0]
                physical_start = p == s and self.W[j] in self.start_phys
                free = self.free_phys(p)
                dd = sol ^ prev
                if dd and bin(dd).count("1") > 1 and free is None and not physical_start:
                    for i in range(len(uq)):
                        if ech2.satisfies(prev ^ (1 << i), 0):
                            sol = prev ^ (1 << i)
                            break
                dd = sol ^ prev
                flips = [uq[i] for i in range(len(uq)) if dd >> i & 1]
                c = 0
                if flips and not physical_start:
                    c = mc(self.polys[self.W[j]]) * (1 if (len(flips) == 1 or free is not None) else 2)
                E_at_p = {q: v for q, v in Ej.items() if q not in uq}
                for i, q in enumerate(uq):
                    if sol >> i & 1:
                        E_at_p[q] = 1
                Ej2 = self.concrete(p, end, E_at_p, j)
                if end >= e:
                    fix = 0
                    if e >= self.T:
                        bad = [q for q in Ej2 if q < WS0]
                        fix = mc(self.polys[self.W[j]]) if bad else 0
                    tot, path, endfix = c + fix, [(p, flips)], fix
                else:
                    sub = run(end, Ej2, d - 1)
                    tot, path, endfix = c + sub[0], [(p, flips)] + sub[1], sub[2]
                if best is None or tot < best[0]:
                    best = (tot, path, endfix)
            return best

        return run(s, {}, depth)

    def plan(self, depth: int = 5):
        T = self.T
        an = self.an
        first = {w: an.acc[w][0] for w in self.W}
        last = {w: an.acc[w][-1] for w in self.W}
        self._segend = {}
        for q in range(WS0, self.nq):
            for s0, e0 in an.segments[q]:
                self._segend.setdefault(e0, []).append(q)
        mid = T // 2
        self.s, self.e, self.start_phys, self.end_phys = {}, {}, {}, {}
        hosts = []                                  # (lo, hi, q) physical wire residencies
        def idle(lo, hi):
            for q in range(self.qcap - 1, WS0 - 1, -1):
                if any(not (h1 < lo or h0 > hi) and hq == q for h0, h1, hq in hosts):
                    continue
                if q >= self.nq or not self.occ[q, max(lo - 1, 0):hi + 2].any():
                    return q
            return None
        for w in self.W:
            du = self._direct_uses(w)
            early = [n for n in du if n < mid]
            late = [n for n in du if n >= mid]
            lo_s = max(early) + 1 if early else first[w]
            s = None
            for n in range(T, lo_s - 1, -1):     # latest switch point with a slot since the compute
                if not self.eligible(n):
                    continue
                q = idle(first[w], n)
                if q is not None:
                    s = n
                    self.start_phys[w] = q
                    hosts.append((first[w], n, q))
                    break
            if s is None:
                if early:
                    raise RuntimeError(f"wire {w}: no slot for its early direct uses")
                # phantom from before its first use: the first window's errors are injected at an eligible
                # point with an idle qubit (1 Toffoli; the wire's own compute is skipped)
                s = first[w]
                for n in range(first[w], -1, -1):
                    if self.eligible(n) and self.free_phys(n) is not None and \
                            not any(h0 <= n <= h1 for h0, h1, hq in hosts if hq == self.free_phys(n)):
                        s = n
                        break
            e = T
            if late or not self.phantom_to_end:
                e = None
                for n in range(s, min(late) + 1 if late else T + 1):
                    if not self.eligible(n):
                        continue
                    q = idle(n, max(n, last[w]))
                    if q is not None:
                        e = n
                        self.end_phys[w] = q
                        hosts.append((n, max(n, last[w]), q))
                        break
                if e is None:
                    if late:
                        raise RuntimeError(f"wire {w}: no slot for its late direct uses")
                    e = T
            mids = [n for n in du if s <= n < e]
            if mids:
                raise RuntimeError(f"wire {w}: direct uses inside the phantom interval {mids[:3]}")
            self.s[w], self.e[w] = s, e
        self.log("  phantom intervals " + json.dumps({int(w): [self.s[w], self.e[w]] for w in self.W}))
        self.trans = {}
        self.endfix = {}
        self.nwin = {}
        cost = 0
        for j, w in enumerate(self.W):
            s, e = self.s[w], self.e[w]
            if s >= e:
                self.nwin[j] = 0
                continue
            c, path, fix = self._windows(j, s, e, final_rows=e >= T, depth=depth)
            self.log(f"  wire {w}: [{s}, {e}) windows {len(path)} cost {c} (end fix {fix})"
                     + ("" if e >= T else " + 1 rematerialise"))
            for p, flips in path:
                if flips:
                    self.trans.setdefault(p, {})[j] = flips
            self.endfix[j] = fix
            self.nwin[j] = len(path)
            cost += c
        self.trans_cost = cost
        self.end_cost = sum(mc(self.polys[w]) for w in self.W if self.e[w] < T)
        return self.trans

    # -- emission
    def emit(self) -> str:
        ops, an, polys = self.ops, self.an, self.polys
        T = self.T
        lines = []
        bitmap = {}
        nb = [BIT0]
        Wset = set(self.W)

        def fresh():
            b = f"b{nb[0]}"
            nb[0] += 1
            return b

        self.inj_log = []
        wphys = {}                       # wire -> physical qubit while physical
        for w, q in self.start_phys.items():
            if self.an.acc[w][0] < self.s[w]:
                wphys[w] = q

        def m(q):
            if q in Wset:
                return wphys[q]
            return q

        def selc_at(n):
            sc = an.selc[n] if n < T else SEL_PRISTINE
            assert sc is not None, n
            return sc

        def hosts_now():
            return set(wphys.values())

        def free_at(n):
            for q in range(self.qcap - 1, WS0 - 1, -1):
                if q in hosts_now() or any(q == c[0] for c in clean_pending):
                    continue
                if q >= self.nq or not (self.occ[q, min(n, T)] or (n > 0 and self.occ[q, n - 1])):
                    return q
            return None

        pend = []                        # (bit, poly) phase fixups waiting for an affine selection point

        def flush(n):
            if not pend or not self.aff[n]:
                return
            sc = selc_at(n)
            for bit, p in pend:
                pairs, res = dickson(p)
                assert res == 0
                for u, v in pairs:
                    b, c1, c2, ub = _carrier_pair(u, v, sc)
                    lines.extend(x.text() for x in b + [Op("CZ", [c1, c2], None, bit)] + ub)
            pend.clear()

        def inject(j, targets, n):
            """targets ^= m_j at an eligible point n."""
            p = polys[self.W[j]]
            sc = selc_at(n)
            free = free_at(n)
            self.inj_log.append((n, j, len(targets), free, self.free_phys(n)))
            if len(targets) == 1:
                lines.extend(x.text() for x in _compute_ops(p, targets[0], sc))
            elif free is not None:
                lines.extend(x.text() for x in _compute_ops(p, free, sc))
                lines.extend(f"CX q{free} q{t}" for t in targets)
                lines.extend(x.text() for x in _uncompute_ops(p, free, sc, fresh()))
            else:
                qr = next(q for q in range(WS0, self.nq) if self.occ[q, n] and self.occ[q, n - 1]
                          and q not in targets)
                lines.extend(x.text() for x in _compute_ops(p, qr, sc))
                lines.extend(f"CX q{qr} q{t}" for t in targets)
                lines.extend(x.text() for x in _compute_ops(p, qr, sc))
                lines.extend(f"CX q{qr} q{t}" for t in targets)

        E = {}                            # concrete errors; phantom wires carry their own bit
        clean_pending = []                # ws qubits cleaned by CX that still hold m-errors: measure out
        skipped = set()

        def xor(t, v):
            v ^= E.get(t, 0)
            if v:
                E[t] = v
            else:
                E.pop(t, None)

        def phantom(w, n):
            return self.s[w] <= n < self.e[w]

        for n in range(T + 1):
            flush(n)
            if clean_pending and self.aff[n]:
                sc = selc_at(n)
                for q, v, n0 in clean_pending:
                    nxt = [x for x in an.acc[q] if x > n0]
                    assert not nxt or nxt[0] >= n, (q, n0, n)
                    p = 0
                    for j in range(self.nw):
                        if v >> j & 1:
                            p ^= polys[self.W[j]]
                    lines.extend(x.text() for x in _uncompute_ops(p, q, sc, fresh()))
                clean_pending.clear()
            switched = set()
            for j, w in enumerate(self.W):         # physical -> phantom switches first (they free slots)
                if n == self.s[w] and self.s[w] < self.e[w] and w in wphys:
                    switched.add(w)
                    d = self.trans.get(n, {}).get(j, [])
                    lines.extend(f"CX q{wphys[w]} q{t}" for t in d)
                    lines.extend(x.text(m) for x in _uncompute_ops(polys[w], w, selc_at(n), fresh()))
                    del wphys[w]
                    for t in d:
                        xor(t, 1 << j)
                    E[w] = 1 << j
            for j, w in enumerate(self.W):
                if n == self.s[w] and self.s[w] < self.e[w]:
                    if w not in switched:
                        d = self.trans.get(n, {}).get(j, [])
                        if d:
                            inject(j, d, n)
                        for t in d:
                            xor(t, 1 << j)
                        E[w] = 1 << j
                elif self.s[w] < n < self.e[w] and j in self.trans.get(n, {}):
                    d = self.trans[n][j]
                    inject(j, d, n)
                    for t in d:
                        xor(t, 1 << j)
                if n == self.e[w] and self.s[w] < self.e[w]:
                    bitj = 1 << j
                    if n < T:
                        q = self.end_phys[w]
                        wphys[w] = q
                        lines.extend(x.text(m) for x in _compute_ops(polys[w], w, selc_at(n)))
                        for t, v in sorted(E.items()):
                            if t not in Wset and v & bitj:
                                lines.append(f"CX q{q} q{t}")
                        if an.acc[w][-1] < n:            # all its uses lay in the phantom interval
                            lines.extend(x.text(m) for x in _uncompute_ops(polys[w], w, selc_at(n), fresh()))
                            del wphys[w]
                    else:
                        tg = [t for t, v in sorted(E.items()) if t not in Wset and v & bitj]
                        assert all(t < WS0 for t in tg), tg
                        if tg:
                            inject(j, tg, n)
                    for t in list(E):
                        if E[t] & bitj:
                            xor(t, bitj)
            if n == T:
                break
            if self.debug:
                self.trace.append((len(lines), n, dict(E), dict(wphys)))
            o = ops[n]
            if o.cond is not None and o.cond in skipped:
                continue
            cond = bitmap.get(o.cond, o.cond) if o.cond is not None else None
            if o.bit is not None:
                bitmap[o.bit] = fresh()
            emit_op, qs_out = True, o.qs
            ph = [q for q in o.qs if q in Wset and phantom(q, n)]
            if ph:
                blk = self.block_of.get(n, {})
                if o.name == "CX" and o.qs[0] in ph and o.qs[0] not in blk:
                    emit_op = False                 # a wire at rest as a source: becomes an error
                elif o.name == "CX" and o.qs[1] in blk and o.qs[1] in ph and o.qs[0] == blk[o.qs[1]]:
                    emit_op = False                 # the carrier's own build / unbuild
                elif all(q in blk for q in ph):
                    qs_out = [blk[q] if q in ph else q for q in o.qs]
                elif o.name == "CCX" and o.qs[2] in ph and not any(q in Wset for q in o.qs[:2]):
                    emit_op = False                 # the wire's own compute inside its phantom range
                elif o.name in ("HMR", "MR", "R") and o.qs[0] in ph:
                    emit_op = False
                    skipped.add(o.bit)
                else:
                    raise RuntimeError(f"op {n} uses a phantom wire outside a carrier block: {o.text()}")
            if emit_op:
                lines.append(Op(o.name, qs_out, bitmap.get(o.bit) if o.bit else None, cond).text(m))
                if o.name in ("HMR", "MR", "R") and o.qs[0] in wphys:
                    del wphys[o.qs[0]]
            # error transport (all components; a component is zero outside its wire's phantom interval)
            if o.name == "CX":
                a, b = o.qs
                if a in E:
                    xor(b, E[a])
            elif o.name in ("HMR", "MR", "R"):
                q = o.qs[0]
                v = E.pop(q, 0)
                if q not in Wset:
                    for j in range(self.nw):
                        if v >> j & 1:
                            pend.append((bitmap[o.bit], polys[self.W[j]]))
            elif o.name in SENSITIVE:
                qs = o.qs[:2] if o.name == "CCX" else o.qs
                assert all(q not in E for q in qs), (n, o.text(), {q: E.get(q) for q in qs})
            elif o.name == "Z":
                v = E.get(o.qs[0], 0)
                for j in range(self.nw):
                    if v >> j & 1:
                        pend.append((cond, polys[self.W[j]]))
            for j, w in enumerate(self.W):
                if phantom(w, n + 1) and self.rest[w][n + 1]:
                    E[w] = 1 << j
            for q in self._segend.get(n, ()):
                if q in E and not (o.name in ("HMR", "MR", "R") and o.qs[0] == q):
                    clean_pending.append((q, E.pop(q), n))
        flush(T)
        assert not pend and not clean_pending and not wphys, (pend, clean_pending, wphys)
        assert not E, E
        head = [f"APPEND_TO_REGISTER q{i} r0" for i in range(NSEL)] + ['REGISTER r0 "selection"']
        for j in range(J):
            head += [f"APPEND_TO_REGISTER q{NSEL + BROT * j + b} r{j + 1}" for b in range(BROT)]
            head.append(f'REGISTER r{j + 1} "word_{j}"')
        return "\n".join(head + lines) + "\n"


def cap_loader(circuit, words, k, qcap: int = QCAP, log=print, depth: int = 5):
    km = _kickmix()
    ops = parse(circuit)
    ops, nv, polys = rewire(ops, circuit.num_qubits, words, k)
    src_t = int(circuit.operation_statistics().num_toffoli_like)
    if not polys:
        return circuit, dict(k=k, wires=0, toffoli=src_t, qubits=int(circuit.num_qubits), src_toffoli=src_t)
    best = None
    for pte in (False, True):                  # wires without late direct uses: rematerialise or stay phantom
        ab = Absorber(ops, circuit.num_qubits, nv, polys, qcap, lambda *a: None)
        ab.phantom_to_end = pte
        try:
            ab.plan(depth=depth)
        except RuntimeError as err:
            log(f"  phantom_to_end={pte}: {err}")
            continue
        phys = sum(mc(polys[w]) for w in ab.W if ab.an.acc[w][0] < ab.s[w])
        tot = phys + ab.trans_cost + ab.end_cost
        if best is None or tot < best[0]:
            best = (tot, ab)
    if best is None:
        raise RuntimeError(f"k{k}: no absorption plan")
    ab = best[1]
    text = ab.emit()
    c = km.Circuit(text)
    info = dict(k=k, wires=len(polys), src_toffoli=src_t, windows=ab.nwin,
                phantom={int(w): [ab.s[w], ab.e[w]] for w in ab.W},
                trans_cost=ab.trans_cost, end_cost=ab.end_cost,
                toffoli=int(c.operation_statistics().num_toffoli_like), qubits=int(c.num_qubits))
    log(json.dumps(info))
    return c, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("loader")
    a1.add_argument("src", type=Path)
    a1.add_argument("words", type=Path)
    a1.add_argument("k", type=int)
    a1.add_argument("out", type=Path)
    a1.add_argument("--cap", type=int, default=QCAP)
    a2 = sub.add_parser("family")
    a2.add_argument("src", type=Path, help="dir with angle_k_<k>.kmb (chain loaders)")
    a2.add_argument("words", type=Path)
    a2.add_argument("out", type=Path)
    a2.add_argument("--ks", default="1-14")
    a2.add_argument("--cap", type=int, default=QCAP)
    a = ap.parse_args()
    km = _kickmix()
    words = np.load(a.words)["angle_words"]
    if a.cmd == "loader":
        c, info = cap_loader(km.Circuit.from_file(str(a.src)), words, a.k, a.cap)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        c.to_file(str(a.out), format="kmb")
        return
    ks = []
    for part in a.ks.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            ks += list(range(int(lo), int(hi) + 1))
        else:
            ks.append(int(part))
    a.out.mkdir(parents=True, exist_ok=True)
    rep = {}
    for k in ks:
        try:
            c, info = cap_loader(km.Circuit.from_file(str(a.src / f"angle_k_{k}.kmb")), words, k, a.cap)
        except (RuntimeError, ValueError, AssertionError) as e:
            print(f"k{k}: {e!r}", flush=True)
            rep[k] = dict(error=repr(e))
            continue
        c.to_file(str(a.out / f"angle_k_{k}.kmb"), format="kmb")
        rep[k] = info
    (a.out / "cap_pebble.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
