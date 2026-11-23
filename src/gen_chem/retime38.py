"""retime38: re-time a maoxin-type 3|8 chain loader into an Eq. 72 compliant (address-only) loader under the qubit cap.

Own code (2026-11-23, build/gen/cap-mixed/NOTES.md). maoxin123's 30-output loaders (P32 angle_k_{1,5,7,11}, 240 CCX)
are a 3|8 SPLIT engine: with low' = address bits {0,1,2} and high' = (bit 3, h) (153 columns), every cache is a pure
high' function, every word product is (y + A)(y' + B) with y, y' low' and A, B high' functions held in a live window of
81 high' caches (beyond the 9 free functions const, x3, h0..h6 on the selection qubits). The loaders read z only
through 3 "wires" (z_j5 ^ z_j6, on the chain the low' monomials x0x1, x0x2, x1x2). A compliant loader must compute the
4 low' ANDs itself in the workspace, so the high' window shrinks to 78 (= 128 - 11 - 35 - 4).

The re-timing keeps maoxin's products (same control functions, so the same AND values) and follows maoxin's windows
W_p through a codimension-3 sub-window W'_p = W_p cap ker(Phi_p): Phi_p are 3 linear functionals on high' functions
that vanish on the free functions and on both control parts of every product in their run (runs found greedily). In
the 3|8 view the high' space has only 153 dims, so with a window >= ~80 dims
  * every coset c + W is ONE AND away: u . v = c (mod W) for a random u in W and v solved linearly;
  * every release is free: the measured content q is a quadratic form over the remaining window (mod the window),
    so the phase fix is a set of CZ / Z gates (no Toffoli).
The first window is built with maoxin's own first caches (a reachable flag), the output layer (fan-out of every
product and cache, low' / selection parts) is re-solved exactly by GF(2) elimination on all 1219 addresses.
Result is checked by gen_chem.xor_family (z-linear static proof + all addresses at z = 0).

    cd src && ../.venv/bin/python -m gen_chem.retime38 SRC.kmb WORDS.npz K OUT.kmb [--seed S]
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np

from gen_chem import dewire as dw

NA, NSEL, NOUT, QCAP = dw.NA, dw.NSEL, dw.NOUT, dw.QCAP
NH = 153                       # high' columns hp = a >> 3 (x3 + 2 h), hp = 153 has no cell
FULLH = (1 << NH) - 1
LOW_AND = [(0, 1), (0, 2), (1, 2)]   # x0x1, x0x2, x1x2 (+ x0x1x2)
NLOW = 4
WS0 = NSEL + NOUT


# ------------------------------------------------------------------------------------------- 3|8 geometry
def _bytes(tt: int) -> bytes:
    return tt.to_bytes(NH, "little")


def split(tt: int):
    """tt (1219-bit) -> (y, H, pure): y = 8-bit low' function with y(0) = 0, H = 153-bit high' function, pure iff
    tt(l', hp) = y(l') ^ H(hp) on every real cell."""
    b = _bytes(tt)
    H = 0
    for i in range(NH):
        if b[i] & 1:
            H |= 1 << i
    y = b[0] ^ (0xFF if b[0] & 1 else 0)
    pure = True
    for i in range(NH):
        want = y ^ (0xFF if H >> i & 1 else 0)
        m = 0x07 if i == NH - 1 else 0xFF
        if (b[i] ^ want) & m:
            pure = False
            break
    return y, H, pure


_HMASK = None


def h2tt(H: int) -> int:
    global _HMASK
    if _HMASK is None:
        _HMASK = [((1 << 8) - 1) << (8 * i) if i < NH - 1 else 0x7 << (8 * i) for i in range(NH)]
    t = 0
    i = 0
    while H:
        if H & 1:
            t |= _HMASK[i]
        H >>= 1
        i += 1
    return t


def l2tt(y: int) -> int:
    byte = y & 0xFF
    t = int.from_bytes(bytes([byte]) * NH, "little")
    return t & dw.FULL


def free_h():
    """const, x3, h0..h6 as high' vectors, with the selection qubit carrying each (None = const)."""
    out = [(None, FULLH)]
    out.append((3, sum(1 << i for i in range(NH) if i & 1)))
    for b in range(7):
        out.append((4 + b, sum(1 << i for i in range(NH) if (i >> (b + 1)) & 1)))
    return out


LOWF = {"x0": 0xAA, "x1": 0xCC, "x2": 0xF0}


# ------------------------------------------------------------------------------------------- GF(2) helpers
class Elim:
    """span with combination tracking: vectors v_i (ints) with labels; express(x) -> set mask over labels or None."""

    def __init__(self):
        self.rows = {}          # pivot -> (vec, comb)
        self.n = 0
        self._order = None

    def add(self, v: int) -> bool:
        comb = 1 << self.n
        self.n += 1
        while v:
            p = v.bit_length() - 1
            r = self.rows.get(p)
            if r is None:
                self.rows[p] = (v, comb)
                self._order = None
                return True
            v ^= r[0]
            comb ^= r[1]
        return False

    def reduce(self, v: int):
        """canonical residual (no pivot bit set) and the combination used: linear in v."""
        comb = 0
        if self._order is None:
            self._order = sorted(self.rows, reverse=True)
        for p in self._order:
            if v >> p & 1:
                r = self.rows[p]
                v ^= r[0]
                comb ^= r[1]
        return v, comb

    def dim(self):
        return len(self.rows)


def span_of(vs):
    e = Elim()
    for v in vs:
        e.add(v)
    return e


def in_span(e: Elim, v: int) -> bool:
    return e.reduce(v)[0] == 0


def annihilator(vs, n=NH):
    """basis of {phi : phi . v = 0 for all v in vs} in F2^n."""
    rows, piv = [], []
    for v in vs:
        for r, p in zip(rows, piv):
            if v >> p & 1:
                v ^= r
        if v:
            p = v.bit_length() - 1
            for i in range(len(rows)):
                if rows[i] >> p & 1:
                    rows[i] ^= v
            rows.append(v)
            piv.append(p)
    ps = set(piv)
    out = []
    for f in range(n):
        if f in ps:
            continue
        phi = 1 << f
        for r, p in zip(rows, piv):
            if r >> f & 1:
                phi |= 1 << p
        out.append(phi)
    return out


def par(x: int) -> int:
    return bin(x).count("1") & 1


def intersect(A, B):
    """basis of span(A) cap span(B) (lists of ints)."""
    eB = span_of(B)
    rows = {}
    out = []
    for i, v in enumerate(A):
        r, _ = eB.reduce(v)
        comb = 1 << i
        while r:
            p = r.bit_length() - 1
            if p in rows:
                r ^= rows[p][0]
                comb ^= rows[p][1]
            else:
                rows[p] = (r, comb)
                break
        if r == 0:
            x = 0
            for j in range(len(A)):
                if comb >> j & 1:
                    x ^= A[j]
            out.append(x)
    return out


def basis(vs, base=()):
    e = span_of(base)
    out = []
    for v in vs:
        if e.add(v):
            out.append(v)
    return out


# ------------------------------------------------------------------------------------------- trace of the source
def trace(circuit, words, k):
    """symbolic run (truth tables, wires replaced by their chain value): products (control tts), the h' window of
    maoxin's live workspace at each product, and the initial workspace ANDs before the first product."""
    zt = dw.batch_tts(words, k - 1)
    sel = dw.sel_tts()
    nq = circuit.num_qubits
    F = [0] * nq
    Z = [0] * nq
    for i in range(NSEL):
        F[i] = sel[i]
    for o in range(NOUT):
        Z[NSEL + o] = 1 << o

    def ztt(m):
        v = 0
        i = 0
        while m:
            if m & 1:
                v ^= zt[i]
            m >>= 1
            i += 1
        return v

    init, prods, wins, tail = [], [], [], []
    for line in str(circuit).splitlines():
        w = line.split()
        op = w[0]
        if op in ("APPEND_TO_REGISTER", "REGISTER") or "if" in w:
            continue
        qs = [int(t[1:]) for t in w[1:] if t.startswith("q")]
        if op == "CX":
            for c, t in zip(qs[0::2], qs[1::2]):
                F[t] ^= F[c]
                Z[t] ^= Z[c]
        elif op == "X":
            for t in qs:
                F[t] ^= dw.FULL
        elif op == "CCX":
            for a, b, t in zip(qs[0::3], qs[1::3], qs[2::3]):
                fa = F[a] ^ ztt(Z[a])
                fb = F[b] ^ ztt(Z[b])
                if NSEL <= t < WS0:
                    prods.append((fa, fb))
                    wins.append([split(F[q])[1] for q in range(WS0, nq) if F[q]])
                else:
                    assert Z[t] == 0
                    if not prods:
                        init.append((fa, fb, F[t] == 0))
                F[t] ^= fa & fb
        elif op in ("HMR", "R", "MR"):
            for q in qs:
                if prods and F[q]:
                    tail.append((len(prods), split(F[q])[1]))
                F[q] = 0
                Z[q] = 0
    tail = [H for n, H in tail if n == len(prods)]      # released after the last product, in order
    return init, prods, wins, tail


# ------------------------------------------------------------------------------------------- the plan
class Retimer:
    def __init__(self, init, prods, wins, words, k, R=NLOW - 1, cap_h=QCAP - WS0 - NLOW, seed=0, log=print):
        self.k, self.R, self.cap = k, R, cap_h
        self.rng = random.Random(seed)
        self.log = log
        self.free = free_h()
        self.freev = [v for _, v in self.free]
        self.target = [x ^ y for x, y in zip(dw.batch_tts(words, k), dw.batch_tts(words, k - 1))]
        self.prods = []
        for fa, fb in prods:
            ya, Ha, pa = split(fa)
            yb, Hb, pb = split(fb)
            assert pa and pb, "product control not pure in the 3|8 view"
            self.prods.append((fa, fb, ya, Ha, yb, Hb))
        self.wins = [basis(w, self.freev) for w in wins]
        self.init = init

    # ---- Phi runs
    def _rank_on(self, Phi, W):
        M = [sum(par(phi & w) << j for j, w in enumerate(W)) for phi in Phi]
        return span_of(M).dim()

    def _find_phi(self, s, e, extra=(), tries=40, score=None):
        S = list(self.freev) + list(extra) + [v for p in range(s, e + 1) for v in (self.prods[p][3], self.prods[p][5])]
        Ann = annihilator(S)
        if len(Ann) < self.R:
            return None
        best = None
        for _ in range(tries):
            Phi = [0] * self.R
            for i in range(self.R):
                for a in Ann:
                    if self.rng.random() < 0.5:
                        Phi[i] ^= a
            if not all(self._rank_on(Phi, self.wins[p]) == self.R for p in range(s, e + 1)):
                continue
            sc = score(Phi) if score else 0
            if best is None or sc < best[0]:
                best = (sc, Phi)
                if not score:
                    break
        return best[1] if best else None

    def choose_runs(self, F0, tail=()):
        n = len(self.prods)
        runs = []
        s = 0
        while s < n:
            lo, hi, best = s, n - 1, None
            while lo <= hi:
                mid = (lo + hi) // 2
                ph = self._find_phi(s, mid, extra=tail if mid == n - 1 else ())
                if ph is not None:
                    best, lo = (mid, ph), mid + 1
                else:
                    hi = mid - 1
            if best is None:
                raise RuntimeError(f"no Phi for product {s}")
            e = best[0]
            ph = best[1]
            if s == 0:     # prefer Phi with small rank on the reachable flag F0 (less rebuild at the start)
                ph = self._find_phi(0, e, extra=tail if e == n - 1 else (), tries=300,
                                    score=lambda P_: self._rank_on(P_, F0)) or ph
            runs.append((s, e, ph))
            s = e + 1
        return runs

    # ---- window trajectory
    def ker(self, W, Phi):
        M = [sum(par(phi & w) << i for i, phi in enumerate(Phi)) for w in W]
        rows, out = {}, []
        for j, key in enumerate(M):
            comb = 1 << j
            while key:
                p = key.bit_length() - 1
                if p in rows:
                    key ^= rows[p][0]
                    comb ^= rows[p][1]
                else:
                    rows[p] = (key, comb)
                    break
            if key == 0:
                x = 0
                for i in range(len(W)):
                    if comb >> i & 1:
                        x ^= W[i]
                out.append(x)
        return basis(out, self.freev)


# ------------------------------------------------------------------------------------------- circuit builder
class Builder:
    """live register file: const, selection, low' ANDs, high' caches; forms are expressed over the live contents."""

    def __init__(self, rng, log=print):
        self.rng = rng
        self.log = log
        self.ops = []
        self.ntof = 0
        self.free_q = list(range(QCAP - 1, WS0 + NLOW - 1, -1))
        self.hq = {}           # qubit -> high' vector content (cache qubits)
        self.atoms = []        # (kind, tt, qubit or None)
        self.maxq = WS0
        sel = dw.sel_tts()
        self.sel = sel
        # low' ANDs on fixed qubits WS0..WS0+3
        self.lowq = {}
        for i, (a, b) in enumerate(LOW_AND):
            q = WS0 + i
            self._ccx(a, b, q)
            self.lowq[q] = l2tt(((LOWF["x%d" % a]) & (LOWF["x%d" % b])))
            self._atom("low", self.lowq[q], q)
        q3 = WS0 + 3
        self._ccx(WS0 + 0, 2, q3)        # x0x1 * x2
        self.lowq[q3] = l2tt(0x80)
        self._atom("low", self.lowq[q3], q3)
        self.maxq = WS0 + NLOW

    def _atom(self, kind, tt, q):
        self.atoms.append((kind, tt, q))
        self.ops.append(("OUT", len(self.atoms) - 1, q))

    def _ccx(self, a, b, t):
        self.ops.append(f"CCX q{a} q{b} q{t}")
        self.ntof += 1
        self.maxq = max(self.maxq, t + 1)

    # ---- h' window
    def hbasis(self):
        """labels and vectors spanning the h' window: (None = const | sel qubit | cache qubit, vector)."""
        out = [(lab, v) for lab, v in free_h()]
        out += [(q, v) for q, v in self.hq.items()]
        return out

    def helim(self, exclude=None):
        bl = [(lab, v) for lab, v in self.hbasis() if lab != exclude or exclude is None]
        if exclude is not None:
            bl = [(lab, v) for lab, v in self.hbasis() if lab != exclude]
        e = Elim()
        for _, v in bl:
            e.add(v)
        return e, bl

    def hdim(self):
        return len(self.hq)

    def hspan(self):
        return list(self.hq.values())

    # ---- forms
    def form_of(self, tt):
        """express a pure 3|8 function as a set of register labels: 'one', ('s', i), ('q', q)."""
        y, H, pure = split(tt)
        assert pure
        labs = set()
        # low' part y (y(0) = 0): basis x0, x1, x2 (sel 0..2) and the 4 low' AND qubits
        lb = [(("s", 0), 0xAA), (("s", 1), 0xCC), (("s", 2), 0xF0)]
        lb += [(("q", q), self._lowbyte(q)) for q in sorted(self.lowq)]
        e = Elim()
        for _, v in lb:
            e.add(v)
        r, comb = e.reduce(y)
        assert r == 0, "low' part not in span"
        for i, (lab, _) in enumerate(lb):
            if comb >> i & 1:
                labs ^= {lab}
        eh, bl = self.helim()
        r, comb = eh.reduce(H)
        if r:
            return None
        for i, (lab, _) in enumerate(bl):
            if comb >> i & 1:
                lab2 = "one" if lab is None else (("s", lab) if isinstance(lab, int) and lab < NSEL and lab not in self.hq
                                                  else ("q", lab))
                labs ^= {lab2}
        return labs

    def _lowbyte(self, q):
        return {WS0: 0x88, WS0 + 1: 0xA0, WS0 + 2: 0xC0, WS0 + 3: 0x80}[q]

    def _qof(self, lab):
        return lab[1]

    def with_controls(self, A, B, body):
        """A, B: label sets (forms). Build both on carriers in place, call body(c1, c2), undo."""
        A = set(A)
        B = set(B)
        a1, b1 = A - {"one"}, B - {"one"}
        if a1 <= b1:          # A B = A (A + B + 1)
            B = A ^ B ^ {"one"}
        elif b1 <= a1:
            A = A ^ B ^ {"one"}
        a1, b1 = A - {"one"}, B - {"one"}
        assert a1 - b1 and b1 - a1, (A, B)
        c1 = self._qof(sorted(a1 - b1)[0])
        c2 = self._qof(sorted(b1 - a1)[0])
        seq = []
        for lab, c in ((A, c1), (B, c2)):
            for x in sorted(lab - {"one"}):
                if self._qof(x) != c:
                    seq.append(f"CX q{self._qof(x)} q{c}")
            if "one" in lab:
                seq.append(f"X q{c}")
        self.ops.extend(seq)
        body(c1, c2)
        self.ops.extend(reversed(seq))

    # ---- events
    def create_and(self, fa, fb, expect=None):
        """new cache qubit := AND of two pure h' forms (tts)."""
        A, B = self.form_of(fa), self.form_of(fb)
        assert A is not None and B is not None
        if not self.free_q:
            raise RuntimeError("workspace full")
        q = self.free_q.pop()
        self.with_controls(A, B, lambda c1, c2: self._ccx(c1, c2, q))
        val = fa & fb
        y, H, pure = split(val)
        assert pure and y == 0
        self.hq[q] = H
        self._atom("cache", val, q)
        return q

    def create_coset(self, c, tries=64):
        """add the coset c + W with one AND of two window forms."""
        eh, bl = self.helim()
        vecs = [v for _, v in bl]
        rc, _ = eh.reduce(c)
        assert rc, "coset already in window"
        for _ in range(tries):
            u = 0
            for v in vecs[1:]:
                if self.rng.random() < 0.5:
                    u ^= v
            if not u or u == FULLH:
                continue
            img = Elim()
            for v in vecs:
                img.add(eh.reduce(u & v)[0])
            r, comb = img.reduce(rc)
            if r:
                continue
            vv = 0
            for i, v in enumerate(vecs):
                if comb >> i & 1:
                    vv ^= v
            return self.create_and(h2tt(u), h2tt(vv))
        raise RuntimeError("coset not reachable by one AND")

    def release(self, q):
        """measure out cache qubit q; phase fix = quadratic form over the remaining window (CZ / Z), no Toffoli."""
        Hq = self.hq[q]
        del self.hq[q]
        eh, bl = self.helim()
        r0, comb0 = eh.reduce(Hq)
        assert r0, "released content still in the window (dependent)"
        # quadratic form: Hq + sum lam_ab w_a w_b in window
        vecs = bl
        pairs = []
        img = Elim()
        order = list(range(len(vecs)))
        cand = [(i, j) for i in order for j in order if i < j]
        self.rng.shuffle(cand)
        found = None
        for (i, j) in cand:
            v = eh.reduce(vecs[i][1] & vecs[j][1])[0]
            pairs.append((i, j))
            if not img.add(v):
                continue
            rr, cc = img.reduce(r0)
            if rr == 0:
                found = cc
                break
        if found is None:
            self.hq[q] = Hq
            return self.release_full(q)
        chosen = [pairs[t] for t in range(len(pairs)) if found >> t & 1]
        w = Hq
        for i, j in chosen:
            w ^= vecs[i][1] & vecs[j][1]
        rw, cw = eh.reduce(w)
        assert rw == 0
        lin = [vecs[t][0] for t in range(len(vecs)) if cw >> t & 1]
        ops = [f"HMR q{q} b0"]
        const = False
        for i, j in chosen:
            la, lb = vecs[i][0], vecs[j][0]
            if la is None and lb is None:
                const ^= True
            elif la is None:
                ops.append(f"Z q{lb} if b0")
            elif lb is None:
                ops.append(f"Z q{la} if b0")
            else:
                ops.append(f"CZ q{la} q{lb} if b0")
        for lab in lin:
            if lab is None:
                const ^= True
            else:
                ops.append(f"Z q{lab} if b0")
        if const:
            ops += [f"X q{q}", f"Z q{q} if b0", f"X q{q}"]
        self.ops.extend(ops)
        self.free_q.append(q)
        return True

    def release_full(self, q):
        """fallback: quadratic form over ALL live registers (selection, low' ANDs, caches) on full truth tables."""
        Hq = self.hq[q]
        del self.hq[q]
        tq = h2tt(Hq)
        bl = [(None, dw.FULL)] + [(i, t) for i, t in enumerate(self.sel)]
        bl += [(qq, t) for qq, t in self.lowq.items()] + [(qq, h2tt(v)) for qq, v in self.hq.items()]
        e = Elim()
        for _, v in bl:
            e.add(v)
        r0, _ = e.reduce(tq)
        assert r0
        img = Elim()
        pairs = []
        found = None
        for i in range(len(bl)):
            for j in range(i + 1, len(bl)):
                pairs.append((i, j))
                if not img.add(e.reduce(bl[i][1] & bl[j][1])[0]):
                    continue
                rr, cc = img.reduce(r0)
                if rr == 0:
                    found = cc
                    break
            if found is not None:
                break
        if found is None:
            self.hq[q] = Hq
            return False
        chosen = [pairs[t] for t in range(len(pairs)) if found >> t & 1]
        w = tq
        for i, j in chosen:
            w ^= bl[i][1] & bl[j][1]
        rw, cw = e.reduce(w)
        assert rw == 0
        ops = [f"HMR q{q} b0"]
        const = False
        for i, j in chosen:
            la, lb = bl[i][0], bl[j][0]
            if la is None and lb is None:
                const ^= True
            elif la is None:
                ops.append(f"Z q{lb} if b0")
            elif lb is None:
                ops.append(f"Z q{la} if b0")
            else:
                ops.append(f"CZ q{la} q{lb} if b0")
        for t in range(len(bl)):
            if cw >> t & 1:
                if bl[t][0] is None:
                    const ^= True
                else:
                    ops.append(f"Z q{bl[t][0]} if b0")
        if const:
            ops += [f"X q{q}", f"Z q{q} if b0", f"X q{q}"]
        self.ops.extend(ops)
        self.free_q.append(q)
        return True

    def rotate_release(self, keep):
        """release one cache dim so that span(keep) (+ free) stays inside the window."""
        Ann = annihilator(self.freev_() + list(keep))
        cur = list(self.hq.items())
        for phi in Ann:
            hits = [q for q, v in cur if par(phi & v)]
            if hits:
                j = hits[0]
                for i in hits[1:]:
                    self.ops.append(f"CX q{j} q{i}")
                    self.hq[i] ^= self.hq[j]
                if self.release(j):
                    return True
                raise RuntimeError("release failed")
        raise RuntimeError("nothing to release")

    def freev_(self):
        return [v for _, v in free_h()]

    def product(self, fa, fb):
        A, B = self.form_of(fa), self.form_of(fb)
        if A is None or B is None:
            raise RuntimeError("product form outside the window")
        idx = len(self.atoms)
        self.atoms.append(("prod", fa & fb, None))
        holder = {}
        self.with_controls(A, B, lambda c1, c2: (self.ops.append(("PROD", idx, c1, c2)), holder.setdefault("n", 1)))
        self.ntof += 1

    def release_low(self):
        # x0x1x2 = (x0x1) x2, then the three quadratics
        for q, (a, b) in ((WS0 + 3, (WS0, 2)), (WS0, (0, 1)), (WS0 + 1, (0, 2)), (WS0 + 2, (1, 2))):
            self.ops += [f"HMR q{q} b0", f"CZ q{a} q{b} if b0"]


# ------------------------------------------------------------------------------------------- output layer + text
def solve_outputs(atoms, target):
    """target_o = sum over atoms (incl. const + selection) -> per output the set of atom ids (and const / sel)."""
    base = [("one", dw.FULL)] + [(("s", i), t) for i, t in enumerate(dw.sel_tts())]
    allv = base + [(("a", i), a[1]) for i, a in enumerate(atoms)]
    e = Elim()
    for _, v in allv:
        e.add(v)
    sols = []
    for t in target:
        r, comb = e.reduce(t)
        if r:
            return None
        sols.append({allv[i][0] for i in range(len(allv)) if comb >> i & 1})
    return sols


def render(b: Builder, sols):
    lines = []
    for op in b.ops:
        if isinstance(op, str):
            lines.append(op)
        elif op[0] == "OUT":
            _, idx, q = op
            for o, s in enumerate(sols):
                if ("a", idx) in s:
                    lines.append(f"CX q{q} q{NSEL + o}")
        elif op[0] == "PROD":
            _, idx, c1, c2 = op
            os_ = [o for o, s in enumerate(sols) if ("a", idx) in s]
            if not os_:
                lines.append(None)        # unused product (counted out below)
                continue
            t = NSEL + os_[0]
            for o in os_[1:]:
                lines.append(f"CX q{t} q{NSEL + o}")
            lines.append(f"CCX q{c1} q{c2} q{t}")
            for o in os_[1:]:
                lines.append(f"CX q{t} q{NSEL + o}")
    for o, s in enumerate(sols):
        for lab in sorted(s, key=str):
            if lab == "one":
                lines.append(f"X q{NSEL + o}")
            elif lab[0] == "s":
                lines.append(f"CX q{lab[1]} q{NSEL + o}")
    lines = [x for x in lines if x is not None]
    head = [f"APPEND_TO_REGISTER q{i} r0" for i in range(NSEL)] + ['REGISTER r0 "selection"']
    for j in range(dw.J):
        head += [f"APPEND_TO_REGISTER q{NSEL + dw.BROT * j + bb} r{j + 1}" for bb in range(dw.BROT)]
        head.append(f'REGISTER r{j + 1} "word_{j}"')
    return "\n".join(head + lines) + "\n"


# ------------------------------------------------------------------------------------------- driver
def retime(circuit, words, k, seed=0, ntail=24, log=print):
    init, prods, wins, tail = trace(circuit, words, k)
    rt = Retimer(init, prods, wins, words, k, seed=seed, log=log)
    rng = random.Random(seed)
    b = Builder(rng, log=log)
    freev = rt.freev
    # initial reachable flag: maoxin's first workspace ANDs (pure h'), up to the cap
    F0 = []
    for fa, fb, was0 in init:
        val = fa & fb
        y, H, pure = split(val)
        assert pure
        if y and not H:
            continue                     # a low' AND (we have our own)
        assert y == 0
        if b.hdim() >= rt.cap:
            break
        e = span_of(freev + b.hspan())
        if in_span(e, H):
            continue
        b.create_and(fa, fb)
        F0.append(H)
    tl = []
    for H in reversed(tail):            # the last-released contents (a releasable flag of maoxin's window)
        if len(tl) >= ntail:
            break
        if not in_span(span_of(freev + tl), H):
            tl.append(H)
    tl = tl[::-1]                       # maoxin's release order
    runs = rt.choose_runs(F0, tl)
    log(f"k{k}: runs {[(s, e) for s, e, _ in runs]}")
    phis = []
    for s, e, ph in runs:
        phis += [ph] * (e - s + 1)
    Wq = [rt.ker(rt.wins[p], phis[p]) for p in range(len(rt.prods))]
    for p, (fa, fb, ya, Ha, yb, Hb) in enumerate(rt.prods):
        target = Wq[p]
        et = span_of(freev + target)
        # release window dims outside the target, then create the missing cosets
        while not all(in_span(et, v) for v in b.hspan()):
            b.rotate_release(intersect(b.hspan(), freev + target))
        for v in target:
            ew = span_of(freev + b.hspan())
            if not in_span(ew, v):
                if b.hdim() >= rt.cap:
                    raise RuntimeError("cap")
                b.create_coset(v)
        b.product(fa, fb)
    # final release: everything outside span(tail) first, then the tail in maoxin's order
    ew = span_of(freev + b.hspan())
    assert all(in_span(ew, v) for v in tl), "tail flag not in the last window"
    while not all(in_span(span_of(freev + tl), v) for v in b.hspan()):
        b.rotate_release(tl)
    for i in range(len(tl)):
        while b.hdim() > len(tl) - i - 1:
            b.rotate_release(tl[i + 1:])
    while b.hq:
        done = False
        for q in sorted(b.hq, key=lambda x: -x):
            if b.release(q):
                done = True
                break
        if not done:
            raise RuntimeError(f"final release stuck with {len(b.hq)} caches")
    b.release_low()
    sols = solve_outputs(b.atoms, rt.target)
    if sols is None:
        raise RuntimeError("outputs not in the span of the atoms")
    text = render(b, sols)
    return text, dict(k=k, toffoli=sum(1 for l in text.splitlines() if l.startswith("CCX")), runs=len(runs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("npz")
    ap.add_argument("k", type=int)
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    km = dw._kickmix()
    words = np.load(a.npz)["angle_words"]
    c = km.Circuit.from_file(a.src)
    text, info = retime(c, words, a.k, seed=a.seed)
    circ = km.Circuit(text)
    circ.to_file(a.out, format="kmb")
    info.update(qubits=circ.num_qubits, toffoli_like=int(circ.operation_statistics().num_toffoli_like))
    print(info)


if __name__ == "__main__":
    main()
