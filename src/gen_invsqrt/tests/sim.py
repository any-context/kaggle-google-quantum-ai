"""Bit-sliced full-domain simulator for invsqrt kmx (all x in [1, 3*1022^2], 64 inputs per uint64 word).

Own code, derived from our evo32 bsim / build/gen/recon/synthesis/bsim46.py, extended with:
  * any wire count (Q from the circuit), inline `if bK` conditions on every op kind
  * optional dyadic phase tracking: a mod-8 counter in units of pi/4 (3 bit-planes) for Z, S, T-type Z_POW
    (exponent a multiple of 0.25), CZ, CCZ, NEG, and the HMR outcome phase (-1)^(b*v).  Generic Z_POW
    rotations (non-dyadic exponents) are counted but not tracked; they only occur in div_phase.
  * HMR outcomes: 'random' (seeded), 'zero' (b = 0, no measurement phase, no fixups fire) or 'one' (b = 1 everywhere).
Basis semantics: X, CX, CCX, SWAP, CSWAP act on values; HMR q b sets q <- 0 and b <- outcome.
"""
from __future__ import annotations

import hashlib
from fractions import Fraction

import numpy as np

MAXX = 3 * 1022 ** 2
X_BITS = 22
DIAG = ('Z', 'CZ', 'CCZ', 'Z_POW', 'NEG')


def parse(lines: list[str]):
    """-> list of (kind, args tuple, cond bit or None).  Header lines are skipped (but kept as None ops
    so that op index == line index - n_header is NOT assumed; callers use the returned `src` list)."""
    ops, src = [], []
    for i, l in enumerate(lines):
        t = l.split()
        if not t:
            continue
        k = t[0]
        if k in ('APPEND_TO_REGISTER', 'REGISTER'):
            continue
        cond = None
        if k == 'PUSH_CONDITION':
            ops.append((k, (int(t[2][1:]),), None)); src.append(i); continue
        if len(t) >= 3 and t[-2] == 'if':
            cond = int(t[-1][1:]); t = t[:-2]
        if k == 'POP_CONDITION':
            a = ()
        elif k == 'Z_POW':
            a = (int(t[1][1:]), t[2])
        elif k == 'NEG':
            a = ()
        elif k == 'HMR':
            a = (int(t[1][1:]), int(t[2][1:]))
        elif k.startswith('BIT_'):
            a = (int(t[1][1:]),)
        else:
            a = tuple(int(x[1:]) for x in t[1:])
        ops.append((k, a, cond)); src.append(i)
    return ops, src


def n_wires(ops) -> int:
    m = 0
    for k, a, _ in ops:
        if k in ('CX', 'CCX', 'X', 'SWAP', 'CSWAP', 'Z', 'CZ', 'CCZ'):
            m = max(m, *a)
        elif k in ('HMR', 'Z_POW'):
            m = max(m, a[0])
    return m + 1


def n_bits(ops) -> int:
    m = -1
    for k, a, c in ops:
        if k == 'HMR':
            m = max(m, a[1])
        elif k.startswith('BIT_') or k == 'PUSH_CONDITION':
            m = max(m, a[0])
        if c is not None:
            m = max(m, c)
    return m + 1


class Sim:
    def __init__(self, ops, nq: int | None = None, seed: int = 1, hmr: str = 'random', phase: bool = True,
                 word_idx=None):
        nw_full = (MAXX + 63) // 64
        self.word_idx = np.arange(nw_full) if word_idx is None else np.asarray(word_idx)
        nw = self.nw = len(self.word_idx)
        x = (self.word_idx[:, None] * 64 + np.arange(64)[None, :]).astype(np.uint64) + 1
        valid = x <= MAXX
        x = np.where(valid, x, 1)
        self.valid = np.packbits(valid.reshape(-1), bitorder='little').view(np.uint64)
        self.nq = nq or max(n_wires(ops), X_BITS)
        self.q = np.zeros((self.nq, nw), np.uint64)
        for b in range(X_BITS):
            bits = ((x >> np.uint64(b)) & np.uint64(1)).astype(bool).reshape(-1)
            self.q[b] = np.packbits(bits, bitorder='little').view(np.uint64) & self.valid
        self.x0 = self.q[:X_BITS].copy()
        self.b = np.zeros((max(n_bits(ops), 1), nw), np.uint64)
        self.ph = np.zeros((3, nw), np.uint64) if phase else None  # mod-8 counter, units of pi/4
        self.track_phase = phase
        self.generic_rot = 0
        self.rng = np.random.default_rng(seed)
        self.hmr = hmr
        self.ops = ops
        self.stack: list[int] = []
        self.mask = self.valid.copy()

    # -- helpers
    def _remask(self):
        m = self.valid.copy()
        for c in self.stack:
            m &= self.b[c]
        self.mask = m

    def _ph_add(self, v, c: int):
        """phase += c * v (mod 8), v a bit-plane, c in 0..7."""
        p = self.ph
        for k in range(3):
            if not (c >> k) & 1:
                continue
            carry = v.copy()
            for j in range(k, 3):
                nc = p[j] & carry
                p[j] ^= carry
                carry = nc

    def step(self, i):
        k, a, c = self.ops[i]
        q = self.q
        m = self.mask if c is None else (self.mask & self.b[c])
        if k == 'CX':
            q[a[1]] ^= q[a[0]] & m
        elif k == 'CCX':
            q[a[2]] ^= q[a[0]] & q[a[1]] & m
        elif k == 'X':
            q[a[0]] ^= m
        elif k == 'SWAP':
            d = (q[a[0]] ^ q[a[1]]) & m; q[a[0]] ^= d; q[a[1]] ^= d
        elif k == 'CSWAP':
            d = (q[a[1]] ^ q[a[2]]) & q[a[0]] & m; q[a[1]] ^= d; q[a[2]] ^= d
        elif k == 'HMR':
            w, bb = a
            if self.hmr == 'random':
                r = self.rng.integers(0, 2 ** 63, self.nw, dtype=np.uint64) ^ (
                    self.rng.integers(0, 2, self.nw, dtype=np.uint64) << np.uint64(63))
            elif self.hmr == 'one':
                r = np.full(self.nw, np.uint64(0xFFFFFFFFFFFFFFFF))
            else:
                r = np.zeros(self.nw, np.uint64)
            if self.track_phase:
                self._ph_add(r & q[w] & m, 4)
            self.b[bb] = (self.b[bb] & ~m) | (r & m)
            q[w] &= ~m
        elif k == 'BIT_INVERT':
            self.b[a[0]] ^= m
        elif k == 'BIT_STORE0':
            self.b[a[0]] &= ~m
        elif k == 'BIT_STORE1':
            self.b[a[0]] |= m
        elif k == 'PUSH_CONDITION':
            self.stack.append(a[0]); self._remask()
        elif k == 'POP_CONDITION':
            self.stack.pop(); self._remask()
        elif k in DIAG:
            if not self.track_phase:
                return
            if k == 'Z':
                self._ph_add(q[a[0]] & m, 4)
            elif k == 'CZ':
                self._ph_add(q[a[0]] & q[a[1]] & m, 4)
            elif k == 'CCZ':
                self._ph_add(q[a[0]] & q[a[1]] & q[a[2]] & m, 4)
            elif k == 'NEG':
                self._ph_add(m, 4)
            elif k == 'Z_POW':
                f = Fraction(a[1]) * 4  # exponent t: phase e^{i pi t}; units of pi/4
                if f.denominator == 1:
                    self._ph_add(q[a[0]] & m, int(f) % 8)
                else:
                    self.generic_rot += 1
        else:
            raise ValueError(k)

    def touched(self, i):
        k, a, _ = self.ops[i]
        if k in ('CX', 'CCX', 'X'):
            return (a[-1],)
        if k == 'SWAP':
            return a
        if k == 'CSWAP':
            return a[1:]
        if k == 'HMR':
            return (a[0],)
        return ()

    # -- state digests
    def live(self):
        return [w for w in range(self.nq) if self.q[w].any()]

    def wire_hash(self, w) -> str:
        return hashlib.sha1(self.q[w].tobytes()).hexdigest()[:16]

    def phase_hash(self) -> str | None:
        return None if self.ph is None else hashlib.sha1(self.ph.tobytes()).hexdigest()[:16]

    def x_intact(self) -> bool:
        return bool(all((self.q[w] == self.x0[w]).all() for w in range(X_BITS)))
