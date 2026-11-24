"""Packed full-domain simulator for kit op lists (own code).

All x in [1, 3*1022^2] (or the inputs of chosen 64-bit words), 64 inputs per uint64 word; wires 0..21 start as x.
Tracks values, the sign plane (Z / CZ / CCZ / ANDE outcome phases are assumed exact: ANDE is asserted) and the
rotation angle per input (uint64 over 2^64 turns).  `live_trace` records the number of nonzero wires after each op.
"""
from __future__ import annotations

import numpy as np

MAXX = 3 * 1022 ** 2
NWORDS = (MAXX + 63) // 64


class PSim:
    def __init__(self, nq: int, words=None):
        self.widx = np.arange(NWORDS) if words is None else np.asarray(words)
        nw = len(self.widx)
        x = (self.widx[:, None].astype(np.int64) * 64 + np.arange(64)[None, :]) + 1
        valid = x <= MAXX
        self.xs = np.where(valid, x, 1).reshape(-1)
        self.validb = valid.reshape(-1)
        self.valid = np.packbits(valid.reshape(-1), bitorder='little').view(np.uint64)
        self.q = np.zeros((nq, nw), np.uint64)
        for b in range(22):
            bits = ((self.xs >> b) & 1).astype(bool)
            self.q[b] = np.packbits(bits, bitorder='little').view(np.uint64) & self.valid
        self.sign = np.zeros(nw, np.uint64)
        self.ang = np.zeros(nw * 64, np.uint64)
        self.nq = nq

    def unpack(self, w) -> np.ndarray:
        return np.unpackbits(self.q[w].view(np.uint8), bitorder='little').astype(np.int64)

    def reg(self, wires, signed=False) -> np.ndarray:
        """integer value of the register (LSB first) per input (invalid inputs included; mask with validb)."""
        v = np.zeros(len(self.xs), np.int64)
        for i, w in enumerate(wires):
            if w is None:
                continue
            v |= self.unpack(w) << i
        if signed and wires:
            top = 1 << (len(wires) - 1)
            v = np.where(v >= top, v - 2 * top, v)
        return v

    def live(self):
        return [w for w in range(self.nq) if self.q[w].any()]

    def run(self, ops, check=True, live_trace=False, start=0, stop=None):
        q = self.q
        tr = [] if live_trace else None
        nz = None
        if live_trace:
            nz = np.array([bool(q[w].any()) for w in range(self.nq)])
        for i, o in enumerate(ops[start:stop], start):
            g = o[0]
            if g == 'CX':
                q[o[2]] ^= q[o[1]]
                t = (o[2],)
            elif g == 'X':
                q[o[1]] ^= self.valid
                t = (o[1],)
            elif g == 'CCX' or g == 'ANDC':
                if g == 'ANDC' and check and q[o[3]].any():
                    raise AssertionError(f'op {i}: ANDC onto nonzero q{o[3]}')
                q[o[3]] ^= q[o[1]] & q[o[2]]
                t = (o[3],)
            elif g == 'ANDE':
                if check and (q[o[3]] ^ (q[o[1]] & q[o[2]])).any():
                    raise AssertionError(f'op {i}: ANDE q{o[3]} != q{o[1]} q{o[2]}')
                q[o[3]] = 0
                t = (o[3],)
            elif g == 'SWAP':
                a, b = o[1], o[2]
                d = q[a] ^ q[b]
                q[a] ^= d
                q[b] ^= d
                t = (a, b)
            elif g == 'CSWAP':
                c, a, b = o[1], o[2], o[3]
                d = (q[a] ^ q[b]) & q[c]
                q[a] ^= d
                q[b] ^= d
                t = (a, b)
            elif g == 'Z':
                self.sign ^= q[o[1]]
                t = ()
            elif g == 'CZ':
                self.sign ^= q[o[1]] & q[o[2]]
                t = ()
            elif g == 'CCZ':
                self.sign ^= q[o[1]] & q[o[2]] & q[o[3]]
                t = ()
            elif g == 'ZP':
                on = self.unpack(o[1]).astype(bool)
                self.ang[on] += np.uint64(o[2])
                t = ()
            else:
                raise ValueError(g)
            if live_trace:
                for w in t:
                    nz[w] = bool(q[w].any())
                tr.append(int(nz.sum()))
        return tr
