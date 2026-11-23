"""inv_decode.span -- full-domain state sampling and GF(2) affine-span tests for invsqrt kmx circuits (own code).

Why: post passes (affine relabels, CX fan-outs) store logical register bits as XORs of several wires, so plain
value hashes miss shared values between two circuits. Testing membership in the affine span of all wires at one op
(over GF(2), on NS sampled inputs; false-positive probability ~2^-(NS-Q)) finds them.

    S = Sampler(kmx_path)          # parses, simulates with src/gen_invsqrt/tests/sim.py (HMR seed 1)
    for op, vecs in S.walk([1000, 2000]): B = Basis(vecs + [S.ALL]); B.contains(v)
    target vectors: S.int_bits(f, nbits) with f(x, n, k) -> int (n = x 4^k in [2^20, 2^22))
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from gen_invsqrt.tests.sim import MAXX, Sim, parse  # noqa: E402


def norm(x: int) -> tuple[int, int]:
    k = 0
    while x < (1 << 20):
        x <<= 2
        k += 1
    return x, k


class Basis:
    """GF(2) row basis of python-int bit vectors (pivot = highest set bit)."""

    def __init__(self, vecs=()):
        self.B: dict[int, int] = {}
        for v in vecs:
            self.add(v)

    def reduce(self, v: int) -> int:
        for p in sorted(self.B, reverse=True):
            if (v >> p) & 1:
                v ^= self.B[p]
        return v

    def add(self, v: int) -> bool:
        v = self.reduce(v)
        if v:
            self.B[v.bit_length() - 1] = v
            return True
        return False

    def contains(self, v: int) -> bool:
        return self.reduce(v) == 0

    def __len__(self):
        return len(self.B)


class Sampler:
    def __init__(self, kmx: str, ns: int = 4096, seed: int = 7, hmr_seed: int = 1):
        rng = np.random.default_rng(seed)
        self.idx = np.sort(rng.choice(MAXX, ns, replace=False))
        self.wi, self.bi = self.idx >> 6, (self.idx & 63).astype(np.uint64)
        self.ns = ns
        self.ALL = (1 << ns) - 1
        self.xs = [int(i) + 1 for i in self.idx]
        self.nk = [norm(x) for x in self.xs]
        self.ops, _ = parse(Path(kmx).read_text().split('\n'))
        self.hmr_seed = hmr_seed

    def vecs(self, S: Sim) -> list[int]:
        """one python int per wire, bit s = value on sample s."""
        M = ((S.q[:, self.wi] >> self.bi) & np.uint64(1)).astype(np.uint8)
        return [int.from_bytes(np.packbits(r[::-1]).tobytes(), 'big') for r in M]

    def walk(self, points):
        """yield (op, wire vectors) at each op index in points (state BEFORE op)."""
        S = Sim(self.ops, seed=self.hmr_seed, phase=False)
        j = 0
        for p in sorted(points):
            while j < min(p, len(self.ops)):
                S.step(j)
                j += 1
            yield p, self.vecs(S)

    def int_bits(self, f, nbits: int | None = None, signed_offset: bool = False) -> list[tuple[int, int]]:
        """bits of the integer f(x, n, k) on the samples -> [(bit j, vector)], skipping constant planes. With
        signed_offset (or any negative value) bits are taken of v + 2^50 and limited to the magnitude + 1 so that
        pure sign-extension planes are not reported as extra matches."""
        vals = [f(x, n, k) for x, (n, k) in zip(self.xs, self.nk)]
        off = 1 << 50 if signed_offset or min(vals) < 0 else 0
        mag = max(abs(v) for v in vals)
        nb = mag.bit_length() + (1 if off else 0)
        if nbits is not None:
            nb = min(nb, nbits)
        out = []
        for j in range(nb):
            v = 0
            for s, val in enumerate(vals):
                if ((val + off) >> j) & 1:
                    v |= 1 << s
            if v not in (0, self.ALL):
                out.append((j, v))
        return out
