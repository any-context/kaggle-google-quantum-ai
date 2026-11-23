"""inv_decode.divreg -- find the dividend register of a non-restoring divider row by row (own code).

    divreg.py KMX OP WORD.npy [--j A B] [--drop 22,23,24]

At a row boundary OP of a division N / d (d = 2 isqrt(n >> 4) + 1, the P32X MAIN divisor) the partial remainder is
R_j = (Y mod 2^j) d + (final remainder), Y = the finished quotient word (WORD.npy, one int per x, e.g. the op-12000
word of gen-inv-q37).  For each j the script least-squares fits R_j on the wire bits at OP: a clean binary register
shows integer power-of-two weights and a residual of the order of d (rms ~ 880 on P32X); otherwise rms ~ sd(R_j).
`fit_weights` returns the integer weights so that N = sum w_q q + c + (Y >> j) 2^j d can be read off the circuit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from gen_invsqrt.tests.sim import MAXX, Sim, parse  # noqa: E402


def norm_all():
    x = np.arange(1, MAXX + 1, dtype=np.int64); n = x.copy(); k = np.zeros_like(x)
    while True:
        m = n < (1 << 20)
        if not m.any():
            break
        n[m] <<= 2; k[m] += 1
    return n, k


def isqrt_arr(a):
    r = np.floor(np.sqrt(a.astype(np.float64))).astype(np.int64)
    r -= r * r > a; r += (r + 1) ** 2 <= a
    return r


def planes_at(kmx, op):
    ops = parse(Path(kmx).read_text().split('\n'))[0]
    S = Sim(ops, seed=1, hmr='zero', phase=False)
    for i in range(op):
        S.step(i)
    return np.unpackbits(S.q.view(np.uint8), axis=1, bitorder='little')[:, :MAXX].astype(bool)


def fit_weights(P, target, wires, mask, nsamp=300000, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.choice(np.flatnonzero(mask), min(nsamp, int(mask.sum())), replace=False)
    A = np.column_stack([P[w][s] for w in wires] + [np.ones(len(s))]).astype(float)
    c, *_ = np.linalg.lstsq(A, target[s].astype(float), rcond=None)
    r = target[s] - A @ c
    return c, float(np.sqrt((r ** 2).mean())), float(target[s].std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx'); ap.add_argument('op', type=int); ap.add_argument('word')
    ap.add_argument('--j', nargs=2, type=int, default=[9, 27]); ap.add_argument('--drop', default='22,23,24')
    o = ap.parse_args()
    n, k = norm_all(); Y = np.load(o.word).astype(np.int64)
    d = 2 * isqrt_arr(n >> 4) + 1
    P = planes_at(o.kmx, o.op)
    drop = {int(t) for t in o.drop.split(',') if t}
    wires = [w for w in range(P.shape[0]) if P[w].any() and not P[w].all() and w not in drop]
    mask = k < 7
    for j in range(*o.j):
        T = Y * d - (Y >> j) * d * (1 << j)
        c, rms, sd = fit_weights(P, T, wires, mask)
        line = f'j {j:2d}: sd {sd:.4g} rms {rms:.4g}'
        if rms < 0.01 * sd:
            line += '  weights ' + ' '.join(f'q{w}:{"-" if x < 0 else ""}2^{np.log2(abs(x)):.2f}'
                                          for w, x in zip(wires, c) if abs(x) > 0.5)
        print(line)


if __name__ == '__main__':
    main()
