"""inv_decode.rotmap -- what every non-dyadic rotation of a k-muxed PHASE acts on (own code).

    rotmap.py KMX WORD.npy [--lo 13600 --hi 17700]

For each Z_POW with a non-dyadic angle in [lo, hi): the weight j (angle ~ 2^-j turn) and, per k class (k = 0..10),
the word bit Y[i] (or ~Y[i]) that the rotated wire equals on the whole class ('0'/'1' constant, '-' none), plus
whether the wire is a function of (Y >> 2, k) at all.  On P32X every rotated wire is a function of (Y >> 2, k) (no
refinement data below the word); the '-' cells are balanced nonlinear functions of the word.
"""
from __future__ import annotations

import argparse
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from divreg import MAXX, Sim, parse, norm_all  # noqa: E402


def is_function(key, b):
    o = np.argsort(key, kind='stable'); ks = key[o]; bs = b[o].astype(np.int8)
    brk = np.flatnonzero(np.diff(ks)) + 1; st = np.concatenate([[0], brk])
    return bool((np.minimum.reduceat(bs, st) == np.maximum.reduceat(bs, st)).all())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kmx'); ap.add_argument('word')
    ap.add_argument('--lo', type=int, default=13600); ap.add_argument('--hi', type=int, default=17700)
    o = ap.parse_args()
    n, k = norm_all(); Y = np.load(o.word).astype(np.int64)
    Yb = [((Y >> i) & 1).astype(bool) for i in range(27)]
    KC = [k == kk for kk in range(11)]
    ops = parse(Path(o.kmx).read_text().split('\n'))[0]
    rots = [i for i, (kd, a, c) in enumerate(ops)
            if kd == 'Z_POW' and (Fraction(a[1]) * 4).denominator != 1 and o.lo <= i < o.hi]
    S = Sim(ops, seed=1, hmr='zero', phase=False); j0 = 0
    for ri in rots:
        while j0 < ri:
            S.step(j0); j0 += 1
        w = ops[ri][1][0]; t = float(Fraction(ops[ri][1][1])) / 2; t = t - 1 if t > .5 else t
        b = np.unpackbits(S.q[w].view(np.uint8), bitorder='little')[:MAXX].astype(bool)
        cells = []
        for m in KC:
            bb = b[m]; c = '-'
            if bb.all():
                c = '1'
            elif not bb.any():
                c = '0'
            else:
                for i in range(27):
                    if (Yb[i][m] == bb).all():
                        c = str(i); break
                    if (Yb[i][m] != bb).all():
                        c = '~' + str(i); break
            cells.append(f'{c:>3s}')
        print(f'op {ri:6d} q{w:<2d} j {-np.log2(abs(t)):6.2f} f(Y>>2,k)={int(is_function((Y >> 2) * 16 + k, b))}',
              ' '.join(cells))


if __name__ == '__main__':
    main()
