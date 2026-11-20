"""Full-domain equivalence of two invsqrt circuits at END in the 4 HMR outcome modes (own code, tests/sim.py).

For each mode (outcomes all 0, all 1, random seed 1, random seed 2) and each circuit, on all 3,133,452 x:
  * x register restored, every other wire zero at the end,
  * the dyadic phase (mod 8, units of pi/4) at the end equal to the reference's phase in mode 0
    (a correct circuit's final phase does not depend on the outcomes, so all 8 runs must agree),
  * every generic rotation (non-dyadic Z_POW, in order) sees the same wire value as in the reference;
    or, with --total, only the total phase per input (dyadic phase + sum of the rotation angles it sees) equal.
    python -m gen_invsqrt.tests.equiv4 REF.kmx|kmb NEW.kmx|kmb [--modes zero,one,r1,r2]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from fractions import Fraction

import numpy as np

from .sim import Sim, parse, X_BITS
from ..kmx import read_lines

MODES = {'zero': ('zero', 0), 'one': ('one', 0), 'r1': ('random', 1), 'r2': ('random', 2)}


def run(lines, mode):
    ops, _ = parse(lines)
    m, sd = MODES[mode]
    s = Sim(ops, seed=sd, hmr=m, phase=True)
    zp = []
    rot = np.zeros(s.nw * 64)               # generic rotation phase per input (units of pi, float)
    for i, (k, a, c) in enumerate(ops):
        if k == 'Z_POW' and (Fraction(a[1]) * 4).denominator != 1:
            v = s.q[a[0]] & s.mask
            if c is not None:
                v = v & s.b[c]
            zp.append(hashlib.sha1((s.q[a[0]] & s.valid).tobytes()).hexdigest()[:16])
            rot += np.unpackbits(v.view(np.uint8), bitorder='little') * float(Fraction(a[1]))
        s.step(i)
    dirty = [w for w in range(X_BITS, s.nq) if s.q[w].any()]
    ph = np.zeros(s.nw * 64)
    for j in range(3):
        ph += np.unpackbits(s.ph[j].view(np.uint8), bitorder='little') * (2 ** j) / 4.0
    tot = np.mod(ph + rot, 2.0)
    return dict(x=s.x_intact(), dirty=dirty, ph=s.phase_hash(), zp=zp, nq=s.nq, tot=tot)


def same_total(r, R, tol=1e-13) -> bool:
    d = np.abs(r['tot'] - R['tot'])
    return bool(np.all(np.minimum(d, 2.0 - d) < tol))


def equiv4(ref_lines, new_lines, modes=('zero', 'one', 'r1', 'r2'), log=print, total=False) -> bool:
    """total=False: dyadic phase and every rotation's input equal (passes that keep the rotations);
    total=True: only the total phase per input (dyadic + sum of rotation angles) equal (e.g. after a T fold)."""
    R = run(ref_lines, 'zero')
    ok = R['x'] and not R['dirty']
    log('ref  zero: x %s dirty %s phase %s rotations %d wires %d' % (R['x'], R['dirty'], R['ph'], len(R['zp']), R['nq']))
    for m in modes:
        for nm, L in (('ref', ref_lines), ('new', new_lines)):
            if nm == 'ref' and m == 'zero':
                continue
            r = run(L, m)
            exact = r['ph'] == R['ph'] and r['zp'] == R['zp']
            tot = same_total(r, R)
            e = r['x'] and not r['dirty'] and (tot if total else exact)
            log('%s %4s: x %s dirty %s dyadic phase %s rotation inputs %s total phase (dyadic + rotations) %s '
                'wires %d -> %s' % (nm, m, r['x'], r['dirty'], 'equal' if r['ph'] == R['ph'] else 'DIFF',
                                    'equal' if r['zp'] == R['zp'] else 'DIFF', 'equal' if tot else 'DIFF', r['nq'],
                                    'ok' if e else 'FAIL'))
            ok &= e
    log('EQUIV4 %s' % ('PASS' if ok else 'FAIL'))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('ref')
    ap.add_argument('new')
    ap.add_argument('--modes', default='zero,one,r1,r2')
    ap.add_argument('--total', action='store_true', help='compare the total phase only (T folds, rotation merges)')
    a = ap.parse_args(argv)
    ok = equiv4(read_lines(a.ref), read_lines(a.new), a.modes.split(','), total=a.total)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
