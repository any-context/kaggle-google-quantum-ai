"""Validate tests/sim.py against kickmix's own simulator (AGENTS.md §3 rung 4: validate any simulator first).

    cd src && ../.venv/bin/python -m gen_invsqrt.tests.validate_kickmix [--words 0 1024 ...] [--stages ...]

For each chosen boundary, the circuit prefix up to that line is simulated by kickmix on a block of inputs and
all wire values are compared with the bit-sliced simulator on the same inputs.  (Wire values are
seed-independent at every P28 boundary, see tests/boundary.py, so the HMR outcome draw does not matter.)
"""
from __future__ import annotations

import argparse
import io
import sys

import numpy as np

from .boundary import default_build
from .sim import Sim, parse, X_BITS


def kickmix_state(prefix: list[str], xs: np.ndarray, nq: int) -> np.ndarray:
    import kickmix as km
    c = km.Circuit.from_file(io.StringIO('\n'.join(prefix) + '\n'), format='kmx')
    xr = km.array(list(c.register_data['x']))
    allq = km.array([km.q(i) for i in range(nq)])
    s = km.Simulator(batch_size=len(xs), seed=11, debug_print=False)
    s.write_across_shots(xr, ((xs[None, :] >> np.arange(X_BITS, dtype=np.uint64)[:, None]) & 1) == 1)
    s.do(c)
    st = np.asarray(s.read_across_shots(allq))
    if st.shape[0] != nq:
        st = st.T
    return st.astype(bool)  # nq x n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--word0', type=int, default=0, help='first 64-input word of the sample')
    ap.add_argument('--nwords', type=int, default=256)
    ap.add_argument('--stages', nargs='+', default=['table1', 'div_phase', 'table2', 'phase_debt', 'END'])
    a = ap.parse_args(argv)
    lines, starts = default_build()
    starts['END'] = len(lines) + 1
    widx = np.arange(a.word0, a.word0 + a.nwords)
    xs = (widx[:, None] * 64 + np.arange(64)[None, :]).reshape(-1).astype(np.uint64) + 1
    ok = True
    for st in a.stages:
        ln = starts[st]
        prefix = lines[:ln - 1]
        ops, _ = parse(prefix)
        S = Sim(ops, nq=44, word_idx=widx, phase=False)
        for i in range(len(ops)):
            S.step(i)
        mine = np.unpackbits(S.q.view(np.uint8), axis=1, bitorder='little').astype(bool)
        ref = kickmix_state(prefix, xs, 44)
        same = np.array_equal(mine, ref)
        ok &= same
        print(f'{st:>15} line {ln:>6}: {"MATCH" if same else "DIFF"} on {len(xs)} inputs'
              + ('' if same else f' wires {np.nonzero((mine != ref).any(axis=1))[0].tolist()}'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
