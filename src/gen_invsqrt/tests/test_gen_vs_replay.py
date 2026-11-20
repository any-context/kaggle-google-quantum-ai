"""A `gen` stage must reproduce the replay stage's boundary state exactly.

    cd src && ../.venv/bin/python -m gen_invsqrt.tests.test_gen_vs_replay [STAGE ...] [--all]

For each stage S (default: every stage whose module has GENERATED = True; `--all` = every stage, which in
M0a is a pass-through smoke test), build `all=replay` with S=gen, simulate the full domain, and compare every
boundary from S's exit onward with the all-replay reference: same live set, same full-domain value on
every live wire; phase compared where both boundaries are phase-clean (no outstanding HMR debt).
Also asserts the circuit ends with x intact and all scratch zero.  Exit code 0 = all pass.
Also importable by pytest (`test_generated_stages`).
"""
from __future__ import annotations

import argparse
import sys

from ..build import Ctx, assemble, parse_modes
from ..layout import Layout
from ..stages import STAGE_NAMES, module
from .boundary import run, compare

_REF = {}


def _report(modes_spec):
    lines, info = assemble(parse_modes(modes_spec), Ctx(layout=Layout()))
    return run(lines, {i['stage']: i['start'] for i in info}, liveness=False)


def reference():
    if 'ref' not in _REF:
        _REF['ref'] = _report(['all=replay'])
    return _REF['ref']


def check_stage(stage: str):
    ref = reference()
    rep = _report(['all=replay', f'{stage}=gen'])
    k = STAGE_NAMES.index(stage)
    later = set(STAGE_NAMES[k + 1:]) | {'END'}
    rep_l = dict(rep, boundaries=[b for b in rep['boundaries'] if b['stage'] in later])
    bad = compare(rep_l, ref)
    if not (rep['end']['x_intact'] and rep['end']['scratch_zero']):
        bad.append(('END', 'garbage', str(rep['end'])))
    return bad


def test_generated_stages():
    for s in STAGE_NAMES:
        if getattr(module(s), 'GENERATED', False):
            assert not check_stage(s), s


def negative_control():
    """The check must fail for a wrong gen stage: a value change (CX into scratch in root) and a phase-only
    change (Z on an x wire in root_inv, whose exit boundary is phase-clean)."""
    from .. import replay
    cases = {'root': ['CX q0 q40'], 'root_inv': ['Z q0']}
    res = {}
    for s, extra in cases.items():
        m = module(s)
        orig_gen, orig_flag = m.generate, m.GENERATED
        m.generate = lambda ctx, s=s, extra=extra: replay.block(s, ctx.replay_base) + extra
        m.GENERATED = True
        try:
            res[s] = check_stage(s)
        finally:
            m.generate, m.GENERATED = orig_gen, orig_flag
    return res


def test_negative_control():
    assert all(negative_control().values())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('stages', nargs='*')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--negative-control', action='store_true')
    a = ap.parse_args(argv)
    if a.negative_control:
        res = negative_control()
        for s, bad in res.items():
            print(f'{s:>15} perturbed: {"detected " + str(bad[:3]) if bad else "NOT DETECTED"}')
        sys.exit(0 if all(res.values()) else 1)
    stages = STAGE_NAMES if a.all else (a.stages or [s for s in STAGE_NAMES if getattr(module(s), 'GENERATED', False)])
    if not stages:
        print('no GENERATED stages yet (M0a); use --all for the pass-through smoke test')
    ok = True
    for s in stages:
        bad = check_stage(s)
        ok &= not bad
        print(f'{s:>15} gen={"own" if getattr(module(s), "GENERATED", False) else "pass-through"}: '
              + ('PASS' if not bad else f'FAIL {bad}'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
