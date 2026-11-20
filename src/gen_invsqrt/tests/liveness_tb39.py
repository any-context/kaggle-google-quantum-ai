"""Full-domain liveness / boundary report for the ThemBones TB39 circuit (or any circuit without P28's line structure).

    cd src && ../.venv/bin/python -m gen_invsqrt.tests.liveness_tb39 CIRCUIT.kmb [--tags TAGS.json --emit EMIT.kmx]
        [--json OUT.json] [--seeds 1 2]

Stage segmentation: the generator's own stage tags (Circ.tags, dumped by base_tb39 with params tags=True as
emit-kmx line numbers) are carried to the final circuit through the classical bit ids of HMRs, which every
text pass after the emit keeps: a tag's anchor is the first `HMR qW bK` at or after its emit line, and the stage
starts in the final circuit at the line of `HMR q* bK` (so a boundary may sit a few ops after the true start).
Without --tags the circuit is one segment.
Per segment (gen_invsqrt.tests.boundary.liveness_report): peak width, ops at peak, ops at width Q, width-Q clusters.
Per boundary: live wires, state hash, phase hash, seed independence and phase cleanliness (two HMR seeds).
END: x intact, scratch zero.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from ..kmx import read_lines
from .boundary import liveness_report
from .sim import Sim, X_BITS, parse


def carry_tags(tags: list, emit_lines: list[str], final_lines: list[str]) -> list[tuple[str, int]]:
    """tags: [(emit kmx 1-based line of the stage's first op, name)] -> [(name, final 1-based line)]."""
    hb = re.compile(r'^HMR q\d+ b(\d+)$')
    fpos = {}
    for i, l in enumerate(final_lines):
        m = hb.match(l.strip())
        if m:
            fpos.setdefault(m.group(1), i + 1)
    out, seen = [], {}
    for ln, name in tags:
        k = None
        for j in range(max(0, ln - 1), len(emit_lines)):
            m = hb.match(emit_lines[j].strip())
            if m and m.group(1) in fpos:
                k = m.group(1)
                break
        if k is None:
            continue
        if name in ('END', 'PRE', 'ALL'):
            name = 'S_' + name                      # the generator's END stage vs the report's END boundary
        n = seen.get(name, 0)
        seen[name] = n + 1
        out.append((name if n == 0 else '%s#%d' % (name, n + 1), fpos[k]))
    out.sort(key=lambda t: t[1])
    return out


def run(lines: list[str], starts: list[tuple[str, int]], seeds=(1, 2)) -> dict:
    ops, src = parse(lines)
    src1 = np.array(src) + 1
    order = [s for s, _ in starts] or ['ALL']
    st_op = {s: int(np.searchsorted(src1, ln)) for s, ln in starts} if starts else {'ALL': 0}
    if starts and st_op[order[0]] > 0:
        order = ['PRE'] + order
        st_op['PRE'] = 0
    bnd_at = {}
    for s in order:
        bnd_at.setdefault(st_op[s], []).append(s)
    runs = []
    t0 = time.time()
    for si, seed in enumerate(seeds):
        S = Sim(ops, seed=seed)
        nz = np.array([S.q[w].any() for w in range(S.nq)])
        cnt = np.zeros(len(ops), np.int16) if si == 0 else None
        snaps = {}

        def snap(name):
            snaps[name] = {'live': S.live(), 'wires': {w: S.wire_hash(w) for w in S.live()}, 'phase': S.phase_hash()}
        for i in range(len(ops)):
            for s in bnd_at.get(i, ()):
                snap(s)
            S.step(i)
            if cnt is not None:
                for w in S.touched(i):
                    nz[w] = S.q[w].any()
                cnt[i] = nz.sum()
        snap('END')
        end_ok = {'x_intact': S.x_intact(), 'scratch_zero': all(not S.q[w].any() for w in range(X_BITS, S.nq)),
                  'generic_rotations': S.generic_rot}
        runs.append((snaps, cnt, end_ok, S.nq))
    snaps, cnt, end_ok, Q = runs[0]
    bounds = []
    for s in order + ['END']:
        a = snaps[s]
        state = hashlib.sha1(json.dumps(sorted(a['wires'].items())).encode()).hexdigest()[:16]
        rec = {'stage': s, 'op': st_op.get(s, len(ops)), 'n_live': len(a['live']), 'live': a['live'], 'state': state,
               'phase': a['phase']}
        if len(runs) > 1:
            b = runs[1][0][s]
            rec['q_seed_independent'] = a['wires'] == b['wires']
            rec['phase_clean'] = a['phase'] == b['phase']
        bounds.append(rec)
    return {'Q': Q, 'ops': len(ops), 'seeds': list(seeds), 'sim_seconds': round(time.time() - t0, 1), 'end': end_ok,
            'end_seed_agree': all(r[2] == runs[0][2] for r in runs), 'peak': int(cnt.max()),
            'ops_at_Q_total': int((cnt == Q).sum()), 'boundaries': bounds,
            'liveness': liveness_report(cnt, src, st_op, order, Q)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('circuit')
    ap.add_argument('--tags', help='tags JSON from base_tb39 (params tags=True)')
    ap.add_argument('--emit', help='the emit kmx the tags refer to')
    ap.add_argument('--json')
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    a = ap.parse_args(argv)
    lines = read_lines(a.circuit)
    starts = []
    if a.tags:
        T = json.loads(Path(a.tags).read_text())
        starts = carry_tags([(t['line'], t['name']) for t in T['tags']], Path(a.emit).read_text().split('\n'), lines)
    rep = run(lines, starts, seeds=tuple(a.seeds))
    print(f"Q={rep['Q']} peak={rep['peak']} ops={rep['ops']} ops at Q: {rep['ops_at_Q_total']}  END {rep['end']} "
          f"seeds agree {rep['end_seed_agree']}  ({rep['sim_seconds']} s)")
    print(f"{'stage':>12} {'op':>6} {'ops':>5} {'live@in':>7} {'peak':>4} {'@peak':>5} {'@Q':>5} {'clus@Q':>6} {'phase_clean':>11}")
    bmap = {b['stage']: b for b in rep['boundaries']}
    for s in rep['liveness']:
        b = bmap[s['stage']]
        if s['peak'] is None:
            continue
        print(f"{s['stage']:>12} {b['op']:>6} {s['ops']:>5} {b['n_live']:>7} {s['peak']:>4} {s['ops_at_peak']:>5} "
              f"{s['ops_at_Q']:>5} {s['clusters_at_Q']:>6} {str(b.get('phase_clean')):>11}")
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, default=str) + '\n')


if __name__ == '__main__':
    main()
