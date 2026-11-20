"""Stage-boundary full-domain state check + per-stage liveness report.

    cd src && ../.venv/bin/python -m gen_invsqrt.tests.boundary [CIRCUIT.kmb|.kmx] [--out J.json]
        [--write-layout] [--seeds 1 2] [--ref J.json]

CIRCUIT defaults to the all-replay build.  Stage boundaries: for a gen_invsqrt build they come from the
assembly; for an external circuit, from replay/p28/MANIFEST.json (1-based line numbers of the P28 kmx), so
an external circuit must have the P28 line structure.

For every boundary (entry of each stage, plus END) it records, over all 3,133,452 inputs:
  live      wires nonzero on at least one input
  wires     {wire: sha1-16 of its full-domain value}
  state     sha1 of the (live wire, value) list
  phase     sha1 of the dyadic phase counter (mod 8, units of pi/4); `phase_clean` = identical for two HMR
            seeds, i.e. no outstanding measurement-phase debt at this boundary (else the phase is not a
            function of x and is not compared)
  q_seed_independent  wire values identical for both seeds
Per stage: peak width, ops at the peak, ops at width Q, first/last line at the peak, and clusters of
width-Q ops (rule fixed here: maximal runs of ops at width Q, runs separated by <= 10 ops merged).
END checks: x intact on q0..q21, every other wire zero.
--ref compares boundaries against a reference JSON (exit = state/wires; phase only where both are clean).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from .. import PKG
from ..kmx import read_lines
from ..stages import STAGE_NAMES
from .sim import Sim, parse, X_BITS

CLUSTER_GAP = 10
DEFAULT_SEEDS = (1, 2)


def starts_from_manifest(lines):
    from .. import replay
    b = replay.bounds('p28')
    return {s: b[s][0] for s in STAGE_NAMES}  # 1-based line numbers


def run(lines: list[str], starts: dict[str, int], seeds=DEFAULT_SEEDS, nq=None, liveness=True):
    """starts: stage -> 1-based line of its first op.  Returns the report dict."""
    ops, src = parse(lines)
    # op index at which each stage starts (first op whose source line >= start)
    src1 = np.array(src) + 1
    st_op = {s: int(np.searchsorted(src1, ln)) for s, ln in starts.items()}
    order = [s for s in STAGE_NAMES if s in st_op]
    bnd_at = {}
    for s in order:
        bnd_at.setdefault(st_op[s], []).append(s)
    runs = []
    t0 = time.time()
    for si, seed in enumerate(seeds):
        S = Sim(ops, nq=nq, seed=seed)
        nz = np.array([S.q[w].any() for w in range(S.nq)])
        cnt = np.zeros(len(ops), np.int16) if (liveness and si == 0) else None
        snaps = {}

        def snap(name):
            snaps[name] = {'live': S.live(), 'wires': {w: S.wire_hash(w) for w in S.live()},
                           'phase': S.phase_hash()}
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
    secs = time.time() - t0
    bounds = []
    for s in order + ['END']:
        a = snaps[s]
        state = hashlib.sha1(json.dumps(sorted(a['wires'].items())).encode()).hexdigest()[:16]
        rec = {'stage': s, 'line': starts.get(s, len(lines) + 1), 'n_live': len(a['live']), 'live': a['live'],
               'wires': {str(w): h for w, h in a['wires'].items()}, 'state': state, 'phase': a['phase']}
        if len(runs) > 1:
            b = runs[1][0][s]
            rec['q_seed_independent'] = a['wires'] == b['wires']
            rec['phase_clean'] = a['phase'] == b['phase']
        bounds.append(rec)
    rep = {'Q': Q, 'ops': len(ops), 'lines': len(lines), 'seeds': list(seeds), 'sim_seconds': round(secs, 1),
           'end': end_ok, 'boundaries': bounds}
    if cnt is not None:
        rep['liveness'] = liveness_report(cnt, src, st_op, order, Q)
        rep['peak'] = int(cnt.max())
    return rep


def liveness_report(cnt, src, st_op, order, Q):
    out = []
    edges = [st_op[s] for s in order] + [len(cnt)]
    for k, s in enumerate(order):
        lo, hi = edges[k], edges[k + 1]
        c = cnt[lo:hi]
        if c.size == 0:
            out.append({'stage': s, 'ops': 0, 'peak': None}); continue
        pk = int(c.max())
        at_pk = np.nonzero(c == pk)[0]
        atQ = np.nonzero(c == Q)[0]
        clusters = []
        for j in atQ:
            if clusters and j - clusters[-1][1] <= CLUSTER_GAP + 1:
                clusters[-1][1] = j
            else:
                clusters.append([j, j])
        out.append({'stage': s, 'ops': int(hi - lo), 'peak': pk, 'ops_at_peak': int(at_pk.size),
                    'ops_at_Q': int(atQ.size),
                    'peak_lines': [src[lo + int(at_pk[0])] + 1, src[lo + int(at_pk[-1])] + 1],
                    'clusters_at_Q': len(clusters),
                    'cluster_lines': [[src[lo + a] + 1, src[lo + b] + 1] for a, b in clusters[:200]]})
    return out


def derive_layout(rep):
    """Role table: x<i> | const0 | by:<stage that produced the value>[@q<wire it was produced on>]."""
    xh = {}
    first_seen = {}  # value hash -> (producer stage, wire)
    out = []
    bs = rep['boundaries']
    for bi, b in enumerate(bs):
        producer = bs[bi - 1]['stage'] if bi else 'input'
        roles = {}
        for w in range(rep['Q']):
            h = b['wires'].get(str(w))
            if h is None:
                roles[str(w)] = 'const0'
                continue
            if bi == 0 and w < X_BITS:
                xh[h] = w
            if h in xh:
                roles[str(w)] = f'x{xh[h]}'
                continue
            if h not in first_seen:
                first_seen[h] = (producer, w)
            s0, w0 = first_seen[h]
            roles[str(w)] = f'by:{s0}' + ('' if w0 == w else f'@q{w0}')
        out.append({'stage': b['stage'], 'line': b['line'], 'live': b['live'], 'roles': roles,
                    'state': b['state'], 'phase_clean': b.get('phase_clean')})
    return {'Q': rep['Q'], 'source': 'gen_invsqrt.tests.boundary --write-layout (all-replay P28)',
            'roles': 'x<i> input bit; const0 idle; by:<S> value first produced by stage S (@q<k>: on wire k)',
            'stash_note': 'P28: 12 residual-stash wires at the phase point (LOWQ_FEASIBILITY §4)', 'boundaries': out}


def compare(rep, ref):
    """List of (stage, field, detail) mismatches between two reports."""
    bad = []
    R = {b['stage']: b for b in ref['boundaries']}
    for b in rep['boundaries']:
        r = R.get(b['stage'])
        if r is None:
            bad.append((b['stage'], 'missing', '')); continue
        if b['live'] != r['live']:
            bad.append((b['stage'], 'live', f"{sorted(set(b['live']) ^ set(r['live']))}"))
        elif b['state'] != r['state']:
            diff = [w for w in b['wires'] if b['wires'][w] != r['wires'][w]]
            bad.append((b['stage'], 'values', f'wires {diff}'))
        if b.get('phase_clean') and r.get('phase_clean') and b['phase'] != r['phase']:
            bad.append((b['stage'], 'phase', ''))
    return bad


def print_report(rep, file=sys.stdout):
    p = lambda *a: print(*a, file=file)
    p(f"Q={rep['Q']} ops={rep['ops']} peak={rep.get('peak')} sim {rep['sim_seconds']} s  END {rep['end']}")
    p(f"{'boundary':>15} {'line':>6} live  q-seed-indep  phase-clean  state")
    for b in rep['boundaries']:
        p(f"{b['stage']:>15} {b['line']:>6} {b['n_live']:>4}  {str(b.get('q_seed_independent')):>12}  "
          f"{str(b.get('phase_clean')):>11}  {b['state']}")
    if 'liveness' in rep:
        p(f"\n{'stage':>15} {'ops':>5} {'peak':>4} {'@peak':>5} {'@Q':>5} {'clus@Q':>6}  peak lines")
        for s in rep['liveness']:
            if s['peak'] is None:
                p(f"{s['stage']:>15} {0:>5}    -"); continue
            p(f"{s['stage']:>15} {s['ops']:>5} {s['peak']:>4} {s['ops_at_peak']:>5} {s['ops_at_Q']:>5} "
              f"{s['clusters_at_Q']:>6}  {s['peak_lines'][0]}-{s['peak_lines'][1]}")


def default_build():
    from ..build import Ctx, assemble, parse_modes
    from ..layout import Layout
    lines, info = assemble(parse_modes(['all=replay']), Ctx(layout=Layout()))
    return lines, {i['stage']: i['start'] for i in info}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('circuit', nargs='?')
    ap.add_argument('--out')
    ap.add_argument('--write-layout', action='store_true')
    ap.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS))
    ap.add_argument('--ref')
    a = ap.parse_args(argv)
    if a.circuit:
        lines = read_lines(a.circuit)
        starts = starts_from_manifest(lines)
    else:
        lines, starts = default_build()
    rep = run(lines, starts, seeds=a.seeds)
    print_report(rep)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + '\n')
    if a.write_layout:
        f = PKG / 'data' / 'layout_p28.json'
        f.write_text(json.dumps(derive_layout(rep), indent=1) + '\n')
        print('layout ->', f)
    ok = rep['end']['x_intact'] and rep['end']['scratch_zero']
    if a.ref:
        bad = compare(rep, json.loads(Path(a.ref).read_text()))
        print('compare vs ref:', 'MATCH' if not bad else bad)
        ok = ok and not bad
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
