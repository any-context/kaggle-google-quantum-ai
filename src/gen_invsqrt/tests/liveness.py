"""Per-stage full-domain liveness report (LOWQ_FEASIBILITY §6 item 3): peak width per stage, ops at the peak,
ops at width Q, and width-Q clusters under the fixed rule in boundary.CLUSTER_GAP (runs <= 10 ops apart merge).

    cd src && ../.venv/bin/python -m gen_invsqrt.tests.liveness [CIRCUIT] [--json data/liveness_p28.json]
Width = number of wires nonzero on at least one of the 3,133,452 inputs, after each op (inline `if` ops
count once; recon's bsim46 counted their PUSH/POP pseudo-ops too, hence its F = 724 vs 712 here).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..kmx import read_lines
from .boundary import run, default_build, starts_from_manifest, liveness_report  # noqa: F401


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('circuit', nargs='?')
    ap.add_argument('--json')
    a = ap.parse_args(argv)
    if a.circuit:
        lines = read_lines(a.circuit); starts = starts_from_manifest(lines)
    else:
        lines, starts = default_build()
    rep = run(lines, starts, seeds=(1,))
    print(f"Q={rep['Q']} peak={rep['peak']}  total ops at Q: {sum(s.get('ops_at_Q', 0) for s in rep['liveness'])}")
    print(f"{'stage':>15} {'ops':>5} {'peak':>4} {'@peak':>5} {'@Q':>5} {'clus@Q':>6}  peak lines")
    for s in rep['liveness']:
        if s['peak'] is None:
            continue
        print(f"{s['stage']:>15} {s['ops']:>5} {s['peak']:>4} {s['ops_at_peak']:>5} {s['ops_at_Q']:>5} "
              f"{s['clusters_at_Q']:>6}  {s['peak_lines'][0]}-{s['peak_lines'][1]}")
    if a.json:
        Path(a.json).write_text(json.dumps({'Q': rep['Q'], 'cluster_gap': 10, 'stages': rep['liveness']}, indent=1) + '\n')


if __name__ == '__main__':
    main()
