"""Per-stage static profile of a DQI kmb (own code): Toffoli-like ops by top-level '@enter:/@exit:' stage tags,
split by condition depth (0 = unconditional), plus HMR / qubit peaks.

    cd src && ../.venv/bin/python -m gen_dqi.tools.stage_profile X.kmb [Y.kmb ...] [--json out.json]
"""
from __future__ import annotations

import json
import sys

import numpy as np

from .. import kmb as K


def profile(path):
    k = K.read(path)
    ops = k.ops
    tagpos = np.flatnonzero(ops == K.INFO_TAG)
    tags = k.tags()
    assert len(tags) == len(tagpos)
    tof = np.isin(ops, K.TOFFOLI_LIKE)
    d = np.zeros(len(ops) + 1, np.int32)
    d[1:][ops == K.PUSH_CONDITION] = 1
    d[1:][ops == K.POP_CONDITION] = -1
    depth = np.cumsum(d)[:-1]
    ctof = np.concatenate([[0], np.cumsum(tof)])
    ctof0 = np.concatenate([[0], np.cumsum(tof & (depth == 0))])
    rows, open_ = [], {}
    for p, t in zip(tagpos.tolist(), tags):
        if t.startswith('@enter:'):
            open_.setdefault(t[7:], []).append(p)
        elif t.startswith('@exit:') and open_.get(t[6:]):
            a = open_[t[6:]].pop()
            nest = sum(len(v) for v in open_.values())
            rows.append(dict(stage=t[6:], start=a, end=p, nest=nest, tof=int(ctof[p] - ctof[a]),
                             tof_uncond=int(ctof0[p] - ctof0[a])))
    rows.sort(key=lambda r: r['start'])
    return dict(path=path, static=int(tof.sum()), static_uncond=int((tof & (depth == 0)).sum()),
                num_qubits=k.num_qubits, ops=len(ops), stages=rows, ntags=len(tags))


def main(argv):
    out = None
    if '--json' in argv:
        i = argv.index('--json'); out = argv[i + 1]; argv = argv[:i] + argv[i + 2:]
    res = []
    for p in argv:
        r = profile(p)
        res.append(r)
        print(f"{p}: Q {r['num_qubits']} static {r['static']} (uncond {r['static_uncond']}) ops {r['ops']} tags {r['ntags']}")
        agg = {}
        for s in r['stages']:
            if s['nest'] == 0:
                a = agg.setdefault(s['stage'], [0, 0, 0]); a[0] += 1; a[1] += s['tof']; a[2] += s['tof_uncond']
        for nm, (n, t, t0) in agg.items():
            print(f"   {nm:24s} x{n:<4d} static {t:8d}  uncond {t0:8d}")
    if out:
        json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1:])
