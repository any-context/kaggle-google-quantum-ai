"""One experiment of the own DQI generator (own code): build mliston's generator with own layers, apply our passes,
count, and compare with the reference build under the official verifier on the same seeds.

    cd src && ../.venv/bin/python -m gen_dqi.tools.own_check NAME --layer own/x.py [--layer ...] [--seeds 1 2 3]
        [--no-verify] [--out-dir ../build/evo51/own]

Writes OUT_DIR/NAME/dqi.kmb and report.json. Reference = db78cc48 (mliston 3c03fa53 + leaf19 + measure_first):
Q 889, static 333,679, executed 333,233.10 / .04 / .09 on seeds 1 / 2 / 3, 0 failed shots.
Locks: the build runs under /tmp/claude-1000/heavy1.lock (ulimit 16 GB), the verifier under dqi_verify.lock.
Frontier to beat: 900 qubits x 316,117 executed Toffolis (3bfc0146) = 889 qubits x 323,988.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import resource
import sys
import time
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'gen_dqi.tools'

from .. import base_mliston as B, kmb as K  # noqa: E402
from ..passes import PASSES  # noqa: E402
from . import same_seed  # noqa: E402

REF = dict(q=889, static=333679, executed={1: 333233.09584960935, 2: 333233.04294921877, 3: 333233.0902734375})
FRONTIER = 900 * 900 * 316116.58


class Lock:
    def __init__(self, name):
        self.path = f'/tmp/claude-1000/{name}.lock'

    def __enter__(self):
        self.fh = open(self.path, 'w')
        fcntl.flock(self.fh, fcntl.LOCK_EX)

    def __exit__(self, *a):
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--layer', dest='layers', action='append', default=[])
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    ap.add_argument('--no-verify', action='store_true')
    ap.add_argument('--no-pass', action='store_true')
    ap.add_argument('--out-dir', default=str(B.REPO / 'build/evo51/own'))
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args(argv)
    resource.setrlimit(resource.RLIMIT_AS, (16 << 30, 16 << 30))
    out = Path(a.out_dir).resolve() / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Lock('heavy1'):
        src = B.build(out / 'work', layers=a.layers, name=a.name)
        k = K.read(str(src))
        rep = dict(name=a.name, layers=a.layers, generator_sha256=B.sha256(src), generator=k.static_counts(), steps=[])
        for nm in ([] if a.no_pass else ['leaf19', 'measure_first']):
            before = k.static_counts()['toffoli_like']
            k, info = PASSES[nm](k)
            rep['steps'].append(dict(name=nm, delta=k.static_counts()['toffoli_like'] - before))
        rep.update(K.write(k, str(out / 'dqi.kmb')), static=k.static_counts(), build_seconds=round(time.time() - t0, 1))
    st = rep['static']
    print(f"{a.name}: Q {st['num_qubits']} static {st['toffoli_like']} ({st['toffoli_like'] - REF['static']:+d} vs "
          f"reference) sha {rep['sha256'][:8]}", flush=True)
    if not a.no_verify:
        rep['verify'] = []
        with Lock('dqi_verify'):
            for s in a.seeds:
                v = same_seed.run(out / 'dqi.kmb', s, a.workers)
                d = v['toffoli_count'] - REF['executed'].get(s, float('nan'))
                rel = v['num_qubits'] ** 2 * v['toffoli_count'] / FRONTIER - 1
                rep['verify'].append(dict(seed=s, **v, delta_vs_reference=d, cost_vs_frontier=rel))
                print(f"  seed {s}: executed {v['toffoli_count']:.2f} ({d:+.2f}) value_err {v['value_errors']:.0f} "
                      f"phase_err {v['phase_errors']:.0f}  Q^2 T vs frontier {rel:+.3%}", flush=True)
    (out / 'report.json').write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
