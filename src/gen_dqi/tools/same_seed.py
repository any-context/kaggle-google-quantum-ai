"""Same-seed DQI comparison with the official verifier (own code): for each --seed, run
data/verifiers/dqi/verify_submission_dqi.py FILE --seed S on every file and print score / errors / mean Toffoli.
Run under flock /tmp/claude-1000/dqi_verify.lock with ulimit -v 16777216.

    cd src && ../.venv/bin/python -m gen_dqi.tools.same_seed A.kmb B.kmb --seeds 1 2 3 [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def run(path, seed, workers):
    env = dict(os.environ, PYTHONPATH=str(REPO / 'data/kickmix'))
    r = subprocess.run([sys.executable, str(REPO / 'data/verifiers/dqi/verify_submission_dqi.py'), str(path),
                        '--seed', str(seed), '--max-workers', str(workers)], capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    vals = {k: float(v) for k, v in re.findall(r'"(score|value_errors|phase_errors|toffoli_count|num_qubits)": ([0-9.eE+-]+)', out)}
    if not vals:
        raise RuntimeError(out[-2000:])
    return vals


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3])
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args(argv)
    rows = []
    for s in a.seeds:
        for f in a.files:
            v = run(f, s, a.workers)
            rows.append(dict(seed=s, file=f, **v))
            print(json.dumps(rows[-1]), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
