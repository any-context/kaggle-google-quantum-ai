"""Cut the P28 invsqrt circuit into stage blocks stored as data (replay/p28/NN_<stage>.txt + MANIFEST.json).

    .venv/bin/python -m gen_invsqrt.replay.cut [--kmb build/sub/P28/pf/invsqrt.kmb]
        [--bounds build/gen/recon/synthesis/chain_stages.json]

Boundaries: the 17 P28 stage starts from chain_stages.json (`bounds.p28`, 1-based kmx line numbers, last = EOF+1).
A boundary that falls inside a PUSH_CONDITION block is snapped back to the block's PUSH line, so every
block starts at condition depth 0 (needed for the boundary-state test).  Snaps are recorded in the manifest.

Provenance: the circuit is maoxin123's public acc7b9c8 (qcc-28-23 v6, Apache-2.0), itself derived from
Syed Asad Ali's v12 builder and ahoirg's K6 fork (Apache-2.0), plus our own final-tail port (P28 kmx lines
20524-20575, inside norm_inv; tools/evo/inv_tail_merge.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .. import ROOT
from ..kmx import read_lines, cond_depth, sha256
from ..stages import STAGES

HERE = Path(__file__).resolve().parent
OUT = HERE / 'p28'

PROVENANCE = [
    '# gen_invsqrt replay block (data, not code).',
    '# Source: P28 invsqrt.kmb sha256 {src_sha}',
    '#   = maoxin123 public acc7b9c8 (Kaggle dataset qcc-28-23 v6, Apache-2.0; lineage Syed Asad Ali v12',
    '#     -> ahoirg K6 fork -> maoxin123 a4d46b17/f2cdab0b/...; all Apache-2.0, see LICENSE here)',
    '#   + own final-tail port (P28 kmx lines 20524-20575, norm_inv stage).',
    '# Modified by cutting into stage blocks (gen_invsqrt/replay/cut.py). Licensed under Apache-2.0.',
    '# stage {stage}  source kmx lines [{lo}, {hi})  ops {n}',
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--kmb', default=str(ROOT / 'build/sub/P28/pf/invsqrt.kmb'))
    ap.add_argument('--bounds', default=str(ROOT / 'build/gen/recon/synthesis/chain_stages.json'))
    a = ap.parse_args(argv)
    lines = read_lines(a.kmb)
    src_sha = sha256(a.kmb)
    b = json.load(open(a.bounds))['bounds']['p28']  # 18 numbers: 17 stage starts + end
    assert len(b) == 18 and b[-1] == len(lines) + 1, (len(b), b[-1], len(lines))
    depth = cond_depth(lines)
    starts, snaps = [1], []  # prelude starts at line 1
    for x in b[:-1]:
        y = x
        while depth[y - 1] != 0:  # depth before 1-based line y
            y -= 1
        if y != x:
            snaps.append({'from': x, 'to': y})
        starts.append(y)
    starts.append(b[-1])
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob('[0-9][0-9]_*.txt'):
        f.unlink()
    man = {'source_kmb': str(Path(a.kmb).resolve().relative_to(ROOT)), 'source_sha256': src_sha,
           'source_lines': len(lines), 'bounds_file': str(Path(a.bounds).resolve().relative_to(ROOT)),
           'snaps': snaps, 'license': 'Apache-2.0 (see LICENSE, NOTICE)', 'blocks': []}
    for i, (stage, mod) in enumerate(STAGES):
        lo, hi = starts[i], starts[i + 1]
        body = lines[lo - 1:hi - 1]
        hdr = [h.format(src_sha=src_sha, stage=stage, lo=lo, hi=hi, n=len(body)) for h in PROVENANCE]
        fn = f'{i:02d}_{mod}.txt'
        (OUT / fn).write_text('\n'.join(hdr + body) + '\n')
        man['blocks'].append({'stage': stage, 'file': fn, 'lines': [lo, hi], 'ops': len(body),
                              'sha256': hashlib.sha256(('\n'.join(body) + '\n').encode()).hexdigest()})
    (OUT / 'MANIFEST.json').write_text(json.dumps(man, indent=1) + '\n')
    print(f'cut {len(lines)} lines into {len(STAGES)} blocks; snaps {snaps}')


if __name__ == '__main__':
    main()
