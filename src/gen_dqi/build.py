"""One-command DQI build.

    cd src && ../.venv/bin/python -m gen_dqi.build --out X.kmb [--base tb901] [--source ticket|chain]
        [--pass measure_first ...] [--no-pass] [--reroll LABEL | --no-reroll] [--report X.json]
    ../.venv/bin/python -m gen_dqi.build --inventory        # the ThemBones chain's inputs, present / missing
    ../.venv/bin/python -m gen_dqi.build --base syed --out X.kmb [--work DIR] [--stage raw|retained]
        [--pass leaf19 --pass measure_first ...]          # prize-eligible route: everything built from source

--base     tb901: ThemBones DQI Q901 (base_tb901). --source ticket (default): file A from the published ticket by
           our own strip (2c043a9a); --source chain: the team's generator chain (blocked: machine-only inputs, see
           --inventory).
--pass     own passes on file A, in order (default: measure_first = P30's rewrite).
--reroll   re-roll label appended last as INFO_TAG 'reroll:<label>' (default r46zd20Aa = the gift ticket; with the
           default pass this reproduces P30's dqi 52ba9691 byte for byte). --no-reroll writes file A + passes.
--base     mliston: mliston's 32.30740 DQI compiler (Syed v12 source + their extensions) built from the vendored kit
           in a bwrap sandbox (base_mliston -> 3c03fa53, Q889), then our passes (default leaf19, measure_first). No re-roll.
           --layer FILE --name NAME: own layers = our generator code exec'd inside the kit's builder script at
           the start of the production branch (stage emitters replaced or wrapped there); the result is not
           checked against 3c03fa53.
--base     syed: Syed Asad Ali v12 DQI built from source (base_syed: Syed build.sh -> 7cbe8ecf, then ThemBones
           exact retained products -> d19eebb3), then our passes (default leaf19, measure_first). No re-roll.
Output: binary kmb (own writer, same bytes as kickmix's format v2). Prints sha256 / md5 and static counts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'gen_dqi'

from . import base_mliston, base_syed, base_tb901, kmb as K, ticket as T  # noqa: E402
from .passes import PASSES  # noqa: E402

P30_DQI = dict(sha256='52ba96918ad30d74024d8c11ca948e9d63c9ec764787de6c1c3fdfa12a13d595',
               md5='368919113f6c8319e22e4f734ab81279')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out')
    ap.add_argument('--base', default='tb901', choices=['tb901', 'syed', 'mliston'])
    ap.add_argument('--work', default=str(base_syed.REPO / 'build/gen/gen-dqi-syed/stages'))
    ap.add_argument('--stage', default='retained', choices=['raw', 'retained'])
    ap.add_argument('--source', default='ticket', choices=['ticket', 'chain'])
    ap.add_argument('--ticket', default=str(base_tb901.TICKET))
    ap.add_argument('--pass', dest='passes', action='append', choices=sorted(PASSES))
    ap.add_argument('--no-pass', action='store_true')
    ap.add_argument('--reroll', default=base_tb901.TICKET_LABEL)
    ap.add_argument('--no-reroll', action='store_true')
    ap.add_argument('--report')
    ap.add_argument('--no-sandbox', action='store_true', help='mliston: run the kit without bubblewrap')
    ap.add_argument('--layer', dest='layers', action='append', default=[],
                    help='mliston: own layer file exec\'d in the generator (repeatable, in order); needs --name')
    ap.add_argument('--name', help='mliston: name of the build with own layers (work dir mliston_<name>)')
    ap.add_argument('--inventory', action='store_true')
    a = ap.parse_args(argv)
    if a.inventory:
        inv = base_tb901.chain_inventory()
        for r in inv['rows']:
            print(f"{'ok ' if r['present'] else ('MISSING' if r['blocker'] else 'local')} {r['name']}: {r['note']}\n"
                  f"        read by {r['read_by']}")
        print('chain runnable:', inv['runnable'], 'blockers:', len(inv['blockers']))
        return 0 if inv['runnable'] else 3
    if not a.out:
        ap.error('--out is required')
    t0 = time.time()
    if a.base == 'mliston':
        work = Path(a.work) if a.work != ap.get_default('work') else base_syed.REPO / 'build/gen/gen-dqi-mliston/work'
        src = base_mliston.build(work, sandbox=not a.no_sandbox, layers=a.layers, name=a.name)
        k = K.read(str(src))
        info = dict(base='mliston', source=str(src), source_sha256=base_mliston.sha256(src), layers=a.layers)
        default_passes = ['leaf19', 'measure_first']
        a.no_reroll = True if a.reroll == base_tb901.TICKET_LABEL else a.no_reroll
    elif a.base == 'syed':
        src = base_syed.build(Path(a.work), stage=a.stage)
        k = K.read(str(src))
        info = dict(base='syed', stage=a.stage, source=str(src), source_sha256=base_syed.sha256(src))
        default_passes = ['leaf19', 'measure_first']
        a.no_reroll = True if a.reroll == base_tb901.TICKET_LABEL else a.no_reroll
    else:
        k, info = base_tb901.build(source=a.source, ticket_path=a.ticket)
        default_passes = ['measure_first']
    info['steps'] = []
    passes = [] if a.no_pass else (a.passes or default_passes)
    for name in passes:
        t1 = time.time()
        before = k.static_counts()
        k, pinfo = PASSES[name](k)
        after = k.static_counts()
        info['steps'].append(dict(name=name, info=pinfo, before=before, after=after, seconds=round(time.time() - t1, 1)))
        print(f'{name}: Toffoli-like {before["toffoli_like"]} -> {after["toffoli_like"]} '
              f'({after["toffoli_like"] - before["toffoli_like"]:+d}), ops {after["ops"]}')
    if not a.no_reroll:
        k = T.append(k, a.reroll)
        info['reroll'] = a.reroll
    hashes = K.write(k, a.out)
    info.update(out=a.out, **hashes, static=k.static_counts(), seconds=round(time.time() - t0, 1))
    tag = ''
    if a.base == 'tb901' and not a.no_reroll and a.reroll == base_tb901.TICKET_LABEL and passes == ['measure_first']:
        tag = '  == P30 dqi 52ba9691' if hashes == P30_DQI else '  != P30 dqi (expected 52ba9691)'
    print(f'wrote {a.out}: sha256 {hashes["sha256"]} md5 {hashes["md5"]}{tag}  ({info["seconds"]} s)')
    print('static', info['static'])
    if a.report:
        Path(a.report).write_text(json.dumps(info, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
