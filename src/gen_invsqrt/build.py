"""One-command invsqrt build.

    cd src && ../.venv/bin/python -m gen_invsqrt.build --out X.kmb [--stage NAME=gen|replay ...] [--base p28|k6]
        [--pass NAME[:stage,stage]] [--kmx X.kmx] [--report X.json]
    ../.venv/bin/python -m gen_invsqrt.build --out X.kmb --base tb39 [--params P.json] [--set KEY=JSON ...] [--keep DIR]

--stage   per-stage emission mode; NAME may be `all`.  Later flags override earlier ones
          (`--stage all=replay --stage root=gen`).  Default per stage: `gen` if the stage module has
          GENERATED = True, else `replay`.
--base    p28 (default): stage-wise assembly on the 44Q P28 layout.
          k6: the 46Q ahoirg K6 circuit from base_k6.build_k6 (WP1, Syed v12 + ahoirg fork); no stage modes.
          tb39: the 39Q ThemBones circuit (c639a045) from base_tb39.build_tb39 (vendored ThemBones generator);
          knobs via --params (JSON file) and --set KEY=JSON (dotted keys go into nested dicts, e.g.
          --set env.FCGEN='"7,3,0"' --set cfg.cap=40); see base_tb39.DEFAULT_PARAMS / DEFAULT_ENV.
          --own-width-step [JSON]: TB emit, then our own width step (passes/width_step.py) instead of TB's.
          dziy155: Diana / Quantum 2026 v155 (b4ba2126, 62,993.55) = tb39 with her m9 device + her affine carry
          and dial rewrites (base_dziy155.build_dziy155; vendored data in build/gen/vendor/dziy_isr155).
--pass    run a registered pass (gen_invsqrt.passes) on the listed stages (stage scope) or the whole circuit.
The output is always written as binary kmb through kickmix.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ''):  # allow `python src/gen_invsqrt/build.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = 'gen_invsqrt'

from . import replay, passes
from .kmx import write_kmb, write_kmx
from .layout import Layout, Params
from .stages import STAGE_NAMES, module, resolve

P28_SHA = '5d8260a24cc7056cec2ba9b9e20830609faa107ef69d0c347ea815db228e5910'


@dataclass
class Ctx:
    layout: Layout
    replay_base: str = 'p28'
    stage: str | None = None
    log: list = field(default_factory=list)


def parse_modes(specs: list[str]) -> dict[str, str]:
    modes = {s: ('gen' if getattr(module(s), 'GENERATED', False) else 'replay') for s in STAGE_NAMES}
    for spec in specs or []:
        name, _, mode = spec.partition('=')
        if mode not in ('gen', 'replay'):
            raise SystemExit(f'--stage {spec}: mode must be gen or replay')
        targets = STAGE_NAMES if name == 'all' else [resolve(name)]
        for t in targets:
            modes[t] = mode
    return modes


def parse_passes(specs: list[str]):
    out = []
    for spec in specs or []:
        name, _, st = spec.partition(':')
        p = passes.get(name)
        stages = [resolve(s) for s in st.split(',')] if st else None
        out.append((p, stages))
    return out


def assemble(modes: dict[str, str], ctx: Ctx, pass_list=()) -> tuple[list[str], list[dict]]:
    lines, info = [], []
    for s in STAGE_NAMES:
        ctx.stage = s
        blk = module(s).generate(ctx) if modes[s] == 'gen' else replay.block(s, ctx.replay_base)
        for p, stages in pass_list:
            if p.scope == 'stage' and (stages is None or s in stages):
                blk = p.fn(blk, ctx)
        info.append({'stage': s, 'mode': modes[s], 'generated': bool(getattr(module(s), 'GENERATED', False)),
                     'start': len(lines) + 1, 'ops': len(blk)})
        lines.extend(blk)
    ctx.stage = None
    for p, _ in pass_list:
        if p.scope == 'circuit':
            lines = p.fn(lines, ctx)
    return lines, info


def build_k6(out: Path) -> str:
    try:
        from .base_k6 import build_k6 as _k6  # written by WP1
    except ImportError as e:
        raise SystemExit(f'--base k6 needs gen_invsqrt/base_k6.py (WP1): {e}')
    r = _k6(out)
    if isinstance(r, list):  # kmx lines
        return write_kmb(r, out)
    from .kmx import sha256
    return sha256(out)


def build_tb39(out: Path, params: dict, keep=None) -> dict:
    from .base_tb39 import build_tb39 as _tb
    return _tb(out, keep=keep, params=params)


def parse_sets(specs, params: dict) -> dict:
    for spec in specs or []:
        k, _, v = spec.partition('=')
        try:
            val = json.loads(v)
        except json.JSONDecodeError:
            val = v
        d = params
        ks = k.split('.')
        for kk in ks[:-1]:
            d = d.setdefault(kk, {})
        d[ks[-1]] = val
    return params


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stage', action='append', default=[])
    ap.add_argument('--base', choices=('p28', 'k6', 'tb39', 'dziy155'), default='p28')
    ap.add_argument('--params', help='tb39: JSON file of build_tb39 params')
    ap.add_argument('--set', dest='sets', action='append', default=[], help='tb39: KEY=JSON param override')
    ap.add_argument('--keep', help='tb39: keep the work root here')
    ap.add_argument('--lend29', action='store_true',
                    help='dziy155: build the base with the LEND29 source edits (Almond Labs idea, mliston x0g8)')
    ap.add_argument('--own', action='store_true',
                    help='dziy155: own m9 device (data/dziy155_m9dev.json) and own LP angles instead of her stored data')
    ap.add_argument('--own-squeeze', nargs='?', const='{}', default=None, metavar='JSON',
                    help='tb39: disable ThemBones\' service squeeze, run ours (passes/squeeze.py) after the post-chain')
    ap.add_argument('--own-width-step', nargs='?', const='{}', default=None, metavar='JSON',
                    help='tb39: replace ThemBones\' width step (early HMR, X pairs, relabel) by our passes '
                         '(gen_invsqrt/passes/width_step.py); optional JSON opts, e.g. \'{"early": "all"}\'')
    ap.add_argument('--pass', dest='passes', action='append', default=[])
    ap.add_argument('--kmx', help='also write the kmx text here')
    ap.add_argument('--report', help='write a JSON build report here')
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.base == 'tb39':
        if a.stage:
            raise SystemExit('--stage is only supported with --base p28')
        params = json.loads(Path(a.params).read_text()) if a.params else {}
        if a.own_squeeze is not None:
            params['own_squeeze'] = json.loads(a.own_squeeze) or True
        if a.own_width_step is not None:
            params['own_width_step'] = json.loads(a.own_width_step) or True
        r = build_tb39(out, parse_sets(a.sets, params), keep=a.keep)
        print(f"tb39 -> {out} sha256 {r['sha256']}" + ('  (== ThemBones c639a045)' if r['identical'] else '')
              + f"  wires {r['wires']} carry {r['carry']} proof {r.get('proof_pass')}")
        if a.report:
            Path(a.report).write_text(json.dumps(r, indent=1, default=str) + '\n')
        return
    if a.base == 'dziy155':
        from .base_dziy155 import build_dziy155
        params = json.loads(Path(a.params).read_text()) if a.params else {}
        r = build_dziy155(out, keep=a.keep, params=parse_sets(a.sets, params), lend29=a.lend29, own=a.own)
        print(f"dziy155{'+lend29' if a.lend29 else ''}{'+own' if a.own else ''} -> {out} sha256 {r['sha256']}"
              + ('  (== Diana v155 b4ba2126)' if r['identical'] else ''))
        if a.report:
            Path(a.report).write_text(json.dumps(r, indent=1, default=str) + '\n')
        return
    if a.base == 'k6':
        if a.stage:
            raise SystemExit('--stage is only supported with --base p28')
        sha = build_k6(out)
        print(f'k6 -> {out} sha256 {sha}')
        return
    ctx = Ctx(layout=Layout(Params()))
    modes = parse_modes(a.stage)
    lines, info = assemble(modes, ctx, parse_passes(a.passes))
    sha = write_kmb(lines, out)
    if a.kmx:
        write_kmx(lines, a.kmx)
    n_rep = sum(1 for i in info if i['mode'] == 'replay' or not i['generated'])
    print(f'wrote {out}  lines {len(lines)}  sha256 {sha}' + ('  (== P28)' if sha == P28_SHA else ''))
    print(f'stages: {len(info)}; replay-equivalent (replay mode or GENERATED=False): {n_rep}')
    if a.report:
        Path(a.report).write_text(json.dumps({'out': str(out), 'sha256': sha, 'identical_to_p28': sha == P28_SHA,
                                              'stages': info}, indent=1) + '\n')


if __name__ == '__main__':
    main()
