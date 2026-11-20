"""Own width step for the TB39 base (replaces ThemBones' r63_inv_ghost_early + inv_i39_xpair + inv_i39_relabel).

    early HMR (passes/hmr_early) -> X-pair peephole (passes/xpair) -> relabel (passes/relabel)
    [-> squeeze / rt5 (passes/squeeze) at target width Q-1, optional]
then the full-domain 4-mode equivalence check against the emit (tests/equiv4).  Design credit: team ThemBones
(Apache-2.0); the code is ours.

DEFAULT_OPTS: early_wires 'q18,q19,q20,q21' and early 'first' reproduce TB's width step byte for byte on the TB39
emit; early 'all' moves every HMR of the named wires; early_wires None = every wire.
"""
from __future__ import annotations

from .hmr_early import hmr_early
from .relabel import relabel
from .xpair import xpair

DEFAULT_OPTS = {'early_wires': 'q18,q19,q20,q21', 'early': 'first', 'xpair': True, 'relabel': True,
                'squeeze': None, 'check': True}


def own_width_step(lines: list[str], opts: dict | None = None, log=print) -> tuple[list[str], dict]:
    o = dict(DEFAULT_OPTS)
    o.update(opts or {})
    info = {'opts': o}
    cur = lines
    if o['early']:
        ws = o['early_wires']
        ws = None if ws in (None, '', 'all') else [w for w in ws.split(',') if w]
        cur = hmr_early(cur, wires=ws, which=o['early'], log=log)
    if o['xpair']:
        cur = xpair(cur, log=log)
    if o['relabel']:
        ri = {}
        cur = relabel(cur, log=log, info=ri)
        info['relabel'] = ri
    if o['squeeze']:
        from .squeeze import squeeze
        si = {}
        cur = squeeze(cur, log=log, info=si, **(o['squeeze'] if isinstance(o['squeeze'], dict) else {}))
        info['squeeze'] = si
    if o['check']:
        from ..tests.equiv4 import equiv4
        msgs = []
        ok = equiv4(lines, cur, log=msgs.append)
        info['equiv4'] = msgs
        if not ok:
            raise RuntimeError('own width step: EQUIV4 FAIL\n' + '\n'.join(msgs))
        log('own width step: EQUIV4 PASS (4 HMR modes, all inputs)')
    return cur, info
