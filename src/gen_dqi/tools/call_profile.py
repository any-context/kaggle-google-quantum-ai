"""Toffoli profile of a DQI kmb by emitting function (own code).

Input: a build made with the own layer tools/mliston_prof_hook.py (INFO_TAG '>ID' / '<ID' around generator function
calls, '@enter:/@exit:' stage tags) and the prof_names.json it wrote.

    cd src && ../.venv/bin/python -m gen_dqi.tools.call_profile X.kmb prof_names.json --json out.json [--top 60]

Output (static Toffoli-like counts; "uncond" = outside every PUSH_CONDITION):
  regions   the file cut at the stage tags, in order (pre, key_fwd.a, extract_fwd, key_fwd.b, mid_fwd, scan, ...)
  per function and region: tagged calls, all calls (from prof_names.json), inclusive / exclusive Toffolis of the
  tagged calls. A call that was not tagged (limit per function and region) is charged to its nearest tagged caller,
  so "exclusive" of a caller includes its untagged callees: read it together with tagged/all.
  tree      per region, the call tree with identical children merged (count x inclusive), to --depth levels.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np

from .. import kmb as K


def load(path, names_path):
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
    meta = json.load(open(names_path))
    return k, tagpos.tolist(), tags, ctof, ctof0, meta


class Node:
    __slots__ = ('fid', 'n', 'incl', 'incl0', 'kids')

    def __init__(self, fid):
        self.fid, self.n, self.incl, self.incl0, self.kids = fid, 0, 0, 0, {}


def profile(path, names_path):
    k, tagpos, tags, ctof, ctof0, meta = load(path, names_path)
    names = meta['names']
    # regions from the stage tags
    cuts = [(0, 'pre')]
    open_ = []
    for p, t in zip(tagpos, tags):
        if t.startswith('@enter:'):
            open_.append(t[7:])
            cuts.append((p, '/'.join(open_)))
        elif t.startswith('@exit:'):
            open_.pop()
            cuts.append((p, '/'.join(open_) + '+' if open_ else 'after:' + t[6:]))
    cuts.append((len(k.ops), 'END'))
    regions = []
    for (a, nm), (b_, _) in zip(cuts, cuts[1:]):
        regions.append(dict(name=nm, start=a, end=b_, tof=int(ctof[b_] - ctof[a]), tof_uncond=int(ctof0[b_] - ctof0[a])))
    rstart = np.array([r['start'] for r in regions])

    def region_of(p):
        return int(np.searchsorted(rstart, p, side='right') - 1)

    flat = defaultdict(lambda: [0, 0, 0, 0, 1 << 60, 0])   # (region, fid) -> n, incl, incl0, excl, min, max
    hist = defaultdict(lambda: defaultdict(int))             # (region, fid) -> {inclusive Toffolis of a call: calls}
    roots = [Node(-1) for _ in regions]
    stack = []          # [fid, start, child_incl, node]
    for p, t in zip(tagpos, tags):
        c = t[0]
        if c == '>':
            fid = int(t[1:])
            r = region_of(p)
            parent = stack[-1][3] if stack and stack[-1][4] == r else roots[r]
            node = parent.kids.get(fid)
            if node is None:
                node = parent.kids[fid] = Node(fid)
            stack.append([fid, p, 0, node, r])
        elif c == '<':
            fid, s, kid, node, r = stack.pop()
            assert fid == int(t[1:]), (fid, t)
            incl = int(ctof[p] - ctof[s])
            incl0 = int(ctof0[p] - ctof0[s])
            node.n += 1
            node.incl += incl
            node.incl0 += incl0
            f = flat[(r, fid)]
            f[0] += 1
            f[1] += incl
            f[2] += incl0
            f[3] += incl - kid
            f[4] = min(f[4], incl)
            f[5] = max(f[5], incl)
            hist[(r, fid)][incl] += 1
            if stack:
                stack[-1][2] += incl
    assert not stack, len(stack)
    # epoch -> region: the hook's epoch counter advances at every stage tag, i.e. epoch e = region e
    total = defaultdict(int)
    for i, e, n in meta['total']:
        total[(e, i)] += n
    rows = []
    for (r, fid), (n, incl, incl0, excl, mn, mx) in flat.items():
        rows.append(dict(region=regions[r]['name'], r=r, fn=names[fid], tagged=n, calls=total.get((r, fid), n),
                         incl=incl, incl_uncond=incl0, excl=excl, min=mn, max=mx,
                         hist=sorted(hist[(r, fid)].items()) if len(hist[(r, fid)]) <= 40 else None))
    rows.sort(key=lambda x: (x['r'], -x['excl']))

    def tree(node, depth):
        out = []
        for kid in sorted(node.kids.values(), key=lambda x: -x.incl):
            if kid.incl == 0 and depth > 0:
                continue
            out.append(dict(fn=names[kid.fid], n=kid.n, incl=kid.incl, incl_uncond=kid.incl0,
                            kids=tree(kid, depth + 1)))
        return out
    return dict(path=path, static=int(ctof[-1]), static_uncond=int(ctof0[-1]), num_qubits=k.num_qubits,
                ops=len(k.ops), ntags=len(tags), limit=meta['limit'], regions=regions, functions=rows,
                trees=[dict(region=r['name'], tof=r['tof'], kids=tree(roots[i], 0)) for i, r in enumerate(regions)])


def print_tree(kids, depth, maxdepth, minshare, total, out):
    for kd in kids:
        if depth >= maxdepth or kd['incl'] < minshare * max(total, 1):
            continue
        per = kd['incl'] / kd['n'] if kd['n'] else 0
        out.append(f"{'  ' * depth}{kd['incl']:>8d}  x{kd['n']:<5d} ~{per:9.1f}  {kd['fn']}")
        print_tree(kd['kids'], depth + 1, maxdepth, minshare, total, out)


def main(argv):
    opt = dict(json=None, top=40, depth=6, minshare=0.004)
    args = []
    i = 0
    while i < len(argv):
        if argv[i] in ('--json', '--top', '--depth', '--minshare'):
            key = argv[i][2:]
            opt[key] = argv[i + 1] if key == 'json' else float(argv[i + 1])
            i += 2
        else:
            args.append(argv[i])
            i += 1
    res = profile(args[0], args[1])
    print(f"{res['path']}: Q {res['num_qubits']} static {res['static']} (uncond {res['static_uncond']}) "
          f"ops {res['ops']} tags {res['ntags']} limit {res['limit']}")
    for r, tr in zip(res['regions'], res['trees']):
        print(f"\n== region {r['name']}: ops {r['start']}..{r['end']} Toffoli {r['tof']} (uncond {r['tof_uncond']})")
        out = []
        print_tree(tr['kids'], 0, int(opt['depth']), opt['minshare'], r['tof'], out)
        print('\n'.join(out))
    print('\n== functions by exclusive Toffolis (all regions; excl includes untagged callees)')
    agg = defaultdict(lambda: [0, 0, 0, 0])
    for f in res['functions']:
        a = agg[f['fn']]
        a[0] += f['tagged']; a[1] += f['calls']; a[2] += f['incl']; a[3] += f['excl']
    for fn, (n, calls, incl, excl) in sorted(agg.items(), key=lambda x: -x[1][3])[:int(opt['top'])]:
        print(f"{excl:>8d} excl {incl:>8d} incl  tagged {n:>6d} / calls {calls:>8d}  {fn}")
    if opt['json']:
        json.dump(res, open(opt['json'], 'w'))


if __name__ == '__main__':
    main(sys.argv[1:])
