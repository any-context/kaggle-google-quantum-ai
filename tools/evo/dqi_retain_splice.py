#!/usr/bin/env python3
"""usage: splice3.py in.kmx events.txt out.kmx firstbit
events: line kind a b t f   (kind start|mid|end; several per line allowed, 'end' before 'start')
start: CCX a b t -> CCX a b f ; CX f t
mid:   CCX a b t -> CX f t
end:   CCX a b t -> CX f t ; HMR f bN ; CZ a b if bN
"""
import sys, collections
inp, ev, outp, nb = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
E = collections.defaultdict(list)
for l in open(ev):
    t = l.split(); E[int(t[0])].append(t[1:])
order = {'end': 0, 'mid': 1, 'start': 2}
cnt = collections.Counter()
with open(inp) as fi, open(outp, 'w') as fo:
    for ln, l in enumerate(fi, 1):
        if ln not in E:
            fo.write(l); continue
        evs = sorted(E[ln], key=lambda e: order[e[0]])
        a, b, t = evs[0][1], evs[0][2], evs[0][3]
        assert l.split() == ['CCX', a, b, t], (ln, l, evs)
        assert all((e[1], e[2], e[3]) == (a, b, t) for e in evs)
        kinds = [e[0] for e in evs]
        assert kinds in (['start'], ['mid'], ['end'], ['end', 'start']), (ln, kinds)
        for e in evs:
            k, f = e[0], e[4]; cnt[k] += 1
            if k == 'start': fo.write(f'CCX {a} {b} {f}\nCX {f} {t}\n')
            elif k == 'mid': fo.write(f'CX {f} {t}\n')
            else: fo.write(f'CX {f} {t}\nHMR {f} b{nb}\nCZ {a} {b} if b{nb}\n'); nb += 1
print('spliced', dict(cnt), 'next bit', nb, 'toffoli saved', cnt['mid'] + cnt['end'])
