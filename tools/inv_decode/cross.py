"""inv_decode.cross REF.kmx CUTS TGT.kmx STEP [OUT.json] -- for each REF cut (op list "a,b,c"), the live non-constant
wire values of REF; for every TGT checkpoint (every STEP ops) count how many lie in the GF(2) affine span of TGT's
wires. Prints the best TGT op per cut (own code). A full count means TGT holds the whole REF state up to an affine map."""
import json, sys
from span import Sampler, Basis

def main(ref, cuts, tgt, step, out=None):
    R = Sampler(ref); refv = {c: [v for v in vs if v not in (0, R.ALL)] for c, vs in R.walk(cuts)}
    T = Sampler(tgt)
    pts = list(range(0, len(T.ops) + 1, step))
    best = {c: (0, -1) for c in cuts}; rows = []
    for i, vs in T.walk(pts):
        B = Basis(vs + [T.ALL])
        line = [sum(B.contains(v) for v in refv[c]) for c in sorted(cuts)]
        for c, h in zip(sorted(cuts), line):
            if h > best[c][0]: best[c] = (h, i)
        rows.append((i, line))
    for c in sorted(cuts):
        print('ref cut', c, 'live', len(refv[c]), 'best (hits, tgt op)', best[c])
    if out:
        json.dump({'cuts': sorted(cuts), 'rows': rows}, open(out, 'w'))
    return best

if __name__ == '__main__':
    a = sys.argv
    main(a[1], [int(x) for x in a[2].strip('[]').split(',')], a[3], int(a[4]), a[5] if len(a) > 5 else None)
