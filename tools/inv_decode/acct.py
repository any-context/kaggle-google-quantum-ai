"""inv_decode.acct KMX OPS -- width accounting by GF(2) span intersections (own code). For each op: live wires, rank of
the wire span (+constant) and dim(span(W) & span(G)) - 1 for logical groups: k thresholds, Q8 = isqrt(n>>6) (7 bits),
low 6 bits of Q14 = isqrt(64 n), n, top 14 bits of 2^36/sqrt(n)."""
import sys
from math import isqrt
from span import Sampler, Basis

GROUPS = {
    'k': lambda S: [v for t in range(1, 11) for _, v in S.int_bits(lambda x, n, k, t=t: int(k >= t))],
    'Q8': lambda S: [v for _, v in S.int_bits(lambda x, n, k: isqrt(n >> 6), 7)],
    'Q14lo': lambda S: [v for _, v in S.int_bits(lambda x, n, k: isqrt(n << 6), 6)],
    'n': lambda S: [v for _, v in S.int_bits(lambda x, n, k: n, 20)],
    'Ytop': lambda S: [v for _, v in S.int_bits(lambda x, n, k: isqrt((1 << 72) // n) >> 11, 14)],
}

def main(kmx, pts):
    S = Sampler(kmx); G = {nm: f(S) for nm, f in GROUPS.items()}
    for p, vs in S.walk(pts):
        live = [v for v in vs if v]
        rw = len(Basis(live + [S.ALL]))
        parts = []
        for nm, g in G.items():
            inter = rw + len(Basis(g + [S.ALL])) - len(Basis(live + g + [S.ALL])) - 1
            parts.append(f'{nm}:{inter}/{len(Basis(g))}')
        print(f'op {p:6d} live {len(live):2d} rank {rw - 1:2d}  ' + ' '.join(parts))

if __name__ == '__main__':
    main(sys.argv[1], [int(x) for x in sys.argv[2].split(',')])
