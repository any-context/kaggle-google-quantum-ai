"""Joint bilinear kernels for the own DQI generator (own code).

K(m, k): all m * k products s_i * v_j of m field words s_i with k field words v_j, as ONE list of rank-one terms
(left mask over the m words, right mask over the k words, output mask over the m * k target words). Fewer terms than
m * k separate products: for GF(2^12) (42 terms a product) K(2, 2) = 154, K(2, 3) = 224, K(2, 4) = 308.
(The existence of these ranks was published by team ThemBones, Apache-2.0; the decompositions here are found by our
own search flip.c and are checked against the field multiplication.)

Construction: F = GF(2^12) = GF(8)[theta] / (quartic). A product in F = product of two cubics over GF(8), i.e. 7
pointwise GF(8) products (evaluation at the 7 points 0..6 of GF(8)) + interpolation, all linear over GF(2). The joint
kernel is the same with the GF(8)-level tensor "m scalars times k words" in place of each pointwise product; that
small tensor (6 x 3k x 6k bits for m = 2) is searched by the flip-graph walk.

    cd src && ../.venv/bin/python -m gen_dqi.own.joint_kernels search 2 3 --seeds 8 --steps 200000000
    cd src && ../.venv/bin/python -m gen_dqi.own.joint_kernels check
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
KDIR = HERE / 'kernels'
F_MOD = 0x1053            # kickmix GF(2^12): x^12 + x^6 + x^4 + x + 1
G_MOD = 0b1011            # GF(8): z^3 + z + 1
KNOWN = {(2, 2): 22, (2, 3): 32, (2, 4): 44}     # published ranks of the GF(8)-level tensors (ThemBones)


def gmul(a, b, n, mod):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a >> n:
            a ^= mod
    return r


def fmul(a, b):
    return gmul(a, b, 12, F_MOD)


def g8(a, b):
    return gmul(a, b, 3, G_MOD)


def par(x):
    return bin(x).count('1') & 1


@lru_cache(None)
def g8_terms():
    """6 rank-one terms of the GF(8) product (Karatsuba on 3 coefficients, then reduction)."""
    def red(e):                      # z^e as a GF(8) element
        v = 1
        for _ in range(e):
            v = g8(v, 2)
        return v
    out = {}
    for i in range(3):               # P_i = x_i y_i contributes to c_2i and to every c_(i+j)
        out[(1 << i, 1 << i)] = red(2 * i)
    for i in range(3):
        for j in range(i + 1, 3):    # Q_ij = (x_i + x_j)(y_i + y_j) = P_i + P_j + cross -> c_(i+j)
            m = (1 << i) | (1 << j)
            out[(m, m)] = red(i + j)
            out[(1 << i, 1 << i)] ^= red(i + j)
            out[(1 << j, 1 << j)] ^= red(i + j)
    terms = [(a, b, c) for (a, b), c in out.items()]
    for x in range(8):
        for y in range(8):
            acc = 0
            for a, b, c in terms:
                if par(a & x) and par(b & y):
                    acc ^= c
            assert acc == g8(x, y)
    return tuple(terms)


def small_naive(m, k):
    """GF(8)-level tensor of K(m, k): left 3m bits, right 3k bits, output 3mk bits (block i * k + j)."""
    return [(a << 3 * i, b << 3 * j, c << 3 * (i * k + j)) for i in range(m) for j in range(k) for a, b, c in g8_terms()]


def small_value(m, k, left, right):
    out = 0
    for i in range(m):
        for j in range(k):
            out |= g8((left >> 3 * i) & 7, (right >> 3 * j) & 7) << 3 * (i * k + j)
    return out


def check_small(m, k, terms):
    for i in range(3 * m):
        for j in range(3 * k):
            acc = 0
            for a, b, c in terms:
                if (a >> i) & 1 and (b >> j) & 1:
                    acc ^= c
            if acc != small_value(m, k, 1 << i, 1 << j):
                return False
    return all(a and b and c for a, b, c in terms)


def search(m, k, seeds=4, steps=50_000_000, plus_after=200_000, flip_bin=None, log=print):
    target = KNOWN.get((m, k), 6 * m * k - 1)
    flip_bin = flip_bin or build_flip()
    best = None
    with tempfile.TemporaryDirectory() as td:
        start = Path(td) / 'start.txt'
        nv = small_naive(m, k)
        start.write_text(f'{len(nv)}\n' + ''.join(f'{a} {b} {c}\n' for a, b, c in nv))
        for seed in range(1, seeds + 1):
            out = Path(td) / f'out{seed}.txt'
            subprocess.run([flip_bin, str(start), str(out), str(seed), str(steps), str(target), str(plus_after)],
                           check=True, capture_output=True)
            L = out.read_text().split()
            r = int(L[0])
            terms = [tuple(int(x) for x in L[1 + 3 * t:4 + 3 * t]) for t in range(r)]
            assert check_small(m, k, terms), 'search result is not the tensor'
            log(f'K({m},{k}) GF(8) level: seed {seed}: rank {r} (naive {len(nv)}, target {target})')
            if best is None or r < len(best):
                best = terms
            if r <= target:
                break
    KDIR.mkdir(exist_ok=True)
    cur = load_small(m, k)
    if cur is None or len(best) < len(cur):
        (KDIR / f'g8_k{m}_{k}.json').write_text(json.dumps(dict(m=m, k=k, rank=len(best), terms=best,
                                                               found_by='flip.c', steps=steps)))
    return best


def load_small(m, k):
    p = KDIR / f'g8_k{m}_{k}.json'
    if not p.exists():
        return None
    t = [tuple(x) for x in json.loads(p.read_text())['terms']]
    assert check_small(m, k, t)
    return t


def build_flip():
    out = Path(tempfile.gettempdir()) / 'gen_dqi_flip'
    subprocess.run(['gcc', '-O2', '-o', str(out), str(HERE / 'flip.c')], check=True)
    return str(out)


# ---- F level -----------------------------------------------------------------------------------------------------
@lru_cache(None)
def tower():
    """beta: a root of z^3 + z + 1 in F (GF(8) inside F); theta with F = GF(8)[theta], basis theta^i beta^b.
    Returns (embed table of GF(8) in F, theta, rows of the map F bits -> tower bits)."""
    beta = next(v for v in range(2, 4096) if fmul(fmul(v, v), v) ^ v ^ 1 == 0)
    emb = [0] * 8
    for v in range(8):
        e, p = 0, 1
        for bit in range(3):
            if v >> bit & 1:
                e ^= p
            p = fmul(p, beta)
        emb[v] = e
    for theta in range(2, 4096):
        cols, p = [], 1
        for i in range(4):
            for bit in range(3):
                cols.append(fmul(p, emb[1 << bit]))
            p = fmul(p, theta)
        inv = invert_cols(cols)
        if inv is not None:
            return tuple(emb), theta, tuple(inv)
    raise AssertionError


def invert_cols(cols):
    """cols[j] = image of tower bit j (12-bit masks). Returns rows R with R[t] = mask over F bits giving tower bit t,
    or None if singular."""
    n = len(cols)
    aug = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]   # row i: F bit i
    for c in range(n):
        p = next((i for i in range(c, n) if aug[i] >> c & 1), None)
        if p is None:
            return None
        aug[c], aug[p] = aug[p], aug[c]
        for i in range(n):
            if i != c and aug[i] >> c & 1:
                aug[i] ^= aug[c]
    return [aug[t] >> n for t in range(n)]       # tower bit t = parity(R[t] & F value)


@lru_cache(None)
def points():
    """For each of the 7 points p of GF(8): (rows E[bit] over F bits giving bit of the cubic's value at p,
    F weight W_p such that product = sum_p W_p * embed(value_p))."""
    emb, theta, rows = tower()
    # evaluation of coefficient i (GF(8), tower bits 3i..3i+2) at point p: multiply by p^i (linear over GF(2))
    res = []
    pts = list(range(7))
    # interpolation: values at 7 points -> 7 coefficients of the degree-6 product (Vandermonde over GF(8))
    V = [[g8pow(p, e) for e in range(7)] for p in pts]
    Vi = g8_matinv(V)                              # coeff_e = sum_p Vi[e][p] * value_p
    thp = [1]
    for _ in range(6):
        thp.append(fmul(thp[-1], theta))
    for pi, p in enumerate(pts):
        E = [0, 0, 0]
        for i in range(4):
            mulp = g8pow(p, i)
            for bit in range(3):                   # tower bit 3i + bit contributes g8(mulp, 1 << bit)
                img = g8(mulp, 1 << bit)
                for ob in range(3):
                    if img >> ob & 1:
                        E[ob] ^= rows[3 * i + bit]
        W = 0
        for e in range(7):
            W ^= fmul(emb[Vi[e][pi]], thp[e])
        res.append((tuple(E), W))
    return tuple(res)


def g8pow(a, e):
    r = 1
    for _ in range(e):
        r = g8(r, a)
    return r


def g8_inv(a):
    return next(x for x in range(1, 8) if g8(a, x) == 1)


def g8_matinv(M):
    n = len(M)
    A = [list(r) + [int(i == j) for j in range(n)] for i, r in enumerate(M)]
    for c in range(n):
        p = next(i for i in range(c, n) if A[i][c])
        A[c], A[p] = A[p], A[c]
        iv = g8_inv(A[c][c])
        A[c] = [g8(iv, x) for x in A[c]]
        for i in range(n):
            if i != c and A[i][c]:
                f = A[i][c]
                A[i] = [x ^ g8(f, y) for x, y in zip(A[i], A[c])]
    return [r[n:] for r in A]


def lift(m, k, small):
    """F-level terms of K(m, k) from the GF(8)-level terms: (left mask over 12 m bits, right over 12 k, out over 12 m k)."""
    emb = tower()[0]
    terms = []
    for E, W in points():
        def comp(mask3):
            v = 0
            for bit in range(3):
                if mask3 >> bit & 1:
                    v ^= E[bit]
            return v
        for a, b, c in small:
            L = sum(comp((a >> 3 * i) & 7) << 12 * i for i in range(m))
            R = sum(comp((b >> 3 * j) & 7) << 12 * j for j in range(k))
            O = sum(fmul(W, emb[(c >> 3 * t) & 7]) << 12 * t for t in range(m * k))
            terms.append((L, R, O))
    return terms


def f_value(m, k, left, right):
    out = 0
    for i in range(m):
        for j in range(k):
            out |= fmul((left >> 12 * i) & 4095, (right >> 12 * j) & 4095) << 12 * (i * k + j)
    return out


def check_f(m, k, terms, nrand=3000, seed=1):
    def ev(x, y):
        acc = 0
        for a, b, c in terms:
            if par(a & x) and par(b & y):
                acc ^= c
        return acc
    for i in range(12 * m):
        for j in range(12 * k):
            if ev(1 << i, 1 << j) != f_value(m, k, 1 << i, 1 << j):
                return False
    rng = random.Random(seed)
    for _ in range(nrand):
        x, y = rng.getrandbits(12 * m), rng.getrandbits(12 * k)
        if ev(x, y) != f_value(m, k, x, y):
            return False
    return True


@lru_cache(None)
def kernel(m, k):
    """F-level K(m, k) terms (checked). m = k = 1 is the plain 42-term product."""
    small = list(g8_terms()) if (m, k) == (1, 1) else load_small(m, k)
    if small is None:
        raise FileNotFoundError(f'no kernel K({m},{k}); run: python -m gen_dqi.own.joint_kernels search {m} {k}')
    t = lift(m, k, small)
    assert check_f(m, k, t, nrand=200), f'K({m},{k}) is not the field products'
    return tuple(t)


def main(argv):
    if argv and argv[0] == 'search':
        m, k = int(argv[1]), int(argv[2])
        opt = dict(seeds=4, steps=50_000_000, plus_after=200_000)
        for i in range(3, len(argv), 2):
            opt[argv[i][2:].replace('-', '_')] = int(argv[i + 1])
        t = search(m, k, **opt)
        print(f'K({m},{k}): GF(8) rank {len(t)} -> F rank {7 * len(t)} (separate products {42 * m * k})')
    elif argv and argv[0] == 'check':
        assert check_f(1, 1, lift(1, 1, list(g8_terms())), nrand=5000)
        print('plain product: 42 terms OK')
        for p in sorted(KDIR.glob('g8_k*.json')):
            d = json.loads(p.read_text())
            t = lift(d['m'], d['k'], load_small(d['m'], d['k']))
            print(f"K({d['m']},{d['k']}): {len(t)} terms, field check {check_f(d['m'], d['k'], t)}")
    else:
        print(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
