"""free_cells: exact don't-care cells of the dfthcsos word table and their use for cheaper Eq. 72 deltas.

Own code (2026-11-23). Everything is exact (GF(2) linear algebra and the closed form of the Givens decode).

Givens decode (SCORING_README "Submission files"): v = e_0, then for t, (p, c) in tree_edges rotate (v_p, v_c) by
theta_t = pi * w_t / 64. A child is zero before its own edge, so every component is a monomial

    v_n = prod_{e in path(n)} sin(theta_e) * prod_{e in C(n)} cos(theta_e),

with C(n) = the edges out of n and, for every ancestor m on the path, the edges out of m before the path leaves m
(`decode_monomials`, checked against the float decode in the tests).

* DEAD CELLS (`dead_cells`): if a factor of v_p is exactly zero when edge t = (p, c) is applied (an earlier word
  w in {0, 64} on the path of p, i.e. sin = 0, or w in {32, 96} on an edge out of an ancestor before the path,
  i.e. cos = 0), then theta_t multiplies only zeros: the decoded vector does not depend on w_t. Such a cell may
  hold ANY 7-bit value. (In float, sin(pi) and cos(pi/2) are 1e-16, so the metrics move by ~1e-16 at most;
  the official verifier is the judge.)
* SIGN GAUGE (`sign_gauge`, analysis only): w -> -w, 64 - w, 64 + w flip the sign of sin / cos of one edge; a
  choice over all 75 edges keeps u up to a global sign (the metrics only use u u^T) iff every v_n gets the same
  sign. That is a 75-dim GF(2) space per address; its bit-6-only part (w -> w + 64 jointly) is `bit6_gauge`.

Use for the Eq. 72 loaders (`solve_relations`): an XOR-oracle loader k compiles delta_k = batch_k ^ batch_(k-1)
as a function of the address. Its cost falls with the dimension of the MIXED output span (outputs that are not
low-only + high-only). A relation c (35-bit output functional) with c . delta_k(a) = alpha(h) + beta(l) on every
address removes one mixed output. Dead cells are unknowns of the table, so a set of wanted relations is a linear
system over GF(2) in (dead-cell bits, alpha, beta); `solve_relations` solves it exactly (one system per bit plane
group) and writes the values into the dead cells. Only dead cells change, so the decoded vectors (and every
metric) are unchanged.
"""
from __future__ import annotations

import numpy as np

try:
    from . import gf2
except ImportError:  # run as a script
    import gf2  # type: ignore

J, BROT = 5, 7
NH, NL = 77, 16


# ------------------------------------------------------------------------------------------- decode structure
def tree_structure(tree_edges):
    E = [tuple(int(x) for x in e) for e in np.asarray(tree_edges)]
    N = len(E) + 1
    path = {0: []}
    out = {n: [] for n in range(N)}
    for t, (p, c) in enumerate(E):
        path[c] = path[p] + [t]
        out[p].append(t)
    return E, N, path, out


def decode_monomials(tree_edges):
    """for every node n: (sin edges, cos edges) with v_n = prod sin * prod cos."""
    E, N, path, out = tree_structure(tree_edges)
    res = {}
    for n in range(N):
        nodes = [0] + [E[t][1] for t in path[n]]
        cos = []
        for i, m in enumerate(nodes):
            leave = path[n][i] if i < len(path[n]) else None
            cos += [t for t in out[m] if leave is None or t < leave]
        res[n] = (list(path[n]), cos)
    return res


def dead_cells(words, tree_edges) -> np.ndarray:
    """(A, 75) bool: cell (a, t) whose word does not change the decoded vector of row a."""
    E, N, _, _ = tree_structure(tree_edges)
    W = np.asarray(words, dtype=np.int64)
    A = W.shape[0]
    dead = np.zeros(W.shape, dtype=bool)
    zero = np.zeros((A, N), dtype=bool)      # node value exactly zero (as a monomial) so far
    for t, (p, c) in enumerate(E):
        dz = zero[:, p].copy()
        dead[:, t] = dz
        w = W[:, t] % 64
        zero[:, c] = dz | (w == 0)
        zero[:, p] = dz | (w == 32)
    return dead


def sign_gauge(tree_edges):
    """basis of the exact sign gauge: 150-bit vectors (bit e: sin flip of edge e, bit 75 + e: cos flip)."""
    mono = decode_monomials(tree_edges)
    n_e = len(mono) - 1
    rows = []
    for n in sorted(mono):
        s, c = mono[n]
        r = 0
        for t in s:
            r ^= 1 << t
        for t in c:
            r ^= 1 << (n_e + t)
        rows.append(r)
    return gf2.nullspace([r ^ rows[0] for r in rows[1:]], 2 * n_e)


def bit6_gauge(tree_edges):
    """basis of the w -> w + 64 part of the gauge (75-bit masks over edges)."""
    mono = decode_monomials(tree_edges)
    n_e = len(mono) - 1
    rows = []
    for n in sorted(mono):
        s, c = mono[n]
        r = 0
        for t in s + c:
            r ^= 1 << t
        rows.append(r)
    return gf2.nullspace([r ^ rows[0] for r in rows[1:]], n_e)


# ------------------------------------------------------------------------------------------- delta tables
def delta(words, k):
    W = np.asarray(words, dtype=np.int64)
    B = W[:, J * k:J * k + J]
    return B ^ W[:, J * k - J:J * k] if k else B.copy()


def _addr(A):
    a = np.arange(A)
    return a >> 4, a & 15


def separable_relations(words, k, free=None, support=None):
    """basis of {c : c . delta_k(a) = alpha(h) + beta(l) on every address a}; with `free` (A, 75 bool) the
    addresses where a word of c's support (`support`, list of words) is free in batch k or k-1 are dropped
    (an optimistic bound for what dead cells can reach). Returns 35-bit ints (bit 7 j + b = word j bit b)."""
    D = delta(words, k)
    A = D.shape[0]
    h, l = _addr(A)
    words_ = list(range(J)) if support is None else list(support)
    keep = np.ones(A, dtype=bool)
    if free is not None:
        fr = free[:, J * k:J * k + J].copy()
        if k:
            fr |= free[:, J * k - J:J * k]
        keep = ~np.any(fr[:, words_], axis=1)
    nb = 35
    rows = []
    for ai in np.nonzero(keep)[0]:
        r = 0
        for j in words_:
            v = int(D[ai, j])
            for b in range(BROT):
                if v >> b & 1:
                    r |= 1 << (7 * j + b)
        r |= 1 << (nb + int(h[ai]))
        r |= 1 << (nb + NH + int(l[ai]))
        rows.append(r)
    ns = gf2.nullspace(rows, nb + NH + NL)
    return gf2.span_basis([v & ((1 << nb) - 1) for v in ns if v & ((1 << nb) - 1)])


def mixed_dim(words, k, completion="span"):
    """dimension of the mixed output span of delta_k (row h = 76 completed as in `complete_row76`)."""
    D = delta(words, k)
    A = D.shape[0]
    h, l = _addr(A)
    v = np.zeros(A, dtype=object)
    for j in range(J):
        v = v + (D[:, j].astype(object) << (BROT * j))
    T = [[0] * NL for _ in range(NH)]
    for a in range(A):
        T[int(h[a])][int(l[a])] = int(v[a])
    complete_row76(T, A, mode=completion)
    vecs = []
    for o in range(35):
        m = 0
        for hh in range(NH):
            for ll in range(NL):
                bit = ((T[hh][ll] ^ T[hh][0] ^ T[0][ll] ^ T[0][0]) >> o) & 1
                m |= bit << (hh * NL + ll)
        vecs.append(m)
    return gf2.rank(vecs)


def complete_row76(T, A=1219, mode="span"):
    """fill the missing cells T[76][l], l >= A - 1216, in place. mode 'affine': affine in (l0, l1) (the old
    compiler rule); 'span': the mixed row of h = 76 is made a linear combination of the mixed rows h < 76 that
    matches the real cells, so it adds no dimension to any mixed span (falls back to 'affine')."""
    nreal = A - 16 * 76
    f0, f1, f2 = T[76][0], T[76][1], T[76][2]
    if mode == "span" and nreal == 3:
        # unknown lambda_h (h = 1..75): sum lambda_h M(h, l) = M(76, l) for l = 1, 2 (vectors of output bits)
        M = lambda hh, ll: T[hh][ll] ^ T[hh][0] ^ T[0][ll] ^ T[0][0]
        nbit = max(1, max(int(x) for row in T for x in row).bit_length())
        rows = []
        for ll in (1, 2):
            target = M(76, ll)
            for o in range(nbit):
                r = 0
                for hh in range(1, 76):
                    if M(hh, ll) >> o & 1:
                        r |= 1 << hh
                rows.append((r, target >> o & 1))
        sol = solve_affine(rows, 76)
        if sol is not None:
            for ll in range(3, NL):
                m = 0
                for hh in range(1, 76):
                    if sol >> hh & 1:
                        m ^= M(hh, ll)
                T[76][ll] = m ^ T[76][0] ^ T[0][ll] ^ T[0][0]
            return "span"
    for ll in range(nreal, NL):
        T[76][ll] = f0 ^ ((ll & 1) * (f1 ^ f0)) ^ (((ll >> 1) & 1) * (f2 ^ f0))
    return "affine"


def solve_affine(rows, n):
    """rows: (mask over n unknowns, rhs bit). Returns one solution (int, free unknowns = 0) or None."""
    piv = {}
    for r, b in rows:
        r = int(r)
        while r:
            p = r.bit_length() - 1
            if p not in piv:
                break
            pr, pb = piv[p]
            r ^= pr
            b ^= pb
        if r:
            piv[r.bit_length() - 1] = (r, b)
        elif b:
            return None
    x = 0
    for p in sorted(piv):     # back substitution, low pivots first (row with pivot p only has bits <= p)
        r, b = piv[p]
        rest = r & ~(1 << p)
        if gf2.parity(rest & x) ^ b:
            x |= 1 << p
    return x


# ------------------------------------------------------------------------------------------- relation solver
def solve_relations(words, free, targets, change_bits=(0, 1)):
    """Assign the free cells so that every (k, c) in `targets` holds: c . delta_k(a) separable on ALL addresses.

    words (A, 75) int, free (A, 75) bool, targets: list of (k, c) with c a 35-bit relation whose bits lie in the
    bit planes `change_bits` (other planes of free cells are kept). One exact GF(2) system per bit plane group:
    unknowns = the change_bits of every free cell + (alpha, beta) per target. The solution keeps the current value
    of a free unknown where the system leaves it free (back substitution sets them to the current bits).
    Returns (new words, list of infeasible targets) -- infeasible targets are dropped greedily (in the given
    order: a target that makes the system inconsistent is skipped)."""
    W = np.asarray(words, dtype=np.int64).copy()
    A = W.shape[0]
    h, l = _addr(A)
    planes = sorted(set(change_bits))
    cells = [(int(a), int(t)) for a, t in zip(*np.nonzero(free))]
    var = {}
    for a, t in cells:
        for b in planes:
            var[(a, t, b)] = len(var)
    nx = len(var)
    # cheap substitution: x = current ^ y, unknown y (so y = 0 keeps the table); rows over y and alpha/beta
    accepted = []
    dropped = []
    piv = {}

    def add_row(r, b):
        while r:
            p = r.bit_length() - 1
            if p not in piv:
                break
            pr, pb = piv[p]
            r ^= pr
            b ^= pb
        if r:
            piv[r.bit_length() - 1] = (r, b)
            return True, []
        return b == 0, None

    for k, c in targets:
        base = nx + 93 * len(accepted)
        trial = dict(piv)
        ok = True
        rows = []
        for a in range(A):
            r = 0
            bval = 0
            for j in range(J):
                for b in range(BROT):
                    if not c >> (7 * j + b) & 1:
                        continue
                    for tt in ([J * k + j] + ([J * (k - 1) + j] if k else [])):
                        bval ^= int(W[a, tt]) >> b & 1
                        key = (a, tt, b)
                        if key in var:
                            r ^= 1 << var[key]
            r ^= 1 << (base + int(h[a]))
            r ^= 1 << (base + NH + int(l[a]))
            rows.append((r, bval))
        for r, b in rows:
            good, _ = add_row(r, b)
            if not good:
                ok = False
                break
        if ok:
            accepted.append((k, c))
        else:
            piv.clear()
            piv.update(trial)
            dropped.append((k, c))
    # back substitution with y-unknowns free -> 0 (keep current), alpha/beta free -> 0
    y = 0
    for p in sorted(piv):
        r, b = piv[p]
        rest = r & ~(1 << p)
        if gf2.parity(rest & y) ^ b:
            y |= 1 << p
    for (a, t, b), i in var.items():
        if y >> i & 1:
            W[a, t] ^= 1 << b
    return W, accepted, dropped
