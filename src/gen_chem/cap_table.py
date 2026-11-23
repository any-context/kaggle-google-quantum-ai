"""cap_table: price TABLE changes that would make the Eq. 72 (address-only) loaders cheaper under the 93-function cap.

Own code (2026-11-23, track build/gen/cap-table). Everything here is exact GF(2) work on the word table plus the
official metric for the price; nothing is sampled.

Why the table matters: a compliant loader k loads delta_k = batch_k ^ batch_(k-1) from the address alone, and its
Toffoli count falls with the number of separable relations c (c . delta_k(a) = alpha(h) + beta(l), a = 16 h + l)
(`free_cells.separable_relations`). On the goodpjw2008 / P32X table:
  * every slot has the 5 wire relations (bit5 ^ bit6 of every word = a low monomial m_j(l), batch-invariant);
  * the wired slots add 5 bit-0 relations (the bit-0 columns of a position are equal mod separable inside the batch
    groups {1-4}, {5,6}, {7-10}, {11-14}) and 1-2 bit-1 parity relations (designed by the table's rounding);
  * the 4 group boundaries (slots 1, 5, 7, 11) have only the 5 wires: 30 mixed outputs, 268 T vs 228 wired.

What this module answers (CLI `report`):
  bit0_classes      the bit-0 classes (pairwise separable XOR), the groups, and the rank of the class reps
  boundary_perms    best relative position permutation per boundary (min rank of the 5 bit-0 deltas)
  merge_cost        exact min #LSB moves (all 2^16 low x 2^77 high separable fixes, dead cells free) to merge two
                    neighbouring groups at one position, and the damage-weighted optimum (`wsep`)
  merge_table       the merged table itself (w -> w +- 1 keeping bit5 ^ bit6) for pricing with the official metric
  relation_moves    live moves a bit-1 parity relation at a slot would need (rows not repaired by a dead word)
  swap_classes      address-permutation freedom (pool-internal / one-body permutations are exact for the metric):
                    a swap keeps a separable relation iff its value agrees on the two addresses

    cd src && ../.venv/bin/python -m gen_chem.cap_table report ../build/sub/P32X/pf/dfthcsos/submission.npz
    cd src && ../.venv/bin/python -m gen_chem.cap_table merge NPZ SRC DST OUT.npz [--positions 01234] [--weighted]
    ../.venv/bin/python src/gen_chem/tests/test_cap_table.py

Measured on P32X (build/gen/cap-table/NOTES.md): every table lever is closed; a boundary merge needs ~440 LSB moves a
column and lifts err1 / err2 to 0.8-2.2 / 0.19-0.46 at the base weights, while a boundary is worth only +0.59 %
lambda (about 5e-5 of error at the measured slope of ~5000 lambda per unit error).
"""
from __future__ import annotations

import argparse
import collections
import itertools
import sys

import numpy as np

try:
    from . import gf2, free_cells as fc
except ImportError:  # run as a script
    import gf2  # type: ignore
    import free_cells as fc  # type: ignore

J, BROT, NH, NL = 5, 7, 77, 16
BITS16 = ((np.arange(1 << 16)[:, None] >> np.arange(16)[None, :]) & 1).astype(np.float64)


# ------------------------------------------------------------------------------------------- separable fits
def wsep(f, w, full=False):
    """exact min over r (16 low bits) and s (77 high bits) of sum_a w_a [f_a ^ r_(a & 15) ^ s_(a >> 4)].
    f (A,) 0/1, w (A,) >= 0 (w = 0: free cell). Returns (cost, flip mask (A,) bool: the paid cells to change);
    full=True: the mask also holds the free cells that must change (to write them)."""
    f = np.asarray(f).astype(int)
    w = np.asarray(w, dtype=np.float64)
    A = f.shape[0]
    a = np.arange(A)
    Wm = np.zeros((NH, NL)); Fm = np.zeros((NH, NL))
    Wm[a >> 4, a & 15] = w
    Fm[a >> 4, a & 15] = f
    c0 = (Wm * Fm).sum(1)[None, :] + BITS16 @ (Wm * (1 - 2 * Fm)).T     # cost with s_h = 0, (65536, 77)
    tot = Wm.sum(1)[None, :]
    cost = np.minimum(c0, tot - c0).sum(1)
    r = int(np.argmin(cost))
    rb = BITS16[r].astype(int)
    s = (c0[r] > tot[0] - c0[r]).astype(int)
    flip = (f ^ rb[a & 15] ^ s[a >> 4]).astype(bool)
    return float(cost[r]), (flip if full else flip & (w > 0))


_SEP = {}


def is_separable(f):
    A = len(f)
    if A not in _SEP:
        _SEP[A] = sep_echelon(A)
    return _SEP[A].residue(_tt(f)) == 0


# ------------------------------------------------------------------------------------------- bit-0 classes
def bit0_classes(words):
    """union-find of columns whose bit-0 XOR is separable; returns (classes as sorted column lists, groups of
    batches whose 5 positions are all in-class with the previous batch)."""
    W = np.asarray(words, dtype=np.int64)
    nc = W.shape[1]
    b0 = W & 1
    par = list(range(nc))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for s in range(nc):
        for t in range(s + 1, nc):
            if (s % J) == (t % J) and find(s) != find(t) and is_separable(b0[:, s] ^ b0[:, t]):
                par[find(t)] = find(s)
    cl = collections.defaultdict(list)
    for t in range(nc):
        cl[find(t)].append(t)
    classes = sorted(cl.values())
    K = nc // J
    groups, cur = [], [0]
    for k in range(1, K):
        if all(find(J * k + j) == find(J * k - J + j) for j in range(J)):
            cur.append(k)
        else:
            groups.append(cur)
            cur = [k]
    groups.append(cur)
    return classes, groups


def _tt(v):
    return int(''.join('1' if x else '0' for x in np.asarray(v)[::-1]), 2)


def sep_echelon(A):
    a = np.arange(A)
    e = gf2.Echelon()
    for v in [_tt((a & 15) == x) for x in range(NL)] + [_tt((a >> 4) == y) for y in range(NH)]:
        e.add(v)
    return e


def boundary_perms(words, groups):
    """per boundary (between groups g, g+1): (rank with identity, min rank over the 120 relative position
    permutations) of the 5 bit-0 deltas mod separable, and the rank of all class reps."""
    W = np.asarray(words, dtype=np.int64)
    e = sep_echelon(W.shape[0])
    rep = {(g, j): e.residue(_tt(W[:, J * groups[g][0] + j] & 1)) for g in range(len(groups)) for j in range(J)}
    out = []
    for g in range(len(groups) - 1):
        ident = gf2.rank([rep[g, j] ^ rep[g + 1, j] for j in range(J)])
        best = min(gf2.rank([rep[g, j] ^ rep[g + 1, p[j]] for j in range(J)]) for p in itertools.permutations(range(J)))
        out.append((g, ident, best))
    return out, gf2.rank(list(rep.values()))


# ------------------------------------------------------------------------------------------- merges
def pm1_move(w):
    """the +-1 neighbour of w with the other parity that changes no other bit (w ^ 1): keeps the wires and the
    bit-1 parity relations of the wired slots (a carry into bit 1 would break them)."""
    return w ^ 1


def merge_cost(words, edges, groups, src, dst, j, weights=None):
    """LSB moves that make bit 0 of every batch of group `src` at position j equal (mod separable) to the class of
    group `dst`. weights (A, 75) >= 0 per cell (default 1; dead cells are always free). Returns (cost, live moves,
    {column: (cells to change, dead mask)})."""
    W = np.asarray(words, dtype=np.int64)
    dead = fc.dead_cells(W, edges)
    rep = W[:, J * groups[dst][0] + j] & 1
    tot, nmov, masks = 0.0, 0, {}
    for b in groups[src]:
        t = J * b + j
        wt = np.ones(W.shape[0]) if weights is None else np.asarray(weights[:, t], np.float64)
        c, fl = wsep((W[:, t] & 1) ^ rep, wt * (~dead[:, t]), full=True)
        tot += c
        nmov += int((fl & ~dead[:, t]).sum())
        masks[t] = (fl, dead[:, t])
    return tot, nmov, masks


def merge_table(words, edges, groups, src, dst, positions=range(J), weights=None):
    """the merged table. Dead cells are recomputed per position on the updated words (a move away from w in {0, 32,
    64, 96} can make a later cell live), so the move count can differ from the sum of `merge_cost` on the input;
    price the result with the official metric."""
    W = np.asarray(words, dtype=np.int64).copy()
    nmov = 0
    for j in positions:
        _, n, masks = merge_cost(W, edges, groups, src, dst, j, weights)
        nmov += n
        for t, (fl, dd) in masks.items():
            for a in np.nonzero(fl)[0]:     # dead cells too (any value is free there)
                W[a, t] = pm1_move(int(W[a, t]))
    return W, nmov


def damage_weights(words, edges, wnorm, onebody=100.0):
    """per-cell damage proxy of the +-1 move: (|w_b| * ||u'u'^T - u u^T||_F)^2, one-body rows weighted `onebody`."""
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
    W = np.asarray(words, dtype=np.int64)

    def dec(x):
        u = reconstruct_u_vectors(x / 64, edges)
        return u / np.linalg.norm(u, axis=1, keepdims=True)
    u0 = dec(W)
    D = np.zeros(W.shape)
    pk = np.vectorize(lambda v: pm1_move(int(v)))
    for t in range(W.shape[1]):
        W2 = W.copy()
        W2[:, t] = pk(W[:, t])
        c = np.sum(u0 * dec(W2), axis=1)
        D[:, t] = np.sqrt(np.maximum(0, 2 - 2 * c * c))
    wn = np.r_[np.full(W.shape[0] - wnorm.size, onebody), np.asarray(wnorm).ravel()]
    return (D * wn[:, None]) ** 2


# ------------------------------------------------------------------------------------------- relations, swaps
def relation_moves(words, edges, k, bit=1):
    """a bit-`bit` parity relation (XOR over the 5 positions of delta_k bit `bit`) at slot k: rows that a separable
    fit leaves wrong and no dead word of the 10 words can repair (each needs a live move of 2^bit quanta)."""
    W = np.asarray(words, dtype=np.int64)
    dead = fc.dead_cells(W, edges)
    D = fc.delta(W, k)
    p = np.bitwise_xor.reduce((D >> bit) & 1, axis=1)
    fr = (dead[:, J * k:J * k + J] | dead[:, J * k - J:J * k]).any(1)
    c, _ = wsep(p, (~fr).astype(float))
    return int(c), int(fr.sum())


def swap_classes(words, groups, n_onebody=76, pool=127):
    """address classes that an exact permutation (inside the one-body block or inside one pool) may shuffle
    without breaking any within-group bit-0 relation or the wires: same block, same wire values, same relation
    values. Returns the class size histogram."""
    W = np.asarray(words, dtype=np.int64)
    A = W.shape[0]
    a = np.arange(A)
    b0 = W & 1
    rel = [b0[:, J * b + j] ^ b0[:, J * (b - 1) + j] for g in groups for b in g[1:] for j in range(J)]
    rel = np.array(rel).T if rel else np.zeros((A, 0), int)
    wire = ((W[:, :J] >> 5) ^ (W[:, :J] >> 6)) & 1
    block = np.where(a < n_onebody, -1, (a - n_onebody) // pool)
    cnt = collections.Counter((int(block[i]), tuple(wire[i]), tuple(rel[i])) for i in range(A))
    return sorted(collections.Counter(cnt.values()).items())


# ------------------------------------------------------------------------------------------- CLI
def report(npz):
    z = np.load(npz)
    W = z['angle_words'].astype(np.int64)
    E = z['tree_edges']
    classes, groups = bit0_classes(W)
    print('bit-0 classes', len(classes), 'groups', groups)
    bp, rk = boundary_perms(W, groups)
    print('rank of class reps mod separable', rk)
    for g, ident, best in bp:
        print(f' boundary {g}|{g + 1}: bit-0 delta rank identity {ident}, best of 120 position perms {best}')
    for g in range(len(groups) - 1):
        for src, dst in ((g, g + 1), (g + 1, g)):
            n = sum(merge_cost(W, E, groups, src, dst, j)[1] for j in range(J))
            print(f' merge {src}->{dst}: {n} LSB moves (dead cells free)')
    dead = fc.dead_cells(W, E)
    for k in range(1, W.shape[1] // J):
        r0 = len(fc.separable_relations(W, k))
        r1 = len(fc.separable_relations(W, k, free=dead))
        line = f' slot {k}: relations {r0}, optimistic with dead cells {r1}'
        if r0 == 5:
            m, nf = relation_moves(W, E, k)
            line += f'; bit-1 parity relation needs {m} live moves ({nf} rows with a dead word)'
        print(line)
    print('swap classes (size: count)', swap_classes(W, groups))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('report')
    p.add_argument('npz')
    p = sub.add_parser('merge')
    p.add_argument('npz')
    p.add_argument('src', type=int)
    p.add_argument('dst', type=int)
    p.add_argument('out')
    p.add_argument('--positions', default='01234')
    p.add_argument('--weighted', action='store_true', help='damage-weighted fix (needs the npz W weights)')
    a = ap.parse_args(argv)
    if a.cmd == 'report':
        report(a.npz)
    else:
        z = dict(np.load(a.npz))
        W = z['angle_words'].astype(np.int64)
        E = z['tree_edges']
        _, groups = bit0_classes(W)
        wt = damage_weights(W, E, np.linalg.norm(z['W'], axis=2)) if a.weighted else None
        W2, n = merge_table(W, E, groups, a.src, a.dst, [int(c) for c in a.positions], wt)
        print('moves', n, 'cells changed', int((W2 != W).sum()))
        z['angle_words'] = W2
        np.savez(a.out, **z)


if __name__ == '__main__':
    sys.exit(main())
