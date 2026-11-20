"""Small exact GF(2) linear algebra on Python ints (bit i of an int = coordinate i)."""
from __future__ import annotations


class Echelon:
    """Incremental basis in echelon form; every stored row remembers which inserted vectors it combines.

    add(v, tag) -> True if v was independent of the rows so far.
    express(v) -> mask over tags (int) with XOR of those inserted vectors == v, or None if v is outside the span.
    """

    def __init__(self):
        self.rows = {}  # pivot bit -> (vector, combination mask)
        self.n = 0

    def reduce(self, v: int):
        comb = 0
        while v:
            p = v.bit_length() - 1
            r = self.rows.get(p)
            if r is None:
                return v, comb
            v ^= r[0]
            comb ^= r[1]
        return 0, comb

    def residue(self, v: int) -> int:
        """canonical representative of v modulo the span (linear in v)."""
        for p in sorted(self.rows, reverse=True):
            if v >> p & 1:
                v ^= self.rows[p][0]
        return v

    def add(self, v: int, tag: int | None = None) -> bool:
        if tag is None:
            tag = self.n
        r, comb = self.reduce(v)
        if not r:
            return False
        self.rows[r.bit_length() - 1] = (r, comb ^ (1 << tag))
        self.n += 1
        return True

    def contains(self, v: int) -> bool:
        return self.reduce(v)[0] == 0

    def express(self, v: int):
        r, comb = self.reduce(v)
        return None if r else comb

    def __len__(self):
        return len(self.rows)


def rank(vecs) -> int:
    e = Echelon()
    return sum(e.add(int(v)) for v in vecs)


def span_basis(vecs):
    e = Echelon()
    out = []
    for v in vecs:
        if e.add(int(v)):
            out.append(int(v))
    return out


def nullspace(rows, n: int):
    """Basis of {x in GF(2)^n : parity(r & x) == 0 for every r in rows}."""
    piv = {}
    for r in rows:
        r = int(r)
        for pb, pr in piv.items():
            if r >> pb & 1:
                r ^= pr
        if r:
            pb = r.bit_length() - 1
            for q in list(piv):
                if piv[q] >> pb & 1:
                    piv[q] ^= r
            piv[pb] = r
    out = []
    for f in range(n):
        if f in piv:
            continue
        v = 1 << f
        for pb, pr in piv.items():
            if pr >> f & 1:
                v |= 1 << pb
        out.append(v)
    return out


def intersect(basis_a, basis_b, n: int):
    """Basis of span(a) ∩ span(b) (vectors of n bits)."""
    # annihilators, then nullspace of their union
    ann_a = nullspace(basis_a, n)
    ann_b = nullspace(basis_b, n)
    return nullspace(ann_a + ann_b, n)


def parity(x: int) -> int:
    return bin(x).count("1") & 1


def nullspace_of_combinations(vecs):
    """basis (as masks over indices) of {c : XOR_{j in c} vecs[j] == 0}."""
    ech = Echelon()
    out = []
    for j, v in enumerate(vecs):
        r, comb = ech.reduce(int(v))
        if r:
            ech.rows[r.bit_length() - 1] = (r, comb ^ (1 << j))
            ech.n += 1
        else:
            out.append(comb ^ (1 << j))
    return out
