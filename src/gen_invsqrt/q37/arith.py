"""In-place adders on the q37 kit (own code; the Gidney temporary-AND carry and the Cuccaro ripple are the
published constructions: Gidney 2018 arXiv:1709.06648, Cuccaro et al. 2004 quant-ph/0410184).

Operands are lists LSB first; an entry is a wire id, None (constant 0) or ONE (constant 1).
  add(c, src, tgt, cin)        tgt += src + cin (mod 2^len(tgt)); Gidney when c.room() allows, else Cuccaro
  fadd(c, ctl, src, tgt, cin)  tgt += src + cin if ctl == 1, tgt -= src + cin if ctl == 0
Every routine is self-contained, so kit.mirror() inverts it.
"""
from __future__ import annotations

from .kit import ONE


def _w(x):
    return isinstance(x, int)


def _cval(x):
    return 1 if x == ONE else 0


# ---------------------------------------------------------------- Gidney carries
def _maj(c, a, b, cc):
    """carry MAJ(a, b, cc) of target bit b -> (carry, kind): 'w' fresh wire, 'alias' existing wire, 'k' const."""
    if not _w(a) and not _w(cc):
        if _cval(a) == _cval(cc):
            return (ONE if _cval(a) else None), 'k'
        return b, 'alias'
    if not _w(a) or not _w(cc):
        k, w = (a, cc) if not _w(a) else (cc, a)
        t = c.andc(b, w)
        if _cval(k):
            c.cx(b, t)
            c.cx(w, t)
        return t, 'w'
    c.cx(cc, a)
    c.cx(cc, b)
    t = c.andc(a, b)
    c.cx(cc, t)
    c.cx(cc, a)
    c.cx(cc, b)
    return t, 'w'


def _maj_erase(c, a, b, cc, t, kind):
    if kind != 'w':
        return
    if not _w(a) or not _w(cc):
        k, w = (a, cc) if not _w(a) else (cc, a)
        if _cval(k):
            c.cx(w, t)
            c.cx(b, t)
        c.ande(b, w, t)
        return
    c.cx(cc, a)
    c.cx(cc, b)
    c.cx(cc, t)
    c.ande(a, b, t)
    c.cx(cc, a)
    c.cx(cc, b)


def _sum(c, a, cc, b):
    for s in (a, cc):
        if _w(s):
            c.cx(s, b)
        elif s == ONE:
            c.x(b)


def gidney_fresh(src, n, cin):
    """number of fresh carry wires add_gidney holds at its peak."""
    k, const, cv = 0, not _w(cin), _cval(cin)
    for i in range(n - 1):
        a = src[i]
        if const and not _w(a):
            if _cval(a) == cv:
                continue
            const = False
            continue
        const = False
        k += 1
    return k


def add_gidney(c, src, tgt, cin=None):
    n = len(tgt)
    car = [(cin, 'in')]
    for i in range(n - 1):
        car.append(_maj(c, src[i], tgt[i], car[-1][0]))
    for i in range(n - 1, -1, -1):
        _sum(c, src[i], car[i][0], tgt[i])
        if i >= 1:
            t, kind = car[i]
            _maj_erase(c, src[i - 1], tgt[i - 1], car[i - 1][0], t, kind)


# ---------------------------------------------------------------- Cuccaro ripple (1 ancilla when cin is const)
def add_cuccaro(c, src, tgt, cin=None):
    n = len(tgt)
    if n == 0:
        return
    # resolve constant low bits without wires: carry const or an alias of the target bit
    i0 = 0
    post = []
    while i0 < n and not _w(src[i0]) and not _w(cin):
        a, cv = _cval(src[i0]), _cval(cin)
        if a == cv:                      # sum bit unchanged, carry = const a
            cin = ONE if a else None
        else:                            # sum = NOT t, carry = t (alias): add the rest with cin = t, then X t
            cin = tgt[i0]
            post.append(tgt[i0])
            i0 += 1
            break
        i0 += 1
    if i0 >= n:
        for w in post:
            c.x(w)
        return
    src, tgt = src[i0:], tgt[i0:]
    n = len(tgt)
    wl = [j for j, a in enumerate(src) if _w(a)]
    if wl and 1 <= n - 1 - wl[-1] <= 2 and all(not _w(a) for a in src[wl[-1] + 1:]):
        anc = None
        if not _w(cin):
            anc = c.alloc(1)[0]
            if cin == ONE:
                c.x(anc)
        _cuccaro_hi(c, src, tgt, cin if anc is None else anc, wl[-1])
        if anc is not None:
            if cin == ONE:
                c.x(anc)
            c.free([anc])
        for w in post:
            c.x(w)
        return
    used = set(tgt) | ({cin} if _w(cin) else set())
    A, mat = [], []
    for j, a in enumerate(src):
        if j == n - 1 and not _w(a):
            A.append(a)                  # top bit: only its sum uses the operand
            continue
        if _w(a) and a not in used:
            A.append(a)
            used.add(a)
            continue
        w = c.alloc(1)[0]
        if _w(a):
            c.cx(a, w)
        elif a == ONE:
            c.x(w)
        mat.append((w, a))
        A.append(w)
    anc = None
    if _w(cin):
        c0 = cin
    else:
        anc = c.alloc(1)[0]
        if cin == ONE:
            c.x(anc)
        c0 = anc
    if n == 1:
        _sum(c, A[0], c0, tgt[0])
    else:
        ch = [c0] + A
        for j in range(n - 1):
            x, y, z = ch[j], tgt[j], A[j]
            c.cx(z, y)
            c.cx(z, x)
            c.ccx(x, y, z)
        _sum(c, A[n - 1], None, tgt[n - 1])
        c.cx(A[n - 2], tgt[n - 1])
        for j in range(n - 2, -1, -1):
            x, y, z = ch[j], tgt[j], A[j]
            c.ccx(x, y, z)
            c.cx(z, x)
            c.cx(x, y)
    if anc is not None:
        if cin == ONE:
            c.x(anc)
        c.free([anc])
    for w, a in reversed(mat):
        if _w(a):
            c.cx(a, w)
        elif a == ONE:
            c.x(w)
        c.free([w])
    for w in post:
        c.x(w)


def _cuccaro_hi(c, src, tgt, c0, L):
    """Cuccaro on bits 0..L with carry-out; the 1-2 high target bits (constant operand K) take the carry by a
    controlled increment and K by X / CX: no wire for constant high operand bits."""
    n = len(tgt)
    used = set(tgt) | {c0}
    A, mat = [], []
    for a in src[:L + 1]:
        if _w(a) and a not in used:
            A.append(a)
            used.add(a)
            continue
        w = c.alloc(1)[0]
        if _w(a):
            c.cx(a, w)
        elif a == ONE:
            c.x(w)
        mat.append((w, a))
        A.append(w)
    ch = [c0] + A
    for j in range(L + 1):
        x, y, z = ch[j], tgt[j], A[j]
        c.cx(z, y)
        c.cx(z, x)
        c.ccx(x, y, z)
    hi = tgt[L + 1:]
    K = sum(_cval(a) << i for i, a in enumerate(src[L + 1:n]))
    if len(hi) == 2:
        c.ccx(A[L], hi[0], hi[1])
    c.cx(A[L], hi[0])
    if K & 1:
        if len(hi) == 2:
            c.cx(hi[0], hi[1])
        c.x(hi[0])
    if K & 2 and len(hi) == 2:
        c.x(hi[1])
    for j in range(L, -1, -1):
        x, y, z = ch[j], tgt[j], A[j]
        c.ccx(x, y, z)
        c.cx(z, x)
        c.cx(x, y)
    for w, a in reversed(mat):
        if _w(a):
            c.cx(a, w)
        elif a == ONE:
            c.x(w)
        c.free([w])


def add(c, src, tgt, cin=None, force=None):
    n = len(tgt)
    if n == 0:
        return
    src = list(src)[:n] + [None] * (n - len(src))
    if force == 'cuccaro':
        return add_cuccaro(c, src, tgt, cin)
    if force == 'gidney' or gidney_fresh(src, n, cin) <= c.room():
        return add_gidney(c, src, tgt, cin)
    return add_cuccaro(c, src, tgt, cin)


def frame(c, ctl, tgt):
    """flip every target bit iff ctl == 0."""
    for t in tgt:
        c.cx(ctl, t)
        c.x(t)


def fadd(c, ctl, src, tgt, cin=None, force=None):
    frame(c, ctl, tgt)
    add(c, src, tgt, cin, force)
    frame(c, ctl, tgt)
