"""Circuit builder for the q37 stage builders (own code; design after the FC kit's Circ, Apache-2.0 credit).

Ops are tuples:
  ('X', a) ('CX', c, t) ('CCX', a, b, t) ('SWAP', a, b) ('CSWAP', c, a, b)
  ('Z', a) ('CZ', a, b) ('CCZ', a, b, c) ('ZP', q, num)        num / 2^64 turns
  ('ANDC', a, b, t)   t ^= a b on a zero target (1 Toffoli)
  ('ANDE', a, b, t)   erase t = a b: HMR t, CZ a b if outcome (0 Toffoli); the simulator asserts t == a b
Wire accounting: `alloc` / `free` keep the live count; `stage(name)` starts a stage; `peaks` holds the peak live
count per stage.  `mirror(ops)` inverts a self-contained op list (reverse, ANDC <-> ANDE, ZP negated).
"""
from __future__ import annotations

from fractions import Fraction

ONE = 'ONE'          # constant-1 operand marker in arithmetic sources
TOF = ('CCX', 'CSWAP', 'CCZ', 'ANDC')


class WidthError(RuntimeError):
    pass


class Circ:
    def __init__(self, n_fixed: int = 22, cap: int | None = None):
        self.ops: list[tuple] = []
        self.next = n_fixed
        self.freel: list[int] = []
        self.live = n_fixed
        self.cap = cap
        self.peak = n_fixed
        self.cur = 'start'
        self.peaks: dict[str, int] = {}
        self.marks: list[tuple[int, str]] = [(0, 'start')]
        self.strict = False

    # wires
    def alloc(self, k: int = 1) -> list[int]:
        out = []
        for _ in range(k):
            q = self.freel.pop() if self.freel else self._new()
            out.append(q)
            self.live += 1
        self._bump()
        return out

    def _new(self):
        q = self.next
        self.next += 1
        return q

    def _bump(self):
        self.peak = max(self.peak, self.live)
        self.peaks[self.cur] = max(self.peaks.get(self.cur, 0), self.live)
        if self.strict and self.cap is not None and self.live > self.cap:
            raise WidthError(f'stage {self.cur}: live {self.live} > cap {self.cap}')

    def free(self, qs):
        for q in reversed(list(qs)):
            self.freel.append(q)
            self.live -= 1

    def room(self) -> int:
        return 10 ** 9 if self.cap is None else self.cap - self.live

    def stage(self, name: str):
        self.cur = name
        self.marks.append((len(self.ops), name))
        self.peaks[name] = max(self.peaks.get(name, 0), self.live)

    # gates
    def x(self, a):
        self.ops.append(('X', a))

    def cx(self, c, t):
        assert c != t
        self.ops.append(('CX', c, t))

    def ccx(self, a, b, t):
        assert len({a, b, t}) == 3
        self.ops.append(('CCX', a, b, t))

    def swap(self, a, b):
        assert a != b
        self.ops.append(('SWAP', a, b))

    def cswap(self, c, a, b):
        assert len({c, a, b}) == 3
        self.ops.append(('CSWAP', c, a, b))

    def z(self, a):
        self.ops.append(('Z', a))

    def cz(self, a, b):
        self.ops.append(('CZ', a, b))

    def zp(self, q, num):
        self.ops.append(('ZP', q, int(num) % (1 << 64)))

    def andc(self, a, b, t=None):
        if t is None:
            t = self.alloc(1)[0]
        assert len({a, b, t}) == 3
        self.ops.append(('ANDC', a, b, t))
        return t

    def ande(self, a, b, t, free=True):
        assert len({a, b, t}) == 3
        self.ops.append(('ANDE', a, b, t))
        if free:
            self.free([t])

    def extend(self, ops):
        self.ops.extend(ops)

    # accounting
    def toffolis(self, ops=None) -> int:
        return sum(1 for o in (self.ops if ops is None else ops) if o[0] in TOF)

    def stage_table(self):
        """[(stage, n_ops, toffolis, peak)] in build order."""
        out = []
        ms = self.marks + [(len(self.ops), 'END')]
        for (i0, nm), (i1, _) in zip(ms[:-1], ms[1:]):
            if i1 > i0 or nm in self.peaks:
                out.append((nm, i1 - i0, self.toffolis(self.ops[i0:i1]), self.peaks.get(nm)))
        return out


def mirror(ops):
    """inverse of a self-contained op list (no HMR debt inside)."""
    out = []
    for o in reversed(ops):
        g = o[0]
        if g == 'ANDC':
            out.append(('ANDE',) + o[1:])
        elif g == 'ANDE':
            out.append(('ANDC',) + o[1:])
        elif g == 'ZP':
            out.append(('ZP', o[1], (-o[2]) % (1 << 64)))
        else:
            out.append(o)
    return out


def _half_turns(num: int) -> str:
    fr = Fraction(2 * num, 1 << 64) % 2
    den = fr.denominator
    k = den.bit_length() - 1
    assert den == 1 << k
    ip, rem = divmod(fr.numerator, den)
    if k == 0:
        return f'{ip}.0'
    return f'{ip}.' + str(rem * 10 ** k // den).rjust(k, '0')


def kmx_lines(ops, x_wires=tuple(range(22))) -> list[str]:
    """kickmix text lines: register r0 'x' on x_wires (LSB first), ANDE -> HMR + CZ if b."""
    L = [f'APPEND_TO_REGISTER q{w} r0' for w in x_wires] + ['REGISTER r0 "x"']
    nb = 0
    for o in ops:
        g = o[0]
        if g in ('X', 'Z'):
            L.append(f'{g} q{o[1]}')
        elif g in ('CX', 'SWAP', 'CZ'):
            L.append(f'{g} q{o[1]} q{o[2]}')
        elif g in ('CCX', 'CSWAP', 'CCZ'):
            L.append(f'{g} q{o[1]} q{o[2]} q{o[3]}')
        elif g == 'ANDC':
            L.append(f'CCX q{o[1]} q{o[2]} q{o[3]}')
        elif g == 'ANDE':
            L.append(f'HMR q{o[3]} b{nb}')
            L.append(f'CZ q{o[1]} q{o[2]} if b{nb}')
            nb += 1
        elif g == 'ZP':
            if o[2]:
                L.append(f'Z_POW q{o[1]} {_half_turns(o[2])}')
        else:
            raise ValueError(g)
    return L
