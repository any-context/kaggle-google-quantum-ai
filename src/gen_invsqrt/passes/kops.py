"""Shared op-level view of a kmx text circuit for the width passes (own code).

`Circ(lines)` keeps the text lines and, per op line, the wires it touches (every qN token), the classical bits it
reads or writes (bN tokens, including an inline `if bK`), its kind, and the condition-block structure
(`PUSH_CONDITION if bK` ... `POP_CONDITION`, nestable).  `blocks` maps the line index of a top-level PUSH to its
matching POP; `macro()` yields the top-level events (one op, or one whole conditioned block) with the union of the
wires they touch -- the unit used by liveness, relabel and the idle-interval passes.
"""
from __future__ import annotations

import re

_Q = re.compile(r'\bq(\d+)\b')
_B = re.compile(r'\bb(\d+)\b')
HEADER = ('APPEND_TO_REGISTER', 'REGISTER')


def is_op(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith(HEADER) and not s.startswith('#') and not s.startswith('INFO_TAG')


class Circ:
    def __init__(self, lines: list[str]):
        self.lines = list(lines)
        self.reparse()

    def reparse(self):
        L = self.lines
        self.header = [i for i, l in enumerate(L) if l.strip().startswith(HEADER)]
        self.regs = sorted({int(q) for i in self.header for q in _Q.findall(L[i])})
        self.opl = [i for i, l in enumerate(L) if is_op(l)]          # op index -> line index
        self.kind = [L[i].split()[0] for i in self.opl]
        self.qs = [tuple(int(q) for q in _Q.findall(L[i])) for i in self.opl]
        self.bs = [tuple(int(b) for b in _B.findall(L[i])) for i in self.opl]
        self.nq = 1 + max([max(q) for q in self.qs if q] + self.regs)
        # condition structure (op indices)
        self.depth, self.match = [], {}
        st, d = [], 0
        for k, kd in enumerate(self.kind):
            if kd == 'PUSH_CONDITION':
                self.depth.append(d); st.append(k); d += 1
            elif kd == 'POP_CONDITION':
                d -= 1; self.depth.append(d); o = st.pop(); self.match[o] = k; self.match[k] = o
            else:
                self.depth.append(d)
        assert not st and d == 0, 'unbalanced conditions'

    @property
    def n(self) -> int:
        return len(self.opl)

    def macro(self):
        """Top-level events: (first op, last op, set of wires)."""
        k = 0
        while k < self.n:
            if self.kind[k] == 'PUSH_CONDITION':
                j = self.match[k]
                ws = set()
                for t in range(k, j + 1):
                    ws.update(self.qs[t])
                yield k, j, ws
                k = j + 1
            else:
                yield k, k, set(self.qs[k])
                k += 1

    def op_lines(self) -> list[str]:
        return [self.lines[i] for i in self.opl]


def sim_ops(c: Circ):
    """tests.sim op tuples for the op lines of c (same order: sim op index == Circ op index)."""
    from ..tests.sim import parse
    ops, _ = parse(c.op_lines())
    assert len(ops) == c.n
    return ops


MODES = (('zero', 0), ('one', 0), ('random', 1), ('random', 2))   # the 4 HMR outcome settings (T24 style)


def sims(c: Circ, phase=False, modes=MODES):
    from ..tests.sim import Sim
    ops = sim_ops(c)
    return ops, [Sim(ops, nq=c.nq, seed=sd, hmr=m, phase=phase) for m, sd in modes]
