"""44Q wire-role table at every stage boundary (the contract between stages) + design parameters.

The role table is *measured*, not hand-written: `python -m gen_invsqrt.tests.boundary --write-layout` simulates
the full domain x in [1, 3*1022^2] and records, at the entry of every stage, each wire's role:

  x<i>        wire equals input bit i of x on every input
  const0      wire is idle (zero on every input)
  by:<S>      the full-domain value was first produced by stage S (`by:<S>@q<k>`: S left it on wire k,
              it has since moved)

and the hash of every live wire's full-domain value.  The table lives in data/layout_p28.json.  A `gen` stage
must reproduce the exit state of its replay block (tests/test_gen_vs_replay.py), or, once the wiring is
allowed to change, a permuted version of it with the permutation declared in its Layout.

Design parameters (LOWQ_FEASIBILITY.md §6 / conclusion 14) are carried here so M1/M2 can sweep them:
  stash_s       number of residual-stash wires kept for the reverse computation (P28: 12)
  stash_kind    'rem' (remainder) or 'mod2s' (n mod 2^s)
  window_L      phase-window width L (P28 35/36 family) and `phase_round` ('once' | 'per_row')
  divider       divider stage implementation id for D/F ('p28' replay; 'k1' odd-divisor digit recursion later)
  hmr_deferred  stages on which the 'HMR now, pay the phase fixup right after rebuild' pass runs
Only the P28 values are realised in M0a; the generators read them from `ctx.layout.params`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import PKG

Q = 44
X_BITS = 22          # x on q0..q21 (register r0 "x"); restored at the end
MAXX = 3 * 1022 ** 2  # 3,133,452 inputs
LAYOUT_FILE = PKG / 'data' / 'layout_p28.json'


@dataclass
class Params:
    Q: int = Q
    stash_s: int = 12
    stash_kind: str = 'rem'
    window_L: int = 36
    phase_round: str = 'once'
    divider: str = 'p28'
    hmr_deferred: list = field(default_factory=list)

    def check(self):
        assert self.stash_kind in ('rem', 'mod2s'), self.stash_kind
        assert self.phase_round in ('once', 'per_row'), self.phase_round
        assert self.divider in ('p28', 'k1'), self.divider


class Layout:
    """Boundary role table.  `roles(stage)` -> {wire: role} at the stage's entry; `live(stage)` -> wires."""

    def __init__(self, params: Params | None = None, path: Path = LAYOUT_FILE):
        self.params = params or Params()
        self.params.check()
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else None

    def _b(self, stage):
        if self.data is None:
            raise FileNotFoundError(f'{self.path} missing: run python -m gen_invsqrt.tests.boundary --write-layout')
        for b in self.data['boundaries']:
            if b['stage'] == stage:
                return b
        raise KeyError(stage)

    def roles(self, stage: str) -> dict[int, str]:
        return {int(k): v for k, v in self._b(stage)['roles'].items()}

    def live(self, stage: str) -> list[int]:
        return self._b(stage)['live']

    def free(self, stage: str) -> list[int]:
        lv = set(self.live(stage))
        return [w for w in range(self.params.Q) if w not in lv]

    def table(self) -> str:
        """Human-readable role table (one row per boundary)."""
        out = []
        for b in self.data['boundaries']:
            r = b['roles']
            out.append(f"{b['stage']:>15} live={len(b['live']):2d}  " + ' '.join(
                f"q{w}:{r[str(w)]}" for w in b['live'] if not r[str(w)].startswith('x')))
        return '\n'.join(out)


if __name__ == '__main__':
    print(Layout().table())
