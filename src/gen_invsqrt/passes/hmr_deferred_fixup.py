"""'HMR now, pay the phase fixup right after rebuild' pass — interface stub (LOWQ_FEASIBILITY.md §6 item 2).

Idea (R-T5 theorem in LOWQ_FEASIBILITY is the spec): a stash wire w holding a function f(state) that is
uncomputed only for reversibility is measured out early with `HMR w b` instead of being kept.  The HMR leaves
the phase (-1)^(b * f).  Instead of an immediate fixup (which needs f, i.e. the wires that compute it), the
fixup is deferred to the point where f is *rebuilt* anyway (e.g. inside the reverse computation): there,
`CZ`/`Z ... if b` against the rebuilt value pays the phase, and no extra wire is held in between.

Inputs the pass will need (all available from the boundary-state data in tests/boundary.py):
  wire          the stash wire to release (or `ctx.layout.params.stash_s` wires chosen by liveness)
  release_at    line index (within the stage) where the HMR is inserted
  rebuild_at    (stage, line index) where the same full-domain value is next present on some wire
                — found by value-hash match of the boundary/op-level state
  fix_with      the wire carrying the rebuilt value at `rebuild_at`
Contract: the output circuit has identical basis action; phase is checked by the official verifier.
Cost model: saves the wire over [release_at, rebuild_at); costs 1 conditioned CZ/Z (Clifford, free) and the
HMR bit; breaks only if f is not rebuilt bit-exactly (then the pass must refuse).
"""
from __future__ import annotations

from dataclasses import dataclass

from . import register


@dataclass
class DeferredFixup:
    wire: int
    release_at: int
    rebuild_stage: str
    rebuild_at: int
    fix_with: int
    bit: int | None = None  # classical bit for the HMR outcome (allocated by the pass if None)


@register('hmr_deferred_fixup', scope='circuit')
def apply(lines, ctx, plan: list[DeferredFixup] | None = None, **opts):
    """HMR a stash wire early and pay its phase fixup right after the value is rebuilt (stub)."""
    if not plan:
        return list(lines)  # nothing scheduled: identity
    raise NotImplementedError('hmr_deferred_fixup: plan execution is M2 work (LOWQ_FEASIBILITY §6.2)')
