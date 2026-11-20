---
name: own-patch
description: The proven playbook for OWN (non-public) GQAI score gains — find where the deployed circuit does more work than needed (skipped transplant copies, recomputed products with a provably idle wire, redundant tests next to known values, non-optimal measurement-fixup order, small sub-circuits not at their SAT minimum, public ideas not applied everywhere), prove the simplification exactly, splice by content match, verify same-seed, and re-port onto every new public base. Use after every base change and when asked for own improvements.
---

# own-patch

Background and the gain table: `docs/SCORE_METHODS.md`. Every own gain in P3–P28 followed this shape.
EA / GPU searches are discontinued (user, 2026-11-20); do not start one.

## 0. When to run
- Right after a new base portfolio (public sweep adopted a new part): steps 1 (re-port) and 2 (audit).
- When the user asks for own improvements.

## 1. Re-port existing own patches onto the new base (cheap, most reliable)
Check whether each is already contained, then apply and verify:
| Patch | Tool |
|---|---|
| invsqrt final-tail e≤2 rebuild (method E) | `tools/evo/inv_tail_merge.py` |
| invsqrt fixup re-schedules s5/s6 (E) — check whether the new base already has them | `tools/evo/fixup_pebble2.py`, `tools/evo/fixup_gen.py`, `tools/evo/inv_block_fit.py FULL=1` |
| DQI 16 GF(8)-level zero tests (F) | `tools/evo/zerotest_apply.py` (re-locate sites by content) |
| DQI retained products on proven-zero wires (D) | `tools/evo/trace3q.cpp` to prove, `tools/evo/dqi_retain_splice.py` to apply |
| DQI 8 guarded closings (C) | `build/evo10/dqi-small` (usually already present) |
| HW-31 leaf extra sites, swap-collapse (G) | `build/evo39/public-sweep`, `tools/evo/swap_collapse_apply.py`, `tools/evo/kmbcol.py` |

## 2. Audit the new base for the same patterns
For each pattern: find exactly → price (AGENTS.md §1) → prove → splice → verify. Skip if the total is < 0.01 % unless it bundles.
- **C, skipped copies**: when a public part is a transplant, list every copy of the gadget by builder trace / canonical
  relabel (`tools/evo/win.c`), not by token alignment; copies inside condition wrappers are the usual misses.
- **D, retention**: pairs of identical products (exact hash trace) with a wire proven |0> across the span
  (`trace3q.cpp`); keep the product, measure it out at the end. Exact MILP for choosing which to keep.
- **F, known neighbours**: a test or product next to a block that already holds a related value (inverse internals,
  norms, flags). Rewrite using that value; prove by exhaustive truth table of the block.
- **E, fixup order**: invsqrt measurement-uncompute fixups; DP over schedules (pebble model), generate, `FULL=1`.
- **A, SAT minimum**: small sub-circuit (≤ ~20 inputs) with full control available → SAT for fewer gates.
- **G, public idea coverage**: a public trick applied at N sites → census all M sites; prove the missing ones clean.
- **B, qubit stages** (large, design work): through the builder pipeline, stage by stage, summing exact extra cost
  against the per-qubit breakeven.

## 3. Proof standards (no sampling)
- Wire |0>: symbolic trace proof (trace3q) or an R immediately before; NOT "zero on N shots".
- Block equality: all inputs incl. phase (DQI block ≤ 2^16 inputs exhaustively; invsqrt all 3.13M inputs).
- Splice by asserting the exact old block content; never by line number alone.

## 4. Verify and stage
`verify-stage` skill. DQI: static Toffoli-like lower AND same-seed error sets identical to the base (seeds 1–3+).
Credit any public part used. Record the patch and its tool in `docs/SCORE_METHODS.md` §1 if it is a new kind.
