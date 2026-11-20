---
name: lever-proof
description: Method for working one GQAI headroom spot (a gadget, window, stage or architecture lever) to a verified gain or an exact closure — price, premise check, cheap bounds, exact fitness, SAT/enumeration, calibrated GPU/EA search, deploy. Use inside a round track or whenever asked to attack a specific sub-circuit.
---

# lever-proof

Stop at the first rung that settles the spot. Write each rung's result to `NOTES.md` before moving on.

## Rung 0 — recon (≤ 15 min)
- `grep -ri <spot keywords> notes/EVO_LOG.md build/evo*/*/NOTES.md` — is it closed? By what proof? Does your
  idea change a premise of that proof? If not, stop and report "already closed (run K)".
- Did a public notebook/dataset already ship it (`public-sweep` notes, manwithacat ledgers)?

## Rung 1 — price
- ceiling = (current cost − best conceivable cost) × copies. Convert with `AGENTS.md` §1 rates to score %.
- Write the breakeven, including the opposite move (spend a qubit/ancilla to save T: DQI ancilla ≈ 823
  Toffoli-like; invsqrt qubit ≈ 40 Toffoli at Q44).
- Ceiling < 0.01 % score and not trivial → report as low value, do not build.

## Rung 2 — premise check on the actual base
Recount on the current base file, not on notes: copy count, the exact function computed (simulate the window),
which wires are live/zero (exact trace, not sampling), whether the variant is already deployed. Past false
premises: "86 sites" (21 real), "q882 idle" (live flag), k0/k1 "weak solve" (gauge error), sub-block ranks from
sampled care sets, a polar-rank diagonal bug.

## Rung 3 — cheap exact lower bounds
Pick whichever applies; each takes minutes:
- GF(2) / affine rank of the outputs (Clifford-only rewrites, width virtualisation).
- Degree: multiplicative complexity ≥ deg − 1; restriction bound MC(f) ≥ MC(f|hyperplane).
- Counting / degrees-of-freedom bounds (products needed for a tensor, loader products per circuit).
- Bilinear rank via code bounds (Griesmer, codetables), tensor rank of small cases.
- Width: liveness profile, dependency-DAG lower bound, information floor (values not recoverable from other wires).
- Injectivity: pigeonhole over all inputs.
- Measurement fixups: nested pebble model optimum.
If the bound equals the deployed cost → CLOSED (state the bound).

## Rung 4 — exact fitness
- Bit-sliced truth tables over ALL inputs incl. phase (GPU when > 2^24); for invsqrt blocks
  `tools/evo/inv_block_fit.py` with `FULL=1`; for DQI wires an exact symbolic/hash trace
  (`tools/evo/trace2.c`, `tools/evo/trace2f.c`), snapshot tools from round 33.
- Validate any new simulator against the official verifier before relying on it.

## Rung 5 — exact search
- SAT (pysat Cadical153/195, Kissat404 in `.venv`): symmetry breaking, cube-and-conquer, wrap with external
  `timeout` (pysat interrupt timers are unreliable), `ulimit -v` per process. XOR-heavy CNFs stall: prefer
  - AND-closure / degree filtration (`tools/evo/closure3.c`) for ≤128-row multi-output blocks,
  - MITM or exhaustive enumeration with structural cuts (slack*.c pattern), LP for angle sets,
    linear matroid parity (`tools/evo/lmp.c`) for pairing problems.
- Cross-check every UNSAT / optimality claim with an independent encoding or solver (e.g. `codesat2.py`).

## Rung 6 — heuristic search (only if bounds leave a gap; full method in `docs/EA_METHODS.md`)
- EA / flip-graph / SA, GPU when possible, seeded with the deployed implementation and with independent seeds.
- **Calibrate first** on an instance with a known optimum (e.g. GF(2^10) multiplier 39 → 33). An uncalibrated
  null is weak and must be reported as such.
- Report steps/flips/generations, best level, time series, and the distinct states reached.

## Rung 7 — deploy and verify
- Prefer a generator/splice tool that re-applies on any base (`tools/evo/` pattern), not a
  hand-edited file: every new public base needs a re-port.
- Binary kmb, exact verification (fit.py FULL=1 / official verifier), then the `verify-stage` skill.

## Report
`closed`: item + proof type (bound / SAT UNSAT / exhaustive count / calibrated null) + numbers.
`headroom`: item + ceiling (Toffoli and score %) + the concrete next step + which rung it is stuck on.
