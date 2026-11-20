# gen_invsqrt — own invsqrt generator (tier 3)

Plan: `docs/GENERATOR_PLAN.md`; ledger, M0 plan and work packages: `notes/GEN_LEDGER.md`; low-Q design hooks:
`docs/LOWQ_FEASIBILITY.md` §6. Run everything from `src/` with the repo venv (`../.venv/bin/python`).

| command | what it does |
|---|---|
| `python -m gen_invsqrt.build --out X.kmb --stage all=replay` | P28 by stage-block replay (byte-identical to P28, sha 5d8260a2) |
| `python -m gen_invsqrt.build --out X.kmb --stage all=replay --stage root=gen` | mix: one stage from its generator |
| `python -m gen_invsqrt.build --out X.kmb --base k6` | 46Q ahoirg K6 via `base_k6.build_k6` (WP1) |
| `python -m gen_invsqrt.build --out X.kmb --base tb39 [--set KEY=JSON] [--params P.json] [--keep DIR]` | 39Q ThemBones c639a045 (63,055.04) from the vendored generator via `base_tb39.build_tb39` (~150 s); knobs = `base_tb39.DEFAULT_PARAMS` / `DEFAULT_ENV` (e.g. `--set env.S5LEND='"0"'` gives fc19_b312 75819c6a, 63,098.90) |
| `python -m gen_invsqrt.build --out X.kmb --base tb39 --own-width-step [JSON] [--own-squeeze [JSON]]` | TB39 with ThemBones' width step (r63_inv_ghost_early + inv_i39_xpair + inv_i39_relabel) replaced by our passes `passes/width_step.py` (hmr_early, xpair, relabel + 4-mode EQUIV4 check); `--own-squeeze` also replaces TB's service squeeze by `passes/squeeze.py` (run after the post-chain at Q-1). Output = c639a045 byte for byte (G2) |
| `python -m gen_invsqrt.tests.equiv4 REF NEW [--total]` | full-domain equivalence at END in 4 HMR modes (0, 1, seed 1, seed 2): x, zero ancillas, phase (`--total`: dyadic + rotation angles, for T-folded files) |
| `python -m gen_invsqrt.tests.liveness_tb39 X.kmb --tags T.json --emit E.kmx [--json J]` | full-domain liveness / boundary report segmented by the generator's own stage tags |
| `python -m gen_invsqrt.tests.boundary [X.kmb] [--ref J] [--write-layout]` | full-domain boundary states + liveness |
| `python -m gen_invsqrt.tests.test_gen_vs_replay [STAGE..] [--all] [--negative-control]` | gen stage == replay boundary state |
| `python -m gen_invsqrt.tests.liveness [X.kmb] [--json J]` | per-stage peak width, ops at peak / at Q, clusters |
| `python -m gen_invsqrt.tests.validate_kickmix` | the bit-sliced sim against kickmix's simulator |
| `python -m gen_invsqrt.replay.cut` | re-cut `replay/p28/` from `build/sub/P28/pf/invsqrt.kmb` |
| `python -m gen_invsqrt.layout` | print the measured wire-role table |

Official cost: `.venv/bin/python tools/local_cv.py <dir with invsqrt.kmb, dqi.kmb, dfthcsos/> --tasks invsqrt`.

## Making a stage `gen`

1. Write the generator in `stages/<stage>.py:generate(ctx)` (return kmx lines; read design choices from
   `ctx.layout.params`, wire roles from `ctx.layout.roles(stage)` / `free(stage)`), set `GENERATED = True`.
2. `python -m gen_invsqrt.tests.test_gen_vs_replay <stage>` must PASS (same live set and full-domain values at
   every later boundary, phase where the boundary is phase-clean).
3. Build `--stage all=replay --stage <stage>=gen` and run the official verifier; record the cost delta.

## Width passes (own code, design credit ThemBones)

`passes/kops.py` (op view, macro events, 4-mode sims), `hmr_early.py` (HMR back to the last touch), `xpair.py`
(X..X peephole), `relabel.py` (4-outcome busy segments + interval colouring), `smallfn.py` (support search, exact
truth table with don't-cares, aff / 1-AND / 2-AND programs), `squeeze.py` (cover-driven idle-value drops at Q-1,
price table in `info`), `rt5.py` (HMR-now / rebuild-later of one wire stretch; kick paid after the rebuild by
`Z w if m` or at once by Z/CZ/NEG `if m`), `width_step.py` (the TB39 width step from these).

## Provenance and licence

`base_tb39.py` drives team ThemBones' invsqrt generator (Kaggle dataset vqcc-thembones-milestone-generators,
danishlynxthembones / team ThemBones, Apache-2.0; FC fork of Syed Asad Ali's generator), vendored with a SHA256
manifest in `build/gen/vendor/thembones_inv/` (LICENSE, NOTICE, third_party__* kept) and run only from a temp copy.
`data/tb39_m9dev.json` is our re-derivation of their FC18-M9 device (not shipped; `tb39_m9dev.py`).

`replay/p28/` holds stage blocks cut from P28 = maoxin123's public acc7b9c8 (Apache-2.0; lineage Syed Asad Ali v12
-> ahoirg K6 -> maoxin123) + our final-tail port; see `replay/p28/NOTICE` and `LICENSE`. The code in this package
is our own; `tests/sim.py` derives from our evo32 bsim.
