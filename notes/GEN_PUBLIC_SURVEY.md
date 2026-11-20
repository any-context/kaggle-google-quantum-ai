# Public generator-level code survey (2026-11-21, label public-code-survey)

Scope: every public source that can be reused as generator code for `src/gen_invsqrt`, a future `gen_dqi` and a
future `gen_chem`. Nothing public was executed; files were read with cat/sed/grep and parsed with `python -I` only.
Base: P29 (ThemBones gift, CV 31.67924): invsqrt c639a045 Q39 63,055.044 (C = 1,616.80 = 1,379.38 Tof + 237.42
rotation/T); dqi 859ff092 Q901 3.32669e11; chem 43d741c8 Q405 255,384,620.97.

Score arithmetic used below: score = (r_inv r_dqi r_chem)^(1/3), so a task cost change of -x % moves the score by
about +x/3 %. invsqrt "units" = official cost (Q x C). At Q39, one wire is worth 1,616.8 units (-2.56 % invsqrt,
+0.87 % score) if C stays the same. Removing it pays for itself while C rises by less than 1,616.8 / 38 = **42.5
Toffoli-equivalents a shot** (Q37: 87.4 in total).

Where the files are (all untrusted, never executed):
- `build/gen/vendor/survey/danishlynxthembones_vqcc-thembones-milestone-generators/` is a fresh extract of the v2 zip
  (8,844,280 B; the zip sha is in `ZIP.sha256`). Our manifest is `../danishlynxthembones_vqcc-thembones-milestone-generators.MANIFEST.sha256`.
  1,675 of 1,675 files match the team's own `GENERATORS_MANIFEST.sha256` (only `dataset-metadata.json` is not shipped).
  In this file, paths starting `TB/` are relative to this folder.
- `build/gen/vendor/survey/k_<owner>_<slug>/src/` holds the sources of the 6 kernels that are new since the evo41
  sweep. Each has its own `*.MANIFEST.sha256`.
- Earlier copies are reused, not downloaded again: Syed v12 (worktree `invsqrt-dqi-optimization-a3e35f/build/datasets/syed_v12`),
  ahoirg K6 (`build/gen/vendor/ahoirg_k6c`), the atakanaldemir c44 bundle (worktree `problem-solving-explanation-8ddcb5/build/datasets/`),
  manvenderraparia (`build/evo30/public-sweep/dl/`), manwithacat kickmix_engine (`build/evo20/public-sweep/dl/`).

---------------------------------------------------------------------------------------------------------------------

## 0. Headlines

1. **One new public part beats P29: the chemistry from almondlabs** (17:28 UTC 11/20, Apache-2.0).
   - The chem cost drops from 255,384,620.97 to **255,327,789.29** (-0.0223 %). lambda_eff goes from 46.932071 to
     46.928613; T goes from 13,436 to 13,434 (loaders 5, 6, 7 replaced; k6 222 -> 221).
   - The claimed score is 31.68159 (+0.0074 %). invsqrt and DQI are unchanged ThemBones parts.
   - It ships data only: W and H2_I in base85, 85 word patches, 3 loader kmb in base85. It ships no fit code.
   - This is a public-sweep action for the lead: materialize it and verify it with our own verifier.
2. **Prize rule.** manwithacat's "Quantum Voodoo" cites the host (discussion 756131): a prize entry must come from
   generator code, not from a public compiled circuit taken as input and optimised.
   - Our replay-based M0a and our splice patches do not qualify.
   - A generator on the ThemBones Family-C source (Apache-2.0) does qualify, so the right base for `src/gen_invsqrt`
     is now `--base tb39`. A sibling agent is already writing `src/gen_invsqrt/base_tb39.py`.
   - manwithacat reports an **independent byte-for-byte rebuild** of c639a045 from the ThemBones generator, so the
     rebuild is reproducible on another machine.
3. **ThemBones' invsqrt is not a fork of the maoxin/K6 line.** It is a separate "Family C" generator (own code; a few
   components credit Syed): NORM, in-place non-restoring ROOT, CENTRE, a self-consistent DIV1, DIV2, the
   higher-order stage H1', MAIN divider, then the ring END router.
   - It is emitted at 40 wires and brought to 39 by a width step (relabel).
   - Its toolchain already contains most of what our LOWQ plan asks for: stash erase by HMR with the fixup paid
     later, interval colouring, and an exact undo game under C clean wires.
   - Our WP3 rules R1-R5 (maoxin 46->44) and the P28 replay blocks are **obsolete as a generator base**. Keep them
     only as reference.
4. **numba is optional** in the FC source (`try: import numba ... except: HAVE_NUMBA = False`, with numpy fallbacks
   at `TB/invsqrt/src_s18_srcM/invsqrt_sw_model.py:276-387` and `r32_inv_clean_rp_game.py:31-35`). The invsqrt
   rebuild should therefore run in our venv (Python 3.13.14, scipy 1.18.1, no numba, no jax).
   - The DQI chain imports numba in 22 files (not checked for fallbacks).
   - The chem fit imports jax in 41 files, and jax is not in our venv.
5. **The ThemBones chem dataset is incomplete.** Its README names the entry `chem_c3_entry_raw.py`, the gauge
   `lead_gauge.py` and the table steps `chem_rk7_table7c.py` / `chem_wr7_table7c.py`.
   - **None of the four is in the dataset**, and none is in its own manifest. Only `r50_chem_lbl_table7c.py` is
     present.
   - So the chem assembly and the gauge cannot be rebuilt from their files. A future `gen_chem` must write its own
     entry and gauge.

## 1. Per-source table

| source (owner/slug) | what it generates / proves | licence | byte-exact rebuild of a published file | plug-in point |
|---|---|---|---|---|
| danishlynxthembones / vqcc-thembones-milestone-generators v2, `invsqrt/` | Family-C invsqrt generator (srcM, 19k py lines) + 184 tools; pipeline `tools/f9_i1_stack.sh` (155 lines) -> c639a045 Q39 | Apache-2.0 (LICENSE sha cfc7749b; NOTICE; third_party Syed) | **YES** on record twice (`invsqrt/record/stack_dq18c.log`, 1,088 s), and independently by manwithacat (Voodoo) | `--base tb39` (sibling `base_tb39.py`); its passes become `gen_invsqrt/passes/*`; its kit is a model for our stage emitter |
| same, `dqi/` (kit `kv_unfused5` + 207 tools, 29 `DQI_INT_EXT` modules) | DQI Q901 file A (2c043a9a) by chain `tools/sh/dqi_int_zc5b.sh`; tickets by `tools/midprize_nb_reroll.py` | Apache-2.0 (kit = atakanaldemir bundle working copy; its files carry no own header) | tickets <-> file A YES; kit from `kv_unfused4_z2` YES (353/353); **file A from chain: NOT re-run** (one run on record) | future `gen_dqi` = this chain; modules are monkeypatch installs (`install(km, ns)`) |
| same, `chem/` (334 files, 108k py lines) | loaders `loaders_kmx/angle_k_*.kmx` (data) -> kmb 15/15 YES; table `table/all_c.npz` (data) | Apache-2.0 | loaders from kmx YES; kmx and table NO (random searches, GPU race); entry + gauge scripts **missing** | `gen_chem` would reuse the loader engine (`chem_own_engine.py`, `chem_ld2_*`, C4 tools) and write its own entry and gauge |
| danishlynxthembones / vqcc-thembones-milestone-set | the circuits themselves | Apache-2.0 | n/a | reference for proofs (`base_tb39` uses it) |
| almondlabs / vqcc-31-68159-improved-chemistry-gauge-and-loader (NEW 17:28) | chem 255,327,789.29 (data embedded in the notebook) | Apache-2.0 | n/a (data); deterministic materialization from the TB set + embedded patches | adopt the part (lead); method text: per-pool O(46) Cayley L-BFGS-B multistart + exact Givens L1 breakpoint sweeps; Hellmann-Feynman custom-VJP `eigvalsh` + augmented-Lagrangian L-BFGS-B spending error_1/error_2 slack (19.9959 -> 19.9999 mHa); "R86 cubic group-4 / S5T" loader recompile (TB tools `r86_chem_g35_*`, `chem_c4_*`) |
| manwithacat / vqcc-quantum-voodoo (NEW 17:22) | portfolio built from TB generators: invsqrt byte-for-byte rebuilt; chem refit +0.010 % (data); DQI "strict" = Syed v12 from source + 19-Tof inverse pass | Apache-2.0 (credits) | invsqrt YES (their claim) | evidence for the rebuild + prize-rule interpretation; its 48-draw "expected DQI cost" ranking (cell 1) is a good rule for our CV |
| Syed Asad Ali / syed3000 vqcc-own-circuit-portfolio v12 (last update 11-15; **no v13 44Q builder released**) | from-source builders for all 3 tasks (invsqrt 43k, DQI 46k, chem 6.6k py lines), `build.sh` per task | Apache-2.0 | YES (all three, README hashes; invsqrt verified by us, sha 321aff83) | K6 base (WP1, done). DQI 889Q and chem 427Q are superseded by TB; still the cleanest from-source references (`build.sh ENGINE VERIFIERS OUT`) |
| ahoirg / qcc-invk6-k6c (K6 fork) | 64-row table on Syed v12 -> 4560ac0c 46Q | Apache-2.0 | YES (WP1) | `--base k6` (done). Obsolete as a base after TB39 |
| atakanaldemir / qcc-c44-five-helper-release-sources | DQI source bundle (c44, 5 helpers) | Apache-2.0 | (TB proves kit = working copy; not compared byte-wise to the bundle here) | upstream of the TB DQI kit; "kit v2" = TB dataset v2 `dqi/kit/` |
| manvenderraparia / vqcc-lp-refit-portfolio | invsqrt angle LP (HiGHS cutting-plane minimax + 128-bit integer refinement), chem refit | Apache-2.0 | our copy holds README, npz and kmb only (scripts not present) | nothing new: `passes/angle_lp.py` exists; TB angles are already LP-optimal (51,917,278 vs 51,917,281, evo41 patch-invsqrt) |
| manwithacat / kickmix-engine wheels 0.6.0 | fast simulator/verifier engine | Apache-2.0 claimed | n/a | **not usable**: core is a binary `_engine.abi3.so` (cannot be read under our rules) |
| manwithacat / vqcc-apache-public-circuits, chemistry-negative-results, private-frontier-disclosures, disclosures kernel | circuit census, negative results, milestone-cutoff tracker | Apache-2.0 | n/a | sweep data only |
| mizeroluckygall / quantum-circuits-39q-portfolio-refit (NEW 17:01) | chem column-pair rotation / block scale+offset refit experiments (gradient of the eigenvalue assignment, gap, error terms) | (credits only) | n/a | idea source for a `gen_chem` gauge; no circuit gain shown |
| mzishran / inside-the-iadd-circuit, areebbb salt-proof stack, pablodiegoo starter | EDA / portfolios | — | — | nothing reusable |

---------------------------------------------------------------------------------------------------------------------

## 2. invsqrt: the ThemBones Family-C generator, and what it gives `src/gen_invsqrt`

### 2a. Pipeline (`TB/invsqrt/tools/f9_i1_stack.sh`)

| step | line | tool | what it does |
|---|---|---|---|
| source copy + generator patch | 36-37 | `tools/s5_inv_h1end_genpatch.py` | edits a copy of srcM: q11 is lent over H1's word un-add (text patch of `invsqrt_fc2_patch_h1c.py`) |
| cfg | 38-70 | inline | `cfg_M.json` + q18 staged program (`fcsup/sc8_q18.prog.json`) + `r91_splitdebt` from `cfg_b312g.json` |
| emit | 73-80 | `tools/r64_inv_stack_xcrun.py emit` -> `invsqrt_fx_xcrun` -> `invsqrt_fw_fcpolrun` -> `invsqrt_fc_g8.build_full` | env knobs: `FCGEN=7,3,0;9,3,1` (undo-game shapes L,C,ccz), `C1ADD/C1PRED/C1UNDO/C1MIX/C1CCZ/C1MIXBEST`, `R41_XT=MAIN R41_XC=DIV1` (exact tail carries), `FXACCCAP=30`, `R55_NET` (router), `I39_CAPS` (per-stage width caps, `r64_inv_stack_xcrun.py:30-45`) |
| width step | 96-104 | `r63_inv_ghost_early.py` (HMR moved back to the last touch), `inv_i39_xpair.py` (X..X pair peephole: 666 pairs removed), `inv_i39_relabel.py` (interval colouring) | 40 labels -> 39 (peak busy 39) |
| P1 affine pass | 108 | `sh/invsqrt_pp_affpass.sh` -> `invsqrt_pp_affine.py` + `invsqrt_pp_affwrite.py` | 19 sites, 1427 -> 1408 Toffoli-class |
| post-chain | 110 | `sh/invsqrt_fc_s7pubchain.sh`: `pubfull` (public rewrites) -> `s7service` (affine, squeeze, links, hop) -> `pubfull` -> `invsqrt_fc_s7tmerge.py` (T fold) | 1408 -> 1405, T -1 |
| R91 split-debt | 116 | `invsqrt_fc_s19r91pass.py` -> `r91_inv_step_build_patch.py` | coin b312: repair block replaced by Cliffords in two pieces: 1401.87 -> 1379.37 a shot |
| exact proof | 132 | `r63_inv_ghost_chk.py check BASE NEW 0` | all 3,133,452 inputs, outcomes 0/1/two seeds, phase equal |

Our P28 has none of the per-stage caps, the undo-game shapes or the split-debt pass, because it is a different
family. These are **generator knobs**, which means M1 sweeps over them are legitimate generator work.

### 2b. Techniques we have NOT used (or used only as one-off patches), with location

| # | technique | where | how it plugs into gen_invsqrt | use for us |
|---|---|---|---|---|
| T1 | **Gate kit with LIFO wire allocation, peak tracking, built-in bit-sliced exact simulator, `mirror()` of the forward list with spliced explicit undo blocks** | `TB/invsqrt/src_s18_srcM/invsqrt_fc_kit.py:16-188` (alloc 29, `and_compute/and_erase` 105-118, `mirror_blocks` 139, `mirror` 162, Sim 190-299, kmx writer 300) | adopt the design for our `stages/*.generate(ctx)`: emit forward only and get the inverse half for free | removes the hand-written inverse stages (our 18 replay blocks hold both halves) |
| T2 | **Narrow in-place adder**: at most 2 carry wires, each carry one AND, X-measured right after use (debt); undo = X^n . add . X^n re-creates the carries | `invsqrt_fc_narrow.py:120` (`fwd`), `:420` (`plan`), `:439` (`game_add`) | arithmetic library for our divider and table stages | carry wires are the main width cost of the 44Q line (WP3 R1) |
| T3 | **R32 undo game**: the exact optimal adaptive schedule of a width-limited undo adder (place / remove / ghost = X-measure under a predicate), solved by value iteration; extra move "repay at distance two" by one CCZ | `r32_inv-clean_pebble.py`, `r32_inv_clean_rp_game.py:228` (`solve`), `:241` (`game_price(n, clean, feed, ccz)`), `:283` (`trace`) | **pricing oracle**: the exact Toffoli price of every undo block as a function of its clean-wire count C, i.e. the marginal price of one wire per block, needed for a Q38 decision | answers "how many Tof does one fewer wire cost here" without building; exact |
| T4 | **Policy emitter**: the game's adaptive policy emitted as a depth-first tree of conditioned ops (each ghost an HMR conditioned on the node's predicate; slot map per path) | `invsqrt_fw_fcgen.py:145` (`gen_add`), `invsqrt_fw_fcpol.py` (L8 C3 policy, -8 Tof a block) | an emitter for any (L, C) that our stages need | — |
| T5 | **Wire lending over an un-add**: X-measure a wire whose value is a quadratic form of live wires, pay its phase by Cliffords (Z, CZ), give it to the game as one more clean wire, re-make it after the un-add by one AND | `tools/s5_inv_h1end_genpatch.py:1-64` (formula in the docstring), record `invsqrt/record/b196lend_SOURCE.txt` | generic pass "lend": find a wire w idle over [i, j] with w = quadratic(live) on all inputs (cf. our `inv_scan2` retention test, but in the opposite direction) | gave -1.125 a shot in H1; the same search is the **Q38 tool** (lend at every op at width 39) |
| T6 | **Squeeze: one wire fewer by dropping idle values**: occupancy -> drop candidates (w untouched over [e1, e2], value at e2 an exact affine form of the other wires by GF(2) elimination on all inputs) -> HMR after e1, rebuild by CNOT before e2, debt paid by Z(w) if m -> greedy cover of the ops above target width -> re-allocation | `tools/invsqrt_pp_squeeze.py:39-402` (`occupancy` 58, `solve_p1/p2/p1x` 139-306, `reallocate` 311) | `passes/squeeze.py` (our own code from this design) after every gen stage | the affine version of our LOWQ "stash erase by HMR + pay fixup"; 0 Toffolis a site |
| T7 | **Small-function rebuild**: a dropped value that is a function of <= 6 live wires (non-occurring patterns are don't-cares) rebuilt by `aff / one AND / two ANDs / nested` forms | `tools/invsqrt_pp_smallfn.py:32` (`support_tt`), `:86` (`synth`), `:165` (`emit`) | extends T6 past affine: 1-2 AND per freed span | prices LOWQ_FEASIBILITY's "pay fixup right after rebuild": compare k ANDs against the 42.5 breakeven |
| T8 | **Relabel with the multi-outcome busy rule**: a busy segment ends only where the wire is zero on every input under outcomes all-0, all-1 and seeds 1 and 2 (the single-outcome rule broke the outcome-1 paths); register wires keep their label in their first and last segment; first fit by start time | `tools/inv_i39_relabel.py:30` (`segments`), `:74` (`relabel`); `tools/invsqrt_pp_width.py` (true peak) | our `tests/liveness.py` measures the peak; this pass **realises** it. Add it as `passes/relabel.py` | WP3 R1 needs exactly this step after an early HMR |
| T9 | **HMR-early + X-pair peephole** | `tools/r63_inv_ghost_early.py`, `tools/inv_i39_xpair.py`, `tools/invsqrt_pp_links.py` (asap=1) | cheap passes before relabel | width only |
| T10 | **Retained products with hopping holders, relaxed last op** (CX h h'; CX h' h moves a held product to another free wire) | `tools/invsqrt_pp_hop.py`, `tools/invsqrt_fc_s7hop.py`, `tools/invsqrt_pp_hold.py`, `tools/invsqrt_pp_links.py` | our evo retention (method D) used fixed holders only | evo41 audit found every TB recompute span at occupancy 39 = Q, so this is closed on TB39 as is, but it is a generator pass for new designs |
| T11 | **Public rewrites c2 / c3** (equal-product CCX pair through a zero wire; CCX -> HMR + CZ) | `tools/invsqrt_pp_pubpass.py`, `tools/invsqrt_pp_pubrw.py:191` (`assign_c2`) | pass | already at fixed point in TB39 |
| T12 | **T fold**: a T-type Z_POW whose wire function equals or complements that of a generic rotation is deleted and its angle added (-1 T) | `tools/invsqrt_fc_s7tmerge.py:26-62` | pass | TB39 has 3 T left; already applied |
| T13 | **Split debt (R91)**: a coin's repair block replaced by Clifford pieces after its HMR and after a later Toffoli, with the debt spec named by text (survives renumbering) | `tools/invsqrt_fc_s19r91pass.py`, `tools/r91_inv_step_build_patch.py`, `r91_inv_step_build_exact.py` | pass; their cfg format `r91_splitdebt` | -22.5 a shot in TB39 (1401.87 -> 1379.37 incl. the coin's own repair) |
| T14 | **Span emission**: an AND program emitted without recomputation on few wires, wires holding XOR combinations of gate values (COMPUTE / INTO / ERASE on the span) | `invsqrt_fc_s8spanemit.py:85` (`search`), `:164` (`emit_span`) | emitter for table / rebuild programs at a width budget | matches our chem finding "T = word span dim"; reusable for invsqrt tables |
| T15 | **Several narrow adds into one target merged into one forward pass** (shared MAJ ANDs; merged carry = XOR) | `invsqrt_fc_s8m3.py:223` (`merge`) | stage-level fusion | — |
| T16 | **Min-AND SAT in a staged shape** (k_s gates per stage, I_s temporaries -> width = max I_s); multi-output min-AND | `tools/inv_i39_ssat.py`, `tools/invsqrt_fk_minandm.py:35`, `tools/invsqrt_fl_minand.py:30`, `tools/invsqrt_fc_s19stage.py` | our `codesat2.py` / pysat tools cover single programs; the **width-constrained template** is new | rebuild programs under a wire cap (q18: 6 ANDs) |
| T17 | **Exact integer model of the root-and-divide family with every knob open + fast max-min-margin angle LP** | `invsqrt_sw_model.py:92-498` (`product`, `divide`, `word_of`), `:708` (`lp_fast`); numba optional | M1 sweep engine: price a design (word, margin, rotation cost) in seconds without emitting | M1 |
| T18 | **Self-consistent division with per-row higher-order corrections**, grouped non-restoring higher-order stage (telescoping rounding) | `invsqrt_fc_g8.py:75` (`corr_spec`), `:426` (`st_div1`), `:565` (`st_divL`); `invsqrt_fc_gnr.py` | design reference for new stages | the arithmetic that lets Family C reach Q39 |
| T19 | **Measured-value relations**: affine relations among wires derived on samples and then used to clear wires by CNOT (`derive_relations`, `gf2_affine`, `apply_relations`) | `invsqrt_fc_g8.py:1392`, `:1425`, `:709` | generator-side version of T6 | — |
| T20 | **Retire / rebuild of word bits by exact min-AND programs** (digit 23: X-measure after its last reader, rebuild by a 3-AND program, k=2 UNSAT) | `invsqrt_fk_w24ret.py`, `invsqrt_fc_g8.py:973` (`_retire_digit24`), `:988`, `:1573` (`_make_rebuild_r63`), `:1763` (`_lend_wires`) | same pattern as our E18, but priced per bit by SAT | — |
| T21 | **Zero-supported butterfly normaliser** (19 ANDs + 34 CSWAP vs the barrel's 26 + 58) | `invsqrt_fc2_patch_norm.py`, `invsqrt_fc2_lanes.py:27` | stage NORM | — |
| T22 | **Ring endpoint router for any N, with hold ILP** (5 controlled reflection stages, walk, wrap features) | `invsqrt_fk_epN.py:141` (`emit_ring`), `:421` (`best_net`), `invsqrt_fk_ringN.py`, `invsqrt_fk_rteval.py` | stage END | — |
| T23 | **Virtual guard**: a guard bit that is a known XOR of other wires is cleared by CNOTs between its reads and lent to the game (C + 1) | `invsqrt_fw_m7gv.py` | pass inside games | same family as T5 |
| T24 | **Two-file exact checker** (base vs new on all inputs, 4 outcome modes, phase equal) | `tools/r63_inv_ghost_chk.py`, `tools/r91_inv_step_width.py` | our `tests/boundary.py` / `tests/sim.py` already do this; adopt the 4-mode rule (outcomes 0, 1, seeds 1, 2) | robustness |

### 2c. Recommended plug-in order for `src/gen_invsqrt`

1. **`--base tb39`** (sibling `base_tb39.py`, vendor `build/gen/vendor/thembones_inv`): rebuild c639a045 byte for
   byte in our venv. This is the parity milestone the plan calls M0b, and it qualifies for the prize.
2. **Expose the knobs** as `params`: `I39_CAPS`, `FCGEN`, cfg `cap`, `m`, `F1`, `fe`, `tk`, `bt`, `sched1/2`, `h1c`,
   `r91_splitdebt`, S5LEND.
   - Probe: emit with `I39_CAPS=H1=38,DIV1=38,DIV2=38,END=38` (emit only, about 7 min) and record which stage
     refuses the cap. This is the cheapest exact map of where a 38th wire is needed.
3. **Price Q38 per block** with T3 `game_price(n, C-1, ...)` against `game_price(n, C, ...)` for every undo block
   (the cfg lists the shapes), then add T5/T6/T7 candidates at each op at width 39 (the `inv_i39_*` tools did this
   for 40 -> 39).
   - Go if the total extra is < 42.5 Tof-eq a shot.
4. Write our own passes from T6, T7 and T8 (our code from their design; credit ThemBones) so that they also run on
   our own stages.

---------------------------------------------------------------------------------------------------------------------

## 3. DQI: what a `gen_dqi` would be built from

- **Chain** (`TB/dqi/README` section, `record/best_q31zc14_repro901_zd20.txt` line 1):
  - kit `kv_unfused5` (353 files; `research/production/selected.py` decides what is installed).
  - It runs with `DQI_INT_EXT`, 29 monkeypatch modules installed in order:
    `dqi_int_tail901, dqi_zn_pdl2, dqi_zn_kpark, dqi_zn_alias, dqi_int_aliaslog, dqi_z2_pdr, r46_dqi_syn_tail, r46_dqi_ext_fgret,
    r48_dqi_ret2_lateflag, dqi_int_root4, dqi_int_merge49b, dqi_int_zpk2, dqi_int_kcg, dqi_int_mhr, dqi_int_zcache, dqi_int_rinvc,
    dqi_int_iicache, dqi_dq3_npair, dqi_dq3_w901, dqi_dq3_hflag, dqi_dq3_kpn, dqi_dq3_inv24, dqi_dq3_om36, dqi_dq5_c12, dqi_int_div6k,
    dqi_dq5_c12n3, dqi_int_fdots, dqi_int_prek, dqi_int_mon1`.
  - Run settings: `B5_ZP_ORACLE=z9C_oracle.json B5_ZP_DEFER=1 B5_ZP_DOOM=1 B5_ZP_BELADY=1 B5_ZP_VICTIMS=1 B5_ZP_MAXGAP=100`.
  - Driver: `tools/sh/dqi_int_zc5b.sh`. Documented resources: 2 cores, about 40 min.
- **Not proven**: file A has never been rebuilt from the chain (one run, zd20). Two more facts:
  - The pair check needs parent zd9's file A (693 MB, not shipped).
  - The build itself does not need it.
  - Rebuilding file A ourselves is therefore the first `gen_dqi` milestone. It needs the DQI verifier lock and
    ulimit -v 16 GB (evo41: 12 GB fails with bad_alloc).
- Techniques not in our 890-Q (ozertuu) line, now all part of P29's DQI:

| technique | where | note for us |
|---|---|---|
| **K(2,n) fused dots**: two dot products of one n-word vector, done as one bilinear scheme over GF(8) lifted through the 7 points of P^1(GF(8)): 154 / 224 / 308 rank-one terms vs 168 / 252 / 336 (2n K-products of 42 ANDs) | `TB/dqi/tools/r81_dqi_fold_dots.py`, `dqi_int_fdots.py`, tables `r81_dqi_fold_k22_K154.txt`, `r81_dqi_fold_k23_K224.txt`, `r81_dqi_fold_dots2x4_K308.txt` (format "na nb nc R" then hex masks) | relevant to our open "GF(2^12) multiplier < 42 ANDs" lever: the sharing across products, not a single product, is what pays (-14 / -28 / -28 a block) |
| **runops 2xn kernel** (the same tables applied to the kit's `pre` op list via a planner that buffers maximal 'm' runs) | `dqi_int_prek.py:75-169` (`gmul`, `check_terms`, `emit`) | — |
| **Seed tool for fold / star / modm / outer kernels** (Toom at chosen points, Karatsuba, schoolbook) + exact checks; flip-graph refinement in `dqi_dq6_flip.c` | `r81_dqi_fold_seed.py:1-592` (public mathematics: Kauers-Moosbauer flip graphs, Arai-Ichikawa-Hukushima plus transitions) | **`dqi_dq6_flip.c` is not shipped**: write our own flip-graph walker if we reopen the GF lever |
| **Two-pass trace + oracle parking (Belady)**: pass 1 records every 12-wire test on a call clock; pass 2 evicts "doomed" parks at once, at the cap evicts the park whose next test is furthest, and defers clears to the next test (HMR now, CZ repay at the next test: -11 / -22) | `dqi_int_zpk1.py`, `dqi_int_zpk2.py:100-351` (`next_use` 112, `evict` 178), oracle `TB/dqi/kit/z9C_oracle.json` | **generic generator technique**: emit twice and use future knowledge for hold / evict decisions. Transfers to invsqrt holds (T10) and to Q38 lending (T5) |
| width-adaptive form choice: a kernel picks its cheapest form by `CEIL - live` at the call (cached inverse 184 -> 179/183/181 at space 37/36) | `dqi_dq3_inv24.py`, `dqi_dq3_om36.py`, `dqi_dq3_kpn.py` | same idea as invsqrt per-stage caps; needed in any width-capped generator |
| div6k: subnorm rebuilt at 14 ANDs where one wire is idle (the 15th rank-one term recovered by a CX copy + del_and) | `dqi_int_div6k.py` | idle-wire trade, -1 a division |
| mon1: monic order at level 1, with gap routing repaired by an F-controlled scaling | `dqi_int_mon1.py` | — |
| inv17map3: carry patch sites to a file of another recipe by longest-common-subsequence matching of call frames | `dqi_int_inv17map3.py` | **content-match splicing by call-frame LCS**: a better version of our own splice matching |
| re-roll tickets (one trailing INFO_TAG changes the public draw only) | `tools/midprize_nb_reroll.py` (standard library only) | public-LB only; private draw unaffected |

---------------------------------------------------------------------------------------------------------------------

## 4. Chemistry: what a `gen_chem` would be built from

- Present: loader engine and compilers.
  - `TB/chem/tools/chem_own_engine.py` (1,697 lines): product plans per ANGLE_k, priced exactly by linear matroid
    parity through Lovasz's randomized rank (`gf_rank` 259, `_extract` 349).
  - Also present: `chem_ld2_*` (29 files), C4 builders (`chem_c4_*`, 14 files), the R86 group-4 / S5T tools
    (`r86_chem_g35_*`), R89 dead-cell cascade, and the Kauers-Moosbauer flip census for loader decompositions
    (`chem_c4_flips.py`).
  - Rounding with refit (`chem_rk7_round.py` 1,758 lines with general GF(2) relations; `chem_wr7_round.py` 1,715
    lines with wire hooks on bits 0 and 1).
  - Exact word gauges (`chem_loaders_gauge.py`: 75 moves a row, theta -> theta + pi / -theta / pi - theta;
    `chem_lens_gauge.py`: crossing +-pi/2 as an exact half-turn gauge move during rounding).
  - GPU fit (`chem_own_fit.py` with a flat-row penalty; JAX/optax, 41 files).
- Missing: the entry `chem_c3_entry_raw.py`, the channel gauge `lead_gauge.py` and the table steps
  `chem_rk7_table7c.py` / `chem_wr7_table7c.py` (README section "Chemistry", items 1, 3 and 4).
- Not reproducible: the fit race and the loader search seeds (the files are pinned as data).
- almondlabs shows **+0.022 % from the continuous fit alone**, with no fit code. For our own `gen_chem`, the
  continuous objective is the most open lever:
  - their per-pool O(46) gauge with exact Givens L1 breakpoint sweeps;
  - their HF custom-VJP augmented-Lagrangian step that spends the error slack.
  - This needs only numpy/scipy (L-BFGS-B), no GPU.

---------------------------------------------------------------------------------------------------------------------

## 5. Levers (estimated value; evidence)

| lever | value | evidence / next step |
|---|---|---|
| L1 adopt almondlabs chem | chem -56,831.7 (-0.0223 %), score +0.0074 % (31.6816) | notebook cell 14 stored verifier output (both salts PASS, error_1 19.99988 mHa, error_2 19.99990 mHa, E_gap 3.9149087 > 3.914898). Lead: materialize from TB set + embedded data, `local_cv.py --tasks chem` |
| L2 `--base tb39` byte-exact rebuild in our venv | 0 units, unlocks every lever below + prize eligibility | numba optional; TB record 1,088 s; manwithacat independent rebuild. Sibling `base_tb39.py` in progress |
| L3 Q39 -> Q38 on Family C | up to -1,616.8 units (-2.56 % invsqrt, +0.87 % score) if dC < 42.5 Tof-eq a shot | tools exist (T3 price, T5 lend, T6 squeeze, T7 smallfn, T8 relabel, `I39_CAPS` probe, the `inv_i39_*` campaign 40 -> 39). Unknown: per-block wire price. First step: the `I39_CAPS=..=38` emit probe + `game_price` table (exact, cheap) |
| L4 own continuous chem fit (per-pool O(46) gauge + Givens L1 sweep + aug-Lagrangian slack spend) on the almondlabs point | unknown; almondlabs got -0.022 % from TB's point; the next step is likely smaller | numpy/scipy only; lead_gauge is missing, so it must be our own code |
| L5 two-pass oracle (Belady) hold/evict in our generator | unknown; enabling | DQI zpk2 shows the pattern is exact (only the order changes) |
| L6 GF lever: flip-graph walker for K(2,n) / single-product schemes | +0.28 %/AND (AGENTS §6 estimate) where it applies; TB already took K(2,2)/K(2,3) | TB seed tool + table format; the flip C code is missing |
| L7 rebuild DQI file A from the TB chain (gen_dqi M0) | 0 units, prize eligibility for DQI | about 40 min, 2 cores, numba imports (fallback unknown), ulimit 16 GB, DQI lock |

## 6. Closed / not useful
- Syed v13 44Q builder: not released (dataset unchanged since 11-15).
- manvenderraparia LP scripts: not in our copy, and TB angles are already LP-optimal.
- kickmix_engine: binary only.
- maoxin/K6 lineage rules (WP3 R1-R5): not needed for the TB base. R1 (early HMR + interval colouring) is
  exactly TB's T8 + T9.
- New kernels mzishran, areebbb, pablodiegoo, mizeroluckygall: no generator code with gains.

## Credits
team ThemBones (danishlynxthembones, Danish Ali): Apache-2.0 generators, upstream Syed Asad Ali (invsqrt, DQI, dfthcsos),
Atakan Aldemir and co-credited authors (DQI bundle), James Day (jday96314, QuantumAI-archive); almondlabs (chem 31.68159);
manwithacat (Voodoo, disclosures, kickmix_engine); Ali Haydar Ozdag (ahoirg, K6); manvenderraparia (LP refit); mizeroluckygall.
