# gen_chem — dfthcsos (chemistry) generator

Builds the whole `dfthcsos/` part (15 `angle_k_*.kmb` loaders + `submission.npz`) from pinned public inputs and
runs the official verifier.

    flock -w 3600 /tmp/claude-1000/heavy1b.lock bash -c "ulimit -v 8388608; OMP_NUM_THREADS=4 \
      .venv/bin/python src/gen_chem/build.py --target p30 --out build/gen/gen-chem/out"
    .venv/bin/python src/gen_chem/tests/test_gen_chem.py

Output: `<out>/pf/dfthcsos/` (+ `invsqrt.kmb`, `dqi.kmb` symlinked from `build/sub/P30/pf`), `<out>/report.json`,
`<out>/weights.npz`. Wall time: see `build/gen/gen-chem/NOTES.md` (about 4 threads, under 8 GB).

## What is computed and what is an input

| array / file | source |
|---|---|
| `angle_k_{0-4,8-14}.kmb` | ThemBones `chem/loaders_kmx/*.kmx` (input) written by kickmix's kmb writer; byte-equal to P30 |
| `angle_k_{5,6,7}.kmb` | almondlabs notebook `CHEM_REPLACED_LOADERS_B85` (input circuits, decoded with json + ast; byte-equal to P30) |
| `angle_words` | **computed**: recovered from the 15 loaders by the official simulator (`recover_words_from_circuits`) |
| `U` | **computed**: the decoded two-body unit vectors of the words (the verifier only checks its shape) |
| `W`, `H2_I` | **computed** by `fit.py` from the ThemBones set start point (input `tb_set_submission.npz`) |
| `H1_I`, `Hsym_lower` | the verifier's packaged fixed shifts (`load_fixed_shifts`, the verifier replaces them anyway) |
| `tree_edges` | ThemBones set (input) |

The almondlabs `CHEM_W_B85` / `CHEM_H2I_B85` weight arrays and `CHEM_WORD_PATCHES` are **not read**. Inputs are
pinned in `build/gen/vendor/gen_chem_inputs/MANIFEST.sha256` (checked at start).

## Weight computation (`model.py`, `fit.py`)

- `model.FastModel`: the verifier's closed form for fixed words without the N^4 tensor
  (`M_rs = (U_r U_s^T)^2`, `K_r = (bb|b'b') + (s_b + s_b')/2`), error_2 evaluated as reference value + exact
  difference terms (the direct form cancels 1e4 -> 4e-4 and its 1e-12 noise breaks L-BFGS line searches).
  Agrees with the official numpy evaluation to 1e-16 (error_1), 5e-12 (error_2 direct), 1e-14 (lambda_eff).
- `fit.refit`: min lambda_eff s.t. error_1, error_2 <= 0.02 - 3e-11, E_gap >= floor + 2e-10. PHR augmented
  Lagrangian, L-BFGS-B on the split `x = p - n` (p, n >= 0) so the L1 terms are smooth, rho capped at 1e7,
  Gauss-Newton projection onto the gates after every outer step.
- `fit.givens_sweep`: exact pairwise Givens L1 sweep of the O(C) column gauge of `[W; H2_I]` per pool (keeps
  every Gram invariant: error_1, error_2, E_gap, sum lambda_j).
- Schedule: rounds of (gauge, refit) from the ThemBones point; every candidate is re-checked with the official
  numpy evaluation; the best gate-passing one is kept.

Credits (ideas, re-implemented, no code copied; all Apache-2.0): almondlabs (augmented-Lagrangian refit that
spends the error slack; per-pool gauge with exact Givens L1 sweeps), arsen123 (exact pair breakpoint optimizer),
manwithacat (refit alternated with the gauge), ThemBones / danishlynxthembones (table, words, loaders, set),
the hosts' verifier (closed form).

## Own loader compiler (`loader_compile.py`, `gf2.py`, 2026-11-21)

    .venv/bin/python src/gen_chem/build.py --target p30 --loaders compile --out build/gen/gen-chem-loaders/out \
        --reuse-weights build/gen/gen-chem/out/pf/dfthcsos/submission.npz
    (cd src && ../.venv/bin/python -m gen_chem.loader_compile <npz with angle_words> <out dir>)   # loaders only
    .venv/bin/python src/gen_chem/tests/test_loader_compile.py

`--loaders compile` writes all 15 `angle_k_*.kmb` from the word table with our compiler; `--loaders hybrid` keeps,
per loader, the pinned circuit when it has fewer Toffolis; `--words tb` takes the ThemBones set's `angle_words`
instead of the words recovered from the pinned loaders. Deterministic (fixed seeds, recorded in `report.json`).

How a loader is compiled (address a = l + 16 h, 4 low bits, 7 high bits; full description in the module
docstring):
- output kernel: c with c . f_k = 0 everywhere. One pivot bit per kernel vector is not loaded; it holds c . z during
  the circuit and is completed by CX at the end. When c . z depends on l only (the set's bit5 xor bit6 helpers:
  x0x1, x0x2, x1x2, x0x3, x1x3) it is a free low form ("wire").
- caches with measurement uncompute: the full 16-dim low-function space (6 ANDs with the wires, 11 for k0) and
  the full high-function space on h <= 76 (69 standard monomials).
- mixed tensor T = sum_i y_i(l) (x) G_i(h) over a low basis chosen by matroid greedy (smallest slice ranks),
  outputs projected to the mixed output span D. Coordinates are cut into blocks; features = rank-one y (x) e in the
  block's relation-perp space (all per-slice relations + r seeded extra relations, or all relations); two features
  with the same e share one Toffoli, CCX(u1 + s2, u2 + s1 -> e). The residual is low-only + high-only per output,
  checked exactly on all 1219 addresses, and written with CX.
- per loader the cheapest of `DEFAULT_OPTIONS` (slices, 3-blocks with all relations, 4-blocks with r = 11..15,
  5-blocks r = 10) is kept.

Measured (P30 words): see `build/gen/gen-chem-loaders/NOTES.md` (per-loader table). The compiled family is correct
(official simulator, both passes) but costs more Toffolis than the pinned public loaders (ThemBones' relation /
matroid-parity search engine, 20 cores x 3 h per table); see the notes for the gap per loader.

Own weight start (`init_weights.py`: Gram least squares + PSD truncation): far from feasible (err1 41, err2 0.09,
lambda 1394) and the AL refit does not recover from it, so the fit still starts from the ThemBones weights.

Credits for the loader ideas (descriptions only, no code or data read by the compiler; all Apache-2.0):
marculera ("plans priced by matroid parity", notebook text), maoxin123 (block/relation yardstick), ThemBones /
danishlynxthembones (`chem_own_engine.py` docstring: cells, relations, features, pairing), almondlabs (recompiled
loaders as a reference count). The bit5 xor bit6 helper structure is read from the words themselves.

## Vendored ThemBones loader tools under dziyanavalenta's deterministic driver (`dziy_loaders.py`, 2026-11-22)

    flock -w 7200 /tmp/claude-1000/heavy1b.lock bash -c "ulimit -v 8388608; cd src && ../.venv/bin/python -m \
        gen_chem.dziy_loaders WORDS.npz SUB.npz OUT --cores '12 13 14 15 16 17 18 19 20 21 22 23'"   # ~22 min
    .venv/bin/python src/gen_chem/build.py --target p31 --words p31 --loaders dziy \
        --reuse-weights build/sub/P31/pf/dfthcsos/submission.npz --out OUT [--dziy-run EARLIER/run]
    .venv/bin/python src/gen_chem/tests/test_dziy_loaders.py [--run]

- Source: Kaggle dataset dziyanavalenta/q2026-v154-chemistry-generator (Apache-2.0), vendored unmodified in
  `build/gen/vendor/dziy_chem/` (MANIFEST.sha256, VENDOR.txt): 303 ThemBones chem tools (byte-identical to the
  ThemBones generators dataset), dziy's 757/exact driver (generate_exact.sh, assemble_exact.py, check_loader.py,
  PATCHES.md), licences, and the ThemBones s108 table for the reproduction check. Not vendored: their numba/llvmlite
  wheels and kickmix.so (we use our numba 0.67 on hy3d-venv python 3.11 for generation, data/kickmix for checks).
- `dziy_loaders.py` re-implements setup_exact.sh's patches P1-P6, P8 on a scratch copy (asserted counts), copies the
  driver with 3 textual changes, runs it with VERIFY=0. No circuit, plan or loader blob is read: inputs are the
  words (angle_words, tree_edges, U's shape) and, for assembly only, the weights npz.
- Routes (fixed scans and seeds): k0 group engine with C-4 closure; 30-output loaders r58 vpad + chem_c3_bsrun.sh
  (basis search, stage A, R62 bilin, S5); wired loaders chem_c4_loader2.sh (C4_DROP=1, 7 pair scans, 4 annealer seeds
  x 300,000 steps). Pick = fewest static Toffolis among candidates checked on every address.
- Measured on the P31 words (goodpjw2008 table): 3493/pass (k0 267, 30-output 252, 24-output 223, 23-output 219),
  chem 256,258,490.043 with the P31 weights (P31 maoxin loaders 3375/pass, 251,774,061.476; our loader_compile 3709,
  264,467,274.538). Details: `build/gen/gen-chem-dziy/NOTES.md`.
- With TB's own dead-word lever (chem_c4_chain.sh '13:dead23 14:dead23' and '8:dead23 9:plain24', not part of the
  published route): 3487/pass, chem 256,030,468.251 (commands in the notes; not yet a dziy_loaders mode).

Credits: team ThemBones (Danish Ali, danishlynxthembones): the loader tools; Quantum 2026 / Diana (dziyanavalenta):
the deterministic driver and patch set; numba (BSD-2) at run time. All Apache-2.0 except numba.

## Refit on any loader family (`--loaders family`, 2026-11-23)

    .venv/bin/python src/gen_chem/build.py --target p32 --loaders family --family DIR/dfthcsos \
        --start DIR/dfthcsos/submission.npz --max-minutes 50 --out OUT

Copies the 15 loaders of DIR (binary kmb bytes kept), recovers their words and refits W / H2_I from `--start`.
Public loaders and a public start table: score use only, not prize-eligible. On the goodpjw2008 33.17029 table
(maoxin123 3,357-T loaders) the refit does not move lambda_eff (46.917982145460; build/gen/p32-chem/NOTES.md).

## Eq. 72 compliant family: full XOR oracles (`xor_build.py`, `xor_family.py`, `free_cells.py`, 2026-11-23)

    flock -w 7200 /tmp/claude-1000/heavy1.lock bash -c "ulimit -v 8388608; cd src && ../.venv/bin/python -m \
        gen_chem.xor_build ../build/sub/P32/pf/dfthcsos/submission.npz OUT --extra ../build/sub/P32/pf/dfthcsos \
        --seeds 0 1 2 3 --workers 8 --verify"          # ~30 min on 8 cores
    .venv/bin/python src/gen_chem/tests/test_xor_own.py

SCORING_README "What a submission must do" (paper Eq. 72) asks every ANGLE_k to map |a>|z> -> |a>|z ^ delta[k,a]> for
EVERY z; the verifier only feeds the chain value, and every public 7-bit family (P32 too) reads the previous batch
through the "wires" z_j5 ^ z_j6 (= a low monomial on the chain). Compliance is judged by `tools/chem_xor_check.py`
(`tools/local_cv.py --chem-xor`, FULL_XOR_OK) and `tools/chem/angle_xor_check.py` (static proof, PROVEN 15/15).

| piece | what it does |
|---|---|
| `loader_compile.LoaderCompiler(..., address_only=True)` | no word bit is ever a control (wires off: 11 low ANDs instead of 6); kernel pivots and CX word->word aims stay (z-linear). 128 qubits. |
| `loader_compile.LoaderCompiler(..., row76="span")` | the 13 missing cells of row h = 76 (1219 = 76*16 + 3) are completed as a combination of the mixed rows h < 76 instead of affinely in (l0, l1): mixed output span 27 -> 23/24 (wired), 35 -> 30 (k0). Default stays "affine" (older builds reproduce). |
| `free_cells.py` | exact Givens-decode monomials, dead cells (2400 on the P32 table), sign gauge (75 dims/address, 32 of them bit-6 only), `separable_relations`, `mixed_dim`, `solve_relations` (dead cells as GF(2) unknowns for wanted delta relations) |
| `xor_family.py` | per slot the cheapest candidate loader that is z-linear (static proof) and loads delta_k (simulated at z = 0, all addresses); compliant loaders do not depend on the previous slot, so any per-slot mix is compliant |
| `xor_build.py` | own address-only grid (10 options x seeds, process pool) -> xor_family with `--extra` dirs -> pf with P32 invsqrt / dqi -> optional official CV + both compliance tools |

Measured on the P32 table and weights (build/gen/xor-own/NOTES.md): see the table there; P32's own angle_k_0 is the only
public loader that is already compliant and is taken for slot 0.

## Dewire: chain loaders -> address-only XOR oracles (`dewire.py`, 2026-11-23)

    cd src
    ../.venv/bin/python -m gen_chem.dewire dewire FAMILY_DIR OUT_DIR [--words NPZ] [--ks 0-14]
    ../.venv/bin/python -m gen_chem.dewire k0table NPZ K OUT.npz          # batch 0 := delta[K], for the dziy k0 route
    ../.venv/bin/python -m gen_chem.dewire family OUT --npz NPZ [--pf PF] SPEC...   # K:DIR:copy | K:DIR | K:KMX:dewire0:TABLE
    ../.venv/bin/python gen_chem/tests/test_dewire.py      # 1 s

| piece | what it does |
|---|---|
| `decompile` | symbolic GF(2) run of a loader: atoms = const, 11 selection bits, one per distinct AND; a control's z-part is replaced by its chain value (every competitive family reads z only through the 5 wires z_j5 ^ z_j6 = low monomials, so this adds 1 AND per wire); duplicate / span-dependent ANDs merged; outputs checked exactly against delta[k] |
| `emit` | fresh address-only circuit: leaves straight into the word fan-out, caches (grouped when only read together) on workspace qubits from definition to measured uncompute (HMR + CZ of the control forms, carriers built in place); raises when caches > 82 (128 - 11 sel - 35 words) |
| `k0table`, `build_family` | delta[k] as batch 0 of a copy of the table (the dziy k0 route on it gives an address-only loader for slot k); per-slot assembly of a compliant family |

Measured (build/gen/xor-dziy/NOTES.md, P32 weights): dziy wired loaders dewire to chain + 5 (224 / 228 / 222 with the
dead23 chains) at 125 qubits; the dziy k0 route on delta[k] gives 268 for the kept slots 1, 5, 7, 11 (the kept route
needs 86 caches, P32's maoxin loaders 87 / 85: over the cap). Best family (P32 angle_k_0 + k0-route kept + dewired
dziy dead23 wired): 3,579 T/pass, chem 259,526,349.058, PROVEN 15/15 and FULL_XOR_OK, official verifier PASS.

## Open

- **The compiled loaders are not yet as cheap as the pinned ones** (see the notes). Next step: a relation engine
  that keeps adding relations while an exact (matroid-parity) pairing stays perfect, instead of random relations
  with greedy pairing.
- **Loaders are not compiled from the words** (pinned mode, still the default). The ThemBones loaders come from randomized loader searches whose
  seeds are not on file (their README: "Not rebuilt"); almondlabs ships its 3 recompiled loaders as data and no
  compile code. A loader = AND products of address forms + a GF(2) output layer; a compile-from-words for a
  fixed product plan (re-solve the output layer from the words) would make the word-dependent part ours, the
  product plan would still be an input. Not done here.

## Table-side levers for the compliant loaders (`cap_table.py`, 2026-11-23)

    cd src && ../.venv/bin/python -m gen_chem.cap_table report ../build/sub/P32X/pf/dfthcsos/submission.npz   # 5 s
    cd src && ../.venv/bin/python -m gen_chem.cap_table merge NPZ SRC DST OUT.npz [--positions 01234] [--weighted]
    .venv/bin/python src/gen_chem/tests/test_cap_table.py      # 4 tests, ~10 s

Prices word-table changes that would add separable relations to the deltas (fewer mixed outputs, so a cheaper
address-only loader under the 93-function cap) and checks the exact free choices.

| piece | what it does |
|---|---|
| `wsep` | exact weighted separable fit of a 1219-address bit function: min over all 2^16 low x 2^77 high fixes (free cells weight 0) |
| `bit0_classes`, `boundary_perms` | bit-0 classes (pairwise separable XOR), batch groups, rank of the class reps, best of the 120 relative position permutations per boundary |
| `merge_cost`, `merge_table`, `damage_weights` | LSB moves (w ^ 1: keeps the wires and the bit-1 parity relations) that merge two neighbouring groups, unweighted or damage-weighted; dead cells written for free |
| `relation_moves` | live moves a bit-1 parity relation at a slot needs after dead words |
| `swap_classes` | exact address-permutation freedom (pool-internal / one-body permutations keep every metric): classes of addresses a swap may exchange without breaking a relation |

Measured on P32X (`build/gen/cap-table/NOTES.md`): 25 independent bit-0 classes (no position permutation or column
order helps), no dead-cell relation at any slot (optimistic bound), all swap classes singletons, and every merge lifts
err1 / err2 to 0.6-2.2 / 0.16-0.44 at the base weights (a boundary is worth +0.59 % lambda, about 5e-5 of error).
All table levers on this table are closed; P32X stays the best compliant family.

## 3|8 re-timing of maoxin's kept loaders under the cap (`retime38.py`, 2026-11-23)

    cd src && for k in 1 5 7 11; do ../.venv/bin/python -m gen_chem.retime38 ../build/sub/P32/pf/dfthcsos/angle_k_$k.kmb \
        ../build/sub/P32X/pf/dfthcsos/submission.npz $k ../build/gen/cap-mixed/out/angle_k_$k.kmb; done      # 2 s each
    cd src && ../.venv/bin/python -m gen_chem.xor_family ../build/sub/P32X/pf/dfthcsos/submission.npz \
        ../build/gen/cap-mixed/fam/dfthcsos ../build/gen/cap-mixed/out ../build/sub/P32X/pf/dfthcsos
    .venv/bin/python src/gen_chem/tests/test_retime38.py      # 3 tests, ~3 s

maoxin123's 30-output loaders (P32 k1/5/7/11, 240 CCX, chain-dependent through 3 wires) are a 3|8 split engine:
low' = address bits {0,1,2}, high' = (bit 3, h) (153 columns); every cache is a pure high' function, every product is
(y + A)(y' + B) with A, B in a sliding window of 81 high' caches. A compliant loader needs the 4 low' ANDs in the
workspace, so the window must shrink to 78. `retime38` keeps maoxin's products and follows maoxin's windows through
a codim-3 sub-window `W_p cap ker(Phi)` (`Phi` = 3 functionals vanishing on the free functions and on both controls
of every product of a run; 2 runs suffice). In 3|8 every coset of a large window is one AND away and every release
is free (phase = quadratic form over the remaining window, CZ / Z only), so the re-timing costs only +6 creations.

| piece | what it does |
|---|---|
| `trace` | truth-table run of the chain loader (wires = chain value): product controls, maoxin's live high' window per product, first workspace ANDs, final release order |
| `split`, `h2tt`, `l2tt`, `Elim` | 3|8 geometry; GF(2) span with the canonical (linear) residual |
| `Retimer.choose_runs` | longest Phi runs (binary search), first run scored by its rank on the reachable first flag, last run vanishing on maoxin's last 24 released contents (releasable flag) |
| `Builder` | emits: 4 low' ANDs, the first flag (maoxin's first 78 caches), per product release/rotate and one-AND coset creation, the products, the final releases |
| `solve_outputs`, `render` | exact re-solve of the output layer (fan-out of every AND, low' / selection parts) on 1219 addresses |

Measured (`build/gen/cap-mixed/NOTES.md`): 246 CCX, 128 qubits for each of k1/5/7/11 (P32X: 268). Family
`build/gen/cap-mixed/fam` = P32X with these 4 slots: 3,491 T/pass, official PASS chem 256,182,035.290 (-1.289 %),
FULL_XOR_OK, angle_xor_check PROVEN 15/15; score 32.80693 -> about 32.949. Does not apply to the 24/23-output
loaders (maoxin's wired loaders are 4|7 with dense mixed caches; no one-AND cosets there).

## Wire absorption: the source's own schedule inside 128 qubits (`cap_pebble.py`, 2026-11-23)

    cd src
    ../.venv/bin/python -m gen_chem.cap_pebble family ../build/sub/P32/pf/dfthcsos ../build/sub/P32X/pf/dfthcsos/submission.npz OUT --ks 1,5,7,11
    ../.venv/bin/python -m gen_chem.xor_family ../build/sub/P32X/pf/dfthcsos/submission.npz PF/dfthcsos ../build/sub/P32X/pf/dfthcsos OUT
    ../.venv/bin/python gen_chem/tests/test_cap_pebble.py      # 10 s

`dewire` re-emits a plan atom by atom and needs (11 + caches) <= 93 live z-free functions; P32's maoxin loaders need
98 because their packing is rank-level (qubits hold sums of ANDs). `cap_pebble` keeps the source's gates and
contents instead and removes only the wire qubits where there is no room:

| piece | what it does |
|---|---|
| `rewire` | word j's bit-6 qubit (z5 ^ z6 after the leading CX) -> a virtual qubit W_j holding m_j = x_a x_b (exact at 128 + #wires qubits) |
| `Absorber.sim` | error model: our qubit = rewired qubit + E^j m_j; CX transports E, HMR / Z get a free CZ(x_a, x_b) fixup, CCX / CZ controls need E = 0 -> GF(2) rows on the unknown errors at a window start |
| `Absorber.plan` | per wire: physical while an idle qubit exists, phantom in between; maximal windows; a window start re-sets the errors with 1 Toffoli (m_j into an idle qubit, CX fan-out, measured uncompute), 2 without an idle qubit |
| `Absorber.emit` | source gates (bits renamed unique), injections, extra fixups (deferred to affine selection points), carrier blocks built on a wire moved onto one of their sources |

Measured (build/gen/cap-pebble/NOTES.md): P32 kept slots k1/5/7/11 240 -> 258/258/259/258 at 128 qubits (P32X: 268);
wired slots 217 -> 257 (P32X 228, not used). Family P32X + these 4 = 3,540 T/pass, chem 258,044,210.002, FULL_XOR_OK,
PROVEN 15/15. Every window holds about 32 CCX (82 unknowns, rank-limited); the error basis does not matter.

## Own 3|8 compliant loader engine from the words (`engine38.py`, 2026-11-24)

    cd src && ../.venv/bin/python -u -m gen_chem.engine38 WORDS.npz K OUT.kmb [--tries 400] [--late L] [--json R]
    .venv/bin/python src/gen_chem/tests/test_engine38.py [--full]      # fast ~1 min; --full compiles k1 (~20 min)

Input: only `angle_words` and the slot k (no public loader circuit or product plan). Output: an address-only
(z-linear) XOR oracle for delta[k] at 128 qubits, checked by `xor_family`. Deterministic (fixed seeds; the C helper
`csrc/cutsearch.c` is compiled with gcc into build/gen/gen-chem-engine/bin on first use).

| step | what it does |
|---|---|
| `Tensor38` | 3|8 mixed tensor of delta[k]: output basis O, columns F_h in O (x) L; R = span of the 151 full columns |
| `Decomposer` | R-greedy: pieces c (x) <y1, y2> with R inside V = sum of pieces (zero-waste pieces exact over all 2667 Y; waste choices by a potential, seeded candidates) |
| `solve_highs` | A_j, B_j column by column (unique), partial column hp = 152 by a masked solve (early A, B fixed into W1) |
| `Steer` | first window W1 = free + 26 quadratics + steered cuts e = u.w in Z = Phi_good^perp until T(W1) = F(W1^perp) lies in G = V_late cap R; single AND by random u + linear w, exhaustive Gray-code u search in C for |W| >= 48, else a 2-AND cut |
| `Scheduler2` | Q2, cuts, early products (inside W1), late products with targeted one-AND cosets and subspace-Belady releases; end: temporary ANDs over the free functions where the last caches are not quadratic in the rest |

Toffolis = 4 low' ANDs + 144 creations + P products + 2-AND extras + end temps. Measured and notes:
`build/gen/gen-chem-engine/NOTES.md`.

### v3 (`--v3`, 2026-11-24, build/gen/chem-minrank/NOTES.md)

    cd src && ../.venv/bin/python -u -m gen_chem.engine38 WORDS.npz K OUT.kmb --v3 [--csteps2 32] [--threads 10] \
        [--junk J] [--dense 5] [--cache STEER.pkl] [--json R]

- Exact single-AND cut search `csrc/cutsearch2.c` (Steer `search="gray2"`): Gray code over the whole u-space
  W / const (<= 62 generators), pthreads, chunked and deterministic (every chunk up to the lowest hit chunk is
  examined); test = 64-bit projection filter (rank never rises under projection, so no hit is lost) + exact
  rank_Z < rank_W on 128-bit columns. At most 2^csteps2 steps per cut; when none is found a junk AND (one product
  outside Z: |W| + 1 and codim Z - 1) is added instead of a 2-AND cut, and junk is measured out again
  (W := W cap (free + Q2 + D)) as soon as the search is linear or the cap is near.
- End side: `choose_anchors_dense` (5 dense Q2 combinations, formed by CX on the Q2 qubits, dim Quad(free + A) =
  35 + 8a + a(a-1)/2) kept through the schedule, then `final_release_tower`: closure U of free + A under
  "window cap Quad(U)", release the complement and then level by level: no end temporaries.
- Hyperplane cap (2026-11-24, build/gen/chem-v4/NOTES.md): hits come in planes {u, w, u + w} (u . (u + w) =
  u + u . w), and a plane meets span(U_0..U_{g-2}), so when U is a basis of W / const the Gray prefix 2^(g-1) is
  exhaustive.  The search stops there (same hits as the full 2^g run) and a fallback after it is logged as
  "(exhaustive: no single-AND cut exists)".  `test_hit_planes_meet_hyperplane` checks the plane property.
- `--cache`: pickle of the decomposition and the steered first window (schedule options can be re-run in seconds).
- Default late count is now P - 26 (k1: 71 as before; wired slots with P = 78: 52).
- `Decomposer(zw_pot=, zw_deficit=)`: optional lookahead among zero-waste pieces (k1 stays at P = 97). Ideas learned from the structure of maoxin123's public P32 loaders (3|8 split,
first window = quadratics + steered products); no code or data of theirs is read by the engine.

## Exact freedom of the word table and planted column relations (`plant38.py`, 2026-12-01: NO GAIN)

    cd src && ../.venv/bin/python -m gen_chem.plant38 IN.npz OUT.npz --plan wired+gauge [--nrand 40] [--report R.json]
    .venv/bin/python src/gen_chem/tests/test_plant38.py      # 4 tests, ~1 min

Two exact freedoms of a table (official metrics unchanged to 1e-16, `build/evo46/xor-plant/NOTES.md`):

| piece | what it does |
|---|---|
| `free_vectors` | dead cells (`free_cells.dead_cells`): any value that keeps the output relations (bit 0, bit5 ^ bit6) of the two loaders that see the cell: about 5 free bits per dead word |
| `gauge_basis`, `gauge_vectors` | sign gauge of the Givens decode (w -> +-w + 64 c per edge, 75 dims per address, 43 negate words, batch-local) applied to a whole high' column: every output relation stays separable; 2-10 free vectors per column for loaders 1-8, 0-2 later |
| `Slot.plant`, `plant_table` | relations sum_{hp in S} F_hp = 0 with zero first and second moments of hp over S (`moments`), by exact GF(2) solves: group of unused columns + combination of frozen ones, group pruning, random column orders |

Measured on the goodpjw v43 table: 1,100-2,500 free vectors per wired loader, 122 planted relations over the ten
wired loaders, column rank 151 -> 134..142. **engine38 does not get cheaper**: its products (y1 + A)(y2 + B) also add
A B to their outputs, so the high'-only residual of each of the 25 mixed outputs leaves the smaller span again
(measured: +9 dimensions for 9 relations; the build stops at `solve_outputs`). A relation that also kills the
residuals needs 25 more conditions, quadratic in the column data and decomposition-dependent. Kept as a tool for
the exact freedom; not part of any staged family.
