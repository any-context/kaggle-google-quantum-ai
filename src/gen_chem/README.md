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

## Open

- **The compiled loaders are not yet as cheap as the pinned ones** (see the notes). Next step: a relation engine
  that keeps adding relations while an exact (matroid-parity) pairing stays perfect, instead of random relations
  with greedy pairing.
- **Loaders are not compiled from the words** (pinned mode, still the default). The ThemBones loaders come from randomized loader searches whose
  seeds are not on file (their README: "Not rebuilt"); almondlabs ships its 3 recompiled loaders as data and no
  compile code. A loader = AND products of address forms + a GF(2) output layer; a compile-from-words for a
  fixed product plan (re-solve the output layer from the words) would make the word-dependent part ours, the
  product plan would still be an input. Not done here.
