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

## Open

- **Loaders are not compiled from the words.** The ThemBones loaders come from randomized loader searches whose
  seeds are not on file (their README: "Not rebuilt"); almondlabs ships its 3 recompiled loaders as data and no
  compile code. A loader = AND products of address forms + a GF(2) output layer; a compile-from-words for a
  fixed product plan (re-solve the output layer from the words) would make the word-dependent part ours, the
  product plan would still be an input. Not done here.
