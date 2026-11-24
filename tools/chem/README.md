# tools/chem/

| tool | what it does |
|---|---|
| `givens_sweep.py IN OUT [sweeps]` | exact pairwise Givens L1 sweep of the O(46) column gauge of `[W; H2_I]` per pool (keeps every Gram invariant) |
| `materialize_almond.py` | decodes the almondlabs notebook loaders (data only) |
| `angle_xor_check.py FAMILY [--random N --shots S --json OUT]` | Eq. 72 XOR-oracle check of a dfthcsos family: **exact static proof** + probes (below) |
| `loader_mix_dp.py TARGET_NPZ OUT FAMILY...` | cheapest per-slot mix of loader families that still loads the target words (dead-word / chain-aware DP) |

## angle_xor_check.py (static proof; complements `tools/chem_xor_check.py`)

SCORING_README "What a submission must do" defines ANGLE_k as `|a>|z> -> |a>|z XOR delta[k,a]>` for every z; the
verifier only feeds the chain value z = batch[k-1] (forum 760938). The static part runs each circuit symbolically:
every qubit carries the GF(2)-linear z-part `L` (bit mask over the J*brot input bits); CX moves it, X keeps it,
CCX / CZ / Z / HMR / R must only touch qubits with `L = 0`, and at the end each word bit must carry exactly its own
input bit and every other qubit none. When this holds the output is z XOR g(a) for **all** 2^(J*brot) z, the phase
and the workspace do not depend on z, and the verifier's own pass fixes g = delta: an exact proof, no sampling.
A family that uses the words non-linearly is "NOT PROVEN" (judged by the probes: z = 0, all ones, random z, each
with several HMR records). Verdicts: PROVEN / PROBES_OK_NOT_PROVEN / VIOLATION (exit 2).
Measured 2026-11-23 (build/gen/p32-chem/work/xor_*.log): sample_submission PROVEN 10/10; every staged family
P22-P31, every public 33.17 family and our dziy / loader_compile builds: VIOLATION (only ANGLE_0 proven).

## loader_mix_dp.py

Recovers the words of every family with the official routine, then a DP over slots: loader k of family f is
allowed when its batch k equals the target batch k and its input batch k-1 equals the batch written by the chosen
slot k-1 loader (public loaders are chain-dependent). Writes the mix (binary kmb copies + target npz) and checks
that it loads the target words; price it with `tools/local_cv.py`.

Tests: `.venv/bin/python tools/tests/test_chem_angle_static_and_mix.py`.

## weight_graft.py

`weight_graft.py BASE_FAMILY SRC_NPZ OUT_FAMILY [--fields W H2_I] [--max-word-diff 181]`: keeps the base loaders
(byte copies) and every npz field except W / H2_I, which come from a public refit table of the same factorisation
(U, tree_edges, Hsym_lower, H1_I must be equal; angle_words may differ only in cells that are dead in both tables,
`gen_chem.free_cells.dead_cells`; optional `--max-word-diff` cap).
The base loaders' Eq. 72 proof is untouched. Tests: `.venv/bin/python tools/tests/test_chem_weight_graft.py`.
