# tools/

Top-level research and CV tools. `tools/evo/` has its own README.

## local_cv.py — official-verifier CV of a portfolio

See its docstring and `docs/LOCAL_CV.md`. `--chem-xor` adds the non-scoring full-XOR report below.

## chem_xor_check.py — full Eq. (72) XOR check of a dfthcsos family (extra report, not the score)

The official dfthcsos verifier runs ANGLE_k only on the chain values `z = theta^[k-1]` (forward) and
`z = theta^[k]` (reverse). The paper (Eq. 72) and `SCORING_README.md` define ANGLE_k as
`|a>|z> -> |a>|z XOR delta[k,a]>` for every z (forum topic 760938). The tool recovers the words with the
verifier's own `recover_words_from_circuits` (default-salt seed) and then runs every ANGLE_k on every valid
address with z = chain (sanity), 0, all-ones, 16 seeded random z, every one-hot bit, and an exhaustive sweep
of each single word (all 2^brot values; on all addresses when <= 400k shots, else a seeded subset). Each shot is
checked for wrong word bits, dirty workspace, a changed selection and a flipped phase.

    .venv/bin/python tools/chem_xor_check.py DFTHCSOS_DIR [...] [--json out.json] [--seed 7] [--random 16] [-q]
    .venv/bin/python tools/local_cv.py PORTFOLIO --tasks dfthcsos --chem-xor

Exit code 0 = FULL_XOR_OK, 1 = FULL_XOR_FAIL, 2 = rejected by the verifier itself. Deterministic; about 7 s
for a 1,219-address 7-bit family and 31 s for the sample submission. A pass is evidence, a failure is a proof
(a concrete (k, a, z) counter-example is in the report). Test: `.venv/bin/python tools/tests/test_chem_xor_check.py`
(sample passes; P31 reproduces the forum counter-example exactly).
