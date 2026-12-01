---
name: verify-stage
description: Verify a GQAI candidate circuit or portfolio and stage it for submission — binary kmb check, official verifiers via tools/local_cv.py, DQI same-seed and multi-salt checks, adoption rule, make_submission.py zip, registry line, memory update. Use whenever an agent or sweep claims a gain.
---

# verify-stage

Never trust a reported gain; re-run the official verifier yourself.

## 1. Portfolio
`<dir>/invsqrt.kmb`, `<dir>/dqi.kmb`, `<dir>/dfthcsos/` (real copies for staging; symlinks fine for testing).
Check kmb are binary (`file`/first bytes; text kmx named .kmb errors on Kaggle). Convert:
`.venv/bin/python -c "import kickmix; kickmix.Circuit.from_file('x.kmx').to_file('x.kmb', format='kmb')"`.

## 2. Measure
```bash
.venv/bin/python tools/local_cv.py <dir> --tasks invsqrt dfthcsos --tag <name>
flock /tmp/claude-1000/dqi_verify.lock bash -c "ulimit -v 12582912; .venv/bin/python tools/local_cv.py <dir> --tasks dqi --salts g1 g2 g3 --tag <name>"
```
- invsqrt / chem: deterministic, one run. Measurement-dependent invsqrt edits: also `FULL=1 tools/evo/inv_block_fit.py` on the block.
- DQI: compare static Toffoli-like count and **same-seed value errors** with the base (errors identical or fewer).
  The local default draw is NOT the board draw: the board uses its own salt (12/01: DQI 3fb3bafb has 1 failed shot at the
  local default and 0 on the board). Every draw is one sample; 900-qubit lineage: 0.82 failed shots per draw, P(0) 46 %
  (50 draws, build/evo48/NOTES.md). Rank DQI files by static cost and by the failure rate, not by one draw.
- Every run lands in `build/cv/ledger.jsonl`.

Chem Eq. 72 check (extra, not scored): add `--chem-xor` to the dfthcsos run and record the verdict (FULL_XOR_OK / FULL_XOR_FAIL) in cv.log and the registry note. Exact proof: `tools/chem/angle_xor_check.py`. The 900-Q DQI needs `ulimit -v 16777216`.

## 3. Adoption rule
Adopt if: all parts PASS, static cost strictly lower on the changed part(s), DQI same-seed errors not worse,
CV default ≥ base. If CV default is lower only by the draw lottery while static cost is lower, adopt by the
static-cost rule and say so explicitly (P20, P26 precedent).

## 4. Stage
```bash
.venv/bin/python src/common/make_submission.py --invsqrt <dir>/invsqrt.kmb --dqi <dir>/dqi.kmb --dfthcsos <dir>/dfthcsos --out build/sub/P<n>/submission.zip
```
Validator must print ACCEPT; the file must be named `submission.zip`. Keep `cv.log` next to it.
Append to `submissions/registry.jsonl`: `{"id":"P<n>","ref":null,"public":null,"status":"ready","invsqrt":md5[:8],"dqi":...,"chem":...,"note":"parts + credits/licence + CV default + errors"}`; mark the old ready line `superseded`.

## 5. Hand off
The user submits (the classifier blocks `kaggle competitions submit`):
`! kaggle competitions submit -c google-verifiable-quantum-circuit-compilation -f build/sub/P<n>/submission.zip -m "P<n>: <one line>"`.
After scoring: fill `ref`/`public`, set `status=submitted`, check public == local default (mismatch = environment
difference, investigate), commit "Record P<n> public score", update `AGENTS.md` §6 and memory `project-gqai-cv-state.md`.
