---
name: public-sweep
description: Sweep new public Kaggle kernels and datasets for the GQAI comp, hash and price every part against the base, re-port our own patches onto any better public part, and build the best combined portfolio. Use every ~12 h, when asked "公開ノートを確認", or as the public-sweep track of a round.
---

# public-sweep

Public parts beat our own research several times (P13, P17, P22, P25, P27). Treat the public frontier as the floor.

## 1. List what is new since the last sweep
Last sweep time: newest `build/evo*/public-sweep/NOTES.md`.
```bash
kaggle kernels list --competition google-verifiable-quantum-circuit-compilation --sort-by dateRun --page-size 100
kaggle datasets list -s "quantum circuit compilation"   # also: invsqrt, dqi, dfthcsos, kickmix
kaggle competitions leaderboard google-verifiable-quantum-circuit-compilation --show | head -40
```
Mechanical pre-check (no LLM, cron-safe): `.venv/bin/python -I tools/evo/sweep_watch.py` lists new or re-run kernels,
downloads their outputs, hashes the parts, verifies unknown ones and prints the medal lines; exit 10 = a part beats the base.
Datasets matter (ozertuu's dataset carried P22). Cheap index: manwithacat/vqcc-apache-public-circuits manifest.
If the CLI lost auth, say so and ask the user (`! kaggle ...`); never touch `~/.kaggle`.
Refresh the discussion digest (`tools/fetch_discussions.py`) for briefings / claims.

## 2. Download safely
Each source into its own empty dir `build/evoN/public-sweep/dl/<owner>_<slug>/`
(`SWEEP_DIR=build/evoN/public-sweep tools/evo/dl_kernels.sh <refs>`). Untrusted: never execute, AST/cat only, `python -I`.
Note the licence (adopt only Apache-2.0 or equivalent; credit in the registry note).

## 3. Hash and price
`tools/evo/hashparts.py` / `tools/evo/hash_kernels.sh` → md5 per part; skip known md5s.
For each new part measure with `tools/local_cv.py <pf> --tasks <task>` (DQI under the verify lock).
Compare with the base (`AGENTS.md` §6): invsqrt cost, DQI static Toffoli-like + default draw, chem cost.

## 4. Re-port our own patches onto a better public base
Check first whether the new part already contains each patch (some get absorbed or superseded):
- invsqrt final-tail e≤2 rebuild: `tools/evo/inv_tail_merge.py` (line offset differs per file).
- DQI 16 GF(8)-level zero tests: `tools/evo/zerotest_apply.py`.
- DQI q889 product retentions (18): `tools/evo/dqi_retain_splice.py`.
- DQI swap-collapse (goodpjw2008, content match): `tools/evo/swap_collapse_{find,apply}.py`.
- DQI 8 guarded closings (run 10) — usually already present in derived lineages.
For a new DQI lineage, re-check same-seed errors against the base.

## 5. Build and report
If any combination beats the base: `build/evoN/public-sweep/pf_best/` with real copies (binary kmb), then the
`verify-stage` skill. Notes: list of kernels/datasets seen, md5s, costs, what beats what, LB top-10 and our band,
credits. Do NOT submit.
