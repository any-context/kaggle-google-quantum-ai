# tools/evo — reusable tools promoted from build/evo*/ (2026-11-20)

All are research tools written during the headroom rounds; origin round in brackets. Inputs are our own
kmx text conversions (`kickmix.Circuit.from_file(kmb).to_file(x.kmx)`); circuit data stays in git-ignored build/.

| File | What | Origin |
|---|---|---|
| `inv_tail_merge.py P24.kmx NEWBASE.kmx OUT.kmx` | re-applies our invsqrt final-tail e<=2 rebuild onto a new maoxin base (prefix/suffix match, offset free). Reference port in env `TAIL_NEW` (default build/evo24/inv-fixups-port/new.kmx) | evo30 |
| `inv_block_fit.py base.kmx A B cand.kmx [nb]` | exact block fitness for invsqrt: replace lines [A,B), compare all qubits, live bits and shot phase; `FULL=1` = all inputs | evo17 |
| `zerotest_apply.py in.kmx out.kmx [sel|all] [plans.json]` | DQI: 16 n==0 tests next to GF(2^12) inverses -> GF(8)-level AND3 (-144); plans in `zerotest_plans.json` (P25 coordinates: re-locate on a new base) | evo34 |
| `dqi_retain_splice.py in.kmx events.txt out.kmx firstbit` | DQI: retain recomputed products on a provably-zero wire (start/mid/end events) | evo25 |
| `swap_collapse_find.py`, `swap_collapse_apply.py src dst` | DQI goodpjw2008 swap-collapse (two back-to-back CSWAP blocks -> one), by exact content | evo38 |
| `trace2.c` | DQI exact symbolic write-trace (128-bit hash-consed XOR/AND atoms, no sampling) | evo17 |
| `trace2f.c` | trace2 + 1024-bit linear codes: which wires are free (XOR-combination of others) per segment | evo26 |
| `closure3.c inst.txt MODE` | AND-closure / degree filtration: decides K = r / r+1 ANDs for <=128-row multi-output blocks in seconds | evo23 |
| `lmp.c` | exact linear matroid parity over GF(2) (Lovasz rank in GF(2^64)) — chem pairing oracle | evo25 |
| `sflip4.cu` | calibrated GPU flip-graph walker for bilinear programs with GF(4) gauge (n=10 -> 33, n=12 45 -> 42) | evo37 |
| `verify24.py prog.txt ref.txt n` | exhaustive check of a bilinear program over all 2^(2n) pairs | evo36 |
| `dl_kernels.sh refs...`, `hash_kernels.sh k_dirs...`, `hashparts.py` | public sweep: download kernel outputs (untrusted) and md5 every part; need `SWEEP_DIR=build/evoN/public-sweep` | evo38 |

Compile C: `gcc -O3 -march=native -o X X.c` (lmp needs pclmul); CUDA: `nvcc -O3 -o sflip4 sflip4.cu`.
Read each file's header before use: several take positional args documented only there.

## Added after round 39 (2026-11-20)

| File | What | Origin |
|---|---|---|
| `trace3q.cpp` | trace2 + CSWAP, AND as idempotent factor sets: proves strictly more zero wires (closes conditional compute/HMR blocks). Use for leaf-port zero proofs | evo39 public-sweep |
| `win.c` | DQI window census: cut at HMR/R/condition, canonical relabel, class x copies | evo39 dqi-window-ea |
| `cover.c` | exact min #products for a depth-1 quadratic window (rank-2 cover of span); calibrated on GF(8) | evo39 dqi-window-ea |
| `gscan.c` | per-gate reachable-value probe (always 0/1/=wire/=xor) on simulator shots | evo39 dqi-window-ea |
| `rk1.c` | exact neighbourhood search: does a (K-1)-term bilinear algorithm share K-r products with a seed (calibrated over F_8) | evo39 gf24-mu8-ea |
| `qcore.h`, `gpf.cuh` | plane finder for quadratic programs (alternating forms), CPU/GPU | evo39 gf12-quadratic-ea |
| `chem_ga/ga.cu` + `ga_mode.inc` | island GA with block crossover on the exact matroid-parity oracle; first engine to re-find chem 189 from random | evo39 chem-island-ga |

Calibration lesson (round 39): crossover was the missing ingredient for chem; flip walkers over F_8 and
quadratic EAs at n >= 5 fail calibration, so their nulls are weak.

## Added after round 40 (2026-11-20)

| File | What | Origin |
|---|---|---|
| `kmbcol.py` | binary kmb column reader/applier: edit DQI kmb without 1 GB text dumps; reproduces public edit scripts byte-exactly | evo40 public-sweep |
| `bil.c` | exact bilinear rank decider (calibrated GF(8) mult = 6; GF(4) x GF(64) = 9) | evo40 dqi-history-cache |
| `rs.c` | exact "16 independent rank-ones in span(S) covering D" test = rk1 at every r (lemma) | evo40 gf24-rk1 |
| `gq4.cu` | GPU quadratic flip walker + elitist EA: calibrated to n=5..8 optima (13/15/22/24); fails n=12 45->42 | evo40 gf12-ea-v2 |
| `qsysA.py` | code-fixed exact SAT for quadratic programs ([I|A] coefficient matrix, RREF planes) | evo40 gf12-ea-v2 |
| `span.c` | full-domain (3.13M inputs) exact span test for invsqrt phase functions | evo40 inv-history-cache |
