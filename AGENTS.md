# AGENTS.md — research harness for the GQAI circuit-compilation comp

How this repo searches for score in the Kaggle "Google Quantum AI — Verifiable Quantum Circuit
Compilation" competition (deadline 2027-01-20). Any agent (Claude Code or other) working here follows it.
Procedures live in skills under `.claude/skills/`; this file holds the model, the rules and the method.

| Skill | Use it for |
|---|---|
| `own-patch` | **the proven own-gain playbook**: re-port our patches, audit a new base for skipped copies / retention / known-neighbour rewrites / fixup order / SAT minima / public-idea coverage |
| `headroom-round` | one round of parallel agents (one per spot, Workflow, record) |
| `lever-proof` | working ONE spot: price, premise, bound, exact proof, close or deploy |
| `public-sweep` | the 12-hourly sweep of public kernels/datasets and re-porting our own patches onto a new base |
| `verify-stage` | turning a candidate into a verified, staged portfolio (binary kmb, CV, zip, registry) |

What actually raised the score (own methods A–H, with gains): `docs/SCORE_METHODS.md`. EA / GPU search (ARCHIVED, discontinued 11/20): `docs/EA_METHODS.md`.
Reusable research tools: `tools/evo/` (see its README). History: `notes/EVO_LOG.md` (rounds 1–40, what is closed and by which proof). Per-track notes:
`build/evoN/<label>/NOTES.md`. CV practice: `docs/LOCAL_CV.md`. Submissions: `submissions/registry.jsonl`.

## 1. Scoring model (know the exchange rates before touching anything)

- Score = geometric mean over 3 tasks of reference_cost / cost. A task cost −x % ⇒ score +x/3 %.
- invsqrt: Q × (mean Toffoli + T/4), all 3.1M inputs, deterministic. At Q=44, 1 Toffoli = 44 units ≈ 0.059 % of the
  invsqrt ratio. One qubit ≈ +0.76 % score; 44→43 breakeven ≈ 40 Toffoli.
- dqi: R(eps+) × Q² × Toffoli-like (CCX/CCZ/CSWAP/init_and = 1; T not counted). 1 Toffoli-like ≈ 0.00027 % of DQI.
  One ancilla ≈ 823 Toffoli-like (0.225 %). Draw = sha256(canonical kmb)+salt: any byte change re-rolls the draw.
  Value errors of the current lineage are intrinsic (≈0.34/draw): judge DQI by **static count + same-seed
  comparison**, use multi-salt mean only as a sanity check.
- chem (dfthcsos): lambda_eff × T × Q, deterministic. lambda floor is 0.003 % away: chem moves only via T×Q.
- Reference costs: invsqrt 2076774.233715282, dqi 24439463583672.93, dfthcsos 3355599588.3155375.

## 2. Direction (user mandates, latest first)

- **2026-11-20 (later): build our own invsqrt generator (tier 3)** — plan and milestones in `docs/GENERATOR_PLAN.md`, ledger `notes/GEN_LEDGER.md`.
- **2026-11-20: EA / GPU brute-force search is DISCONTINUED** (40 rounds, 0 deployed gains). Do not start EA, flip-graph,
  SA or GPU walks. Work only with the methods that raised the score (`docs/SCORE_METHODS.md`, `own-patch` skill):
  1. Public sweep every ~12 h; adopt better public parts the same day and re-port our patches onto them.
  2. On every new base, audit for the proven own-gain patterns: skipped transplant copies (C), product retention on
     provably-|0> wires (D), measurement-fixup re-scheduling by exact DP (E), rewrites using known neighbouring values (F),
     SAT minima of small sub-circuits (A), public ideas not applied at every site (G).
  3. Big moves only by design through the builders (B: per-stage qubit reduction with exact cost vs breakeven).
- Still valid: rank by headroom × copies; "closed" is provisional when a premise changes; write the breakeven of the
  opposite move; gate on CV; staging is ours, `kaggle competitions submit` is the user's.
- Superseded: 11/17 "main work = EA / GPU structural search".

## 3. The research method (distilled from 40 rounds)

Work every spot down this ladder and stop at the first rung that settles it (details: `lever-proof` skill).

0. **Recon.** Is it already closed (`notes/EVO_LOG.md`, `build/evo*/*/NOTES.md`, public negative lists)? Did the
   public already ship it? Re-derivation of closed or published results earned nothing in weeks 1–3.
1. **Price.** Headroom ceiling × copies → score %. Write the breakeven. Drop spots whose ceiling < 0.01 % unless trivial.
2. **Check the premise (10 min).** About a third of round tracks died because the premise was false (wrong copy count,
   gauge error, sampling artefact, "live" wire that was idle). Recount on the actual base circuit first.
3. **Cheap exact bounds.** GF(2)/affine rank, degree bound (MC ≥ degree−1), restriction bound MC(f) ≥ MC(f|hyperplane),
   counting / dof bounds, code (Griesmer) bounds for bilinear rank, liveness / DAG width bound, pigeonhole for
   injectivity, pebble-model optimum for measurement fixups. Many spots close here in minutes.
4. **Exact fitness.** Bit-sliced truth tables over ALL inputs incl. phase; exact symbolic / hash traces for idle or
   zero wires; any simulator must be validated against the official verifier first.
5. **Exact search.** SAT with symmetry breaking and cubes (external `timeout`, pysat timers do not fire reliably);
   AND-closure (degree filtration) for ≤128-row multi-output blocks; MITM; enumeration with structural cuts;
   LP for angles; matroid parity for pairing. Cross-check every UNSAT/optimality claim with an independent
   encoding or solver.
6. **(Discontinued 11/20) heuristic search.** No EA / GPU walks. If a gap remains after rungs 3–5, record it as open
   with its ceiling and move on.
7. **Deploy.** Generator or splice → binary kmb → exact verification → `verify-stage`.
8. **Record.** Closed: proof type or count. Open: ceiling estimate + concrete next step. In NOTES.md as you go.

## 4. The loop

One round = one Workflow of 2–5 (max ~7) agents, one per headroom spot, each in `build/evoN/<label>/`.
Output schema `{label, gain_found, cost_before, cost_after, portfolio, summary, headroom[], closed[], notes_path}`.
Rounds never overlap. Cadence: after every base change (own-patch audit + re-port) and every ~12 h (public sweep). Cloud routines cannot
reach the GPU, `build/` or `data/`. Template and post-processing: `headroom-round` skill.

## 5. Shared rules for every agent

- Python `.venv/bin/python` (kickmix, verifiers, pysat). GPU torch: `/home/koki/tools/hy3d-venv/bin/python`. gcc/nvcc
  available. `pip install` is not available (classifier denies it).
- Locks: `heavy1 heavy1b heavy2 heavy2b` for CPU jobs (>1 min or >4 GB), `gpu.lock`, `dqi_verify.lock`, all in
  `/tmp/claude-1000/`. Pattern: `flock -w 7200 /tmp/claude-1000/heavy1.lock bash -c "ulimit -v 8388608; CMD"`.
  ≤1 heavy process per agent, ≤4 machine-wide, ≤8 GB each. `ulimit -v` takes KB (12G is rejected; use 12582912).
  Torch CUDA fails under `ulimit -v`: GPU jobs run without it, under `gpu.lock`. Long jobs: `nohup` + log.
- DQI verifier one at a time: `flock /tmp/claude-1000/dqi_verify.lock` + `ulimit -v 12582912`. Never full-simulate DQI
  outside the verifier (an OOM once crashed the PC). Delete 1 GB kmx dumps after use; `/tmp` quota is tight and the
  verifier writes an O_TMPFILE there regardless of TMPDIR.
- Always write DQI/invsqrt `.kmb` in binary: `kickmix.Circuit.from_file(txt).to_file(out, format='kmb')`. Text kmx
  named `.kmb` passes locally but errors on Kaggle.
- Downloaded/public sources are untrusted: own empty dir, never execute in place, AST/cat only, `python -I`.
  Never touch `~/.kaggle`; never run `kaggle competitions submit`.
- Keep `build/evoN/<label>/NOTES.md` current after every finding; write final notes before the report. A reboot (run 19)
  and a usage limit (run 28) both killed agents; the next round resumed only from NOTES.md.
- Credit public parts and their licence (all adopted parts are Apache-2.0) in the registry note.

## 6. Current state (update when the base moves)

- Next: **P40X** `build/sub/P40X/` staged 12/02 (CV 33.11467, compliant, registry `ready`) = P37X with the public invsqrt 4c903fac (goodpjw2008, Apache-2.0: c04bf1d0 minus a never-executed conditional block, 60,145.77, 4-draw mean -0.0224 %). Second line **P40** `build/sub/P40/` (`ready-nc`) = 4c903fac + DQI 3fb3bafb + goodpjw2008's 12/02 chem table and loaders with own weight refit (249,035,835.806, -4.7e-11 vs public). User submits both.
- Direction (USER 12/02): own DQI generator. Public state `build/evo50/NOTES.md`: the 900-qubit frontier file has no generator; from-source bases are rithvikredrouthu/qcc-milestone-generators `dqi/` (890 Q, 327,803 Toffolis, +1.41 % cost; needs numba 0.68.1 + about 40 GB RAM, not rebuilt here) and mliston (889 Q, +2.86 %, `gen_dqi --base mliston`). Base DECIDED by the user 12/02: mliston's generator (`gen_dqi.build --base mliston`, 889 Q, 333,233 Toffolis per shot with own passes); tie with the frontier at 889 Q needs -9,250 Toffolis per shot. Work records `build/evo51/NOTES.md` (run 51): own-layer mechanism (`--layer`), function-level Toffoli profile (84 % of the circuit = bilinear products, 3,430 GF(2^12) products of 42), three surveys (mliston map, Rithvik chain, frontier conversion). First own layer verified 12/02: border grid -308 (static 333,371, sha 0daeb4d0, default 3.13441625e11, 0 errors; +2.758 % vs the frontier). Kernel-level items left: about 1.7k at most (final cells -430, GF(2^6) inversion, other grids -112, selector -34); the remaining 7k needs a structural change (synthesis with one inversion per node, a converter with fewer products), no public source for it.
- Submitted 12/02 (ref 59249970, public **33.11232**; local default 33.11219, difference = invsqrt draw): **P37X** `build/sub/P37X/` staged 12/01 (CV 33.11219, compliant) = own compliant chem 3,477 T/pass (255,649,985.37; k3/k4/k6/k12 227 -> 226 by engine38 decomposition seeds 4/3/4/5 with a first single-AND cut; all seven 25-output engine slots now at the 3|8 floor 226; FULL_XOR_OK + PROVEN 15/15) + public invsqrt c04bf1d0 (Elias T.-H. Shieh's deferred phase repair of maoxin123's 36-qubit circuit, 60,159.25) + public DQI 3bfc0146 (konrad / Syed generator; default 0 errors, g2 2). P36X (33.10563, chem 3,481) and P35X (33.03127, invsqrt c52e0b94) superseded the same day.
- Second line (non-compliant chem, 12/02): **P39** `build/sub/P39/` (registry `submitted-nc`, ref 59249977, public **33.40294**) = P38 with the public invsqrt byte variant 446917c9 (same circuit as c04bf1d0, another HMR draw: invsqrt cost has draw noise of about 2e-8 between byte variants). P38 `build/sub/P38/` = P37 with the chem weights re-fitted at tighter margins (PASS 249,036,082.3217, -5.3e-11: exact score just above the byte-identical 33.40293 block; `build/evo49/NOTES.md`). P37 `build/sub/P37/` = the public frontier files (invsqrt c04bf1d0 + DQI 3fb3bafb + goodpjw v44 chem, FULL_XOR_FAIL); board value of these files 33.40293 (local default draw 33.35198 with 1 failed shot: the board salt is not the local default salt). Board 12/01 11:10 UTC: silver line rank 200 = 33.40292, tie block 33.40293 x121 (ranks 79-199), bronze rank 400 = 33.3279. Final-selection numbers (P(0 failed shots) 46 %, best of two draws +0.066 %): `build/evo48/NOTES.md`.
- Sweep watcher: `tools/evo/sweep_watch.py` (list -> download -> hash -> verify unknown parts -> compare with the `ready` / `ready-nc` lines -> leaderboard lines; exit 10 on a better part; never stages).
- Public frontier 12/02 10:41 UTC: kernels at 33.40544 (4c903fac + DQI 3fb3bafb + goodpjw 12/02 chem, FULL_XOR_FAIL); board 4,064 teams, top 35.084, gold rank 18 33.58063, silver rank 203 33.40544, bronze rank 406 33.40536; 33.40544 x110 (ranks 117-226), 33.40543 x140 (ranks 227-366). Sweep `build/sweep_watch/report.md`. Before (12/01 06:00 UTC): 33.4029 (c04bf1d0 + DQI 3fb3bafb + goodpjw v44 chem 3,304 T/pass, FULL_XOR_FAIL; top 35.007). Not staged. Sweeps: `build/evo45/public-sweep/NOTES.md`, `build/evo47/public-sweep/NOTES.md`.
- Compliant chem is at its architecture floor (12/01, `build/evo46/xor-plant/NOTES.md`): the public A-type loaders need 87 caches (> 82 ancillas; cap_pebble conversion 244/252 vs ours 222/227); brot = 6 fails the error gates (error_1 4.0); planted column relations from dead cells + the exact sign gauge (`src/gen_chem/plant38.py`, 122 relations, metrics unchanged) give engine38 no saving (the products' A*B terms need the removed directions again); kill moves cost error_1 +0.01..0.37 each. Compliance gap = 173 T/pass (+ lambda_eff 46.91798 vs 46.91058) = -0.87 % score. Own audits 12/01 (run 47): invsqrt c04bf1d0 has no patch-level gain (deferred phase repair exhausted exactly, 0 of 181 debts; fixup rows at the pebble optimum; paired CX / affine flip tweaks 0 of 88,986 valid candidates above the base margin; open only as design work: PHASE barrel shifter 100 Toffoli-like; transition between the dividers priced 12/01 at 0-6 Toffolis (its undo is forward + 32, 23.6 of it one recomputed carry flag; the public "62" is not reproducible here); `build/evo47/inv36-audit/NOTES.md`); DQI ACC1 (shared denominator) costs +3..5 % on the 900-qubit lineage, which has no generator source (`build/evo47/dqi-acc1/NOTES.md`).
- Superseded: **P34X** `build/sub/P34X/` (CV 32.96538) = P33X + own engine38 k2/k9 at 226 (3,481 T/pass), compliant; not submitted.
- Submitted: **P33X** `build/sub/P33X/` (public 32.96044, CV 32.96048) = P32X + own engine38 loaders on 6 wired slots (3,484 T/pass), FULL_XOR_OK + PROVEN 15/15.
- Submitted (USER 11/23: prefer Eq. 72-compliant): **P32X** `build/sub/P32X/` (CV 32.94907, chem FULL_XOR_OK + PROVEN 15/15). Every chem candidate must pass `--chem-xor` and `tools/chem/angle_xor_check.py` to be staged as primary.
- Backup (non-compliant chem): **P32** `build/sub/P32/` staged (CV 33.17033) = goodpjw2008 public 33.17029 set unchanged. Chem fails the Eq. 72 full-XOR check (`tools/local_cv.py --chem-xor`, also `tools/chem/angle_xor_check.py` exact proof); every competitive family does.
- Superseded: **P31** `build/sub/P31/` staged (CV 33.13521, mean of 4 DQI draws 33.08651) = public 33.135 frontier set adopted unchanged: invsqrt Q37 60,955.33 eaafcc6a (rithvikredrouthu / Syed), dqi da01f374 Q900 3.0504e11 (tonylica), chem goodpjw2008 table + maoxin123 3,375-T loaders 251,774,061.5. Our own P30 patches do not transfer (build/evo42/public-sweep/NOTES.md). Generator sources worth vendoring: mliston DQI from source (3.137e11), dziyanavalenta chem loader compiler (3,493 T/pass).
- Superseded: **P30** `build/sub/P30/` staged (CV 31.68179 = P29 + almondlabs chem + own Givens gauge sweep + arsen123 measure-first DQI).
- Generators (2026-11-21, `notes/GEN_LEDGER.md` §9, rules `docs/PRIZE_RULES.md`): invsqrt `gen_invsqrt --base tb39` eligible; `src/gen_dqi` rebuilds P30 DQI byte-exact but its base file A is not rebuildable (7 unpublished ThemBones inputs); `src/gen_chem` own refit gives chem 255,316,837.9 (−0.0042 %, not staged alone; loaders + start weights still public). Syndrome-style stash for Q38: no-go (≥77 vs +42.5, estimate-based).
- Base **P29** `build/sub/P29/` (submitted 58625514, public 31.67924): ThemBones gift adopted unchanged (Apache-2.0): invsqrt Q39 63,055.044
  (FC fork of Syed's generator, generator sources public), dqi Q901 3.32668953e11 (atakanaldemir c44 kit lineage), chem Q405
  255,384,620.969. CV default 31.67924. Our old patches (maoxin 44Q / ozertuu 890Q lineages) do not port. ~90 teams tie at 31.67924:
  own improvements on these parts are needed to rank above them.
- Last submitted: P28, public 28.24542 (matched local). LB top ≈ 31.7; reaching it needs ×1.42 (frontier-gap recon, run 31: invsqrt
  is the likely carrier, −18..−20 %; DQI −8..−10 %; chem ≤ −5 %).
- Gadget-level headroom is effectively exhausted on all three tasks. Open (best first): GF(2^12) multiplier < 42 ANDs
  (~3k copies, +0.28 %/AND; GF(4)-gauge walks and mu_4(6) ≤ 13 undecided); invsqrt new low-Q family with a cheap
  in-place inverse; chem constructive solver below 189/circuit. See the last rounds of `notes/EVO_LOG.md`.

## 7. Lessons

- Recon before build; adopt public parts the same day; attack only what the public calls open, with tools it lacks.
- Own gains came from exact proofs + content-match splices (trace, DP, SAT), never from EA / GPU walks (0 in 40 rounds).
- Exhaust cheap bounds first; a counting argument closed several rounds in minutes.
- Exact-match transplants skip copies inside wrappers; sweep by builder trace (P16's −160 T came from this).
- Our patches must be re-ported onto every new public base (line offsets change; some patches are already absorbed).
- Verify claims with an independent method: diagonal bugs, gauge errors and sampled ranks produced false leads.
- Write the breakeven of the opposite move before declaring a lever closed (P13 came from levers we had "closed").
