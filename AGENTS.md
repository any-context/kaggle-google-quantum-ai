# AGENTS.md — research harness for the GQAI circuit-compilation comp

How this repo searches for score in the Kaggle "Google Quantum AI — Verifiable Quantum Circuit
Compilation" competition (deadline 2027-01-20). Any agent (Claude Code or other) working here follows it.
Procedures live in skills under `.claude/skills/`; this file holds the model, the rules and the method.

| Skill | Use it for |
|---|---|
| `headroom-round` | one round of the parallel search loop (pick tracks, brief agents, run the Workflow, record) |
| `lever-proof` | working ONE headroom spot: price, bound, exact search, heuristic search, close or deploy |
| `public-sweep` | the 12-hourly sweep of public kernels/datasets and re-porting our own patches onto a new base |
| `verify-stage` | turning a candidate into a verified, staged portfolio (binary kmb, CV, zip, registry) |

EA / GPU search methodology (representations, fitness, operators, calibration ladder, catalog): `docs/EA_METHODS.md`.
Reusable research tools: `tools/evo/` (see its README). History: `notes/EVO_LOG.md` (rounds 1–38, what is closed and by which proof). Per-track notes:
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

## 2. Direction (user mandates)

1. Main work = structural search with exact fitness (EA / GPU brute force / SAT), not copying notebooks (11/17).
2. Rank sub-circuits by headroom × repetition count; repeated gadgets multiply savings.
3. Search both fine parts (gadgets, windows) and global structure (architecture, schedules, register allocation).
4. "Closed" is provisional. Test the opposite direction (spend a qubit to save T and vice versa) with an explicit breakeven.
5. Public sweep every ~12 h as the secondary check — 4 of our last 6 portfolio gains (P17, P22, P25, P27) came from it.
6. Gate submissions on CV; staging is ours, `kaggle competitions submit` is the user's (the classifier blocks it).

## 3. The research method (distilled from 38 rounds)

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
6. **Heuristic search last.** EA / flip graph / SA on GPU, seeded with the deployed implementation. **Calibrate on an
   instance with a known answer before trusting a null** (the GF walker failed n=10 calibration once, voiding 6e11 flips).
   Report steps/generations and whether the null is strong (calibrated) or weak.
7. **Deploy.** Generator or splice → binary kmb → exact verification → `verify-stage`.
8. **Record.** Closed: proof type or count. Open: ceiling estimate + concrete next step. In NOTES.md as you go.

## 4. The loop

One round = one Workflow of 2–5 (max ~7) agents, one per headroom spot, each in `build/evoN/<label>/`.
Output schema `{label, gain_found, cost_before, cost_after, portfolio, summary, headroom[], closed[], notes_path}`.
Rounds never overlap. Cadence: `/loop` in-session or the prompt "伸びしろの箇所を探索して". Cloud routines cannot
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

- Base **P28** `build/sub/P28/` (submitted 58598958, public 28.24542): P27 + manwithacat HW-31 19-Toffoli GF(2^6) inverse
  leaf at 103 sites (dqi b7c1978a, static 365,927). invsqrt maoxin123 acc7b9c8 + own final-tail port (74,356.231, Q44); dqi
  ozertuu e208d350 + own 18 q889 retentions + own 16 GF(8) zero tests + goodpjw2008 swap-collapse + HW-31; chem Leo Tang
  loaders + manvenderraparia refit 6ef06081. CV default 28.24543.
- Last submitted: P28, public 28.24542 (matched local). LB top ≈ 31.7; reaching it needs ×1.42 (frontier-gap recon, run 31: invsqrt
  is the likely carrier, −18..−20 %; DQI −8..−10 %; chem ≤ −5 %).
- Gadget-level headroom is effectively exhausted on all three tasks. Open (best first): GF(2^12) multiplier < 42 ANDs
  (~3k copies, +0.28 %/AND; GF(4)-gauge walks and mu_4(6) ≤ 13 undecided); invsqrt new low-Q family with a cheap
  in-place inverse; chem constructive solver below 189/circuit. See the last rounds of `notes/EVO_LOG.md`.

## 7. Lessons

- Recon before build; adopt public parts the same day; attack only what the public calls open, with tools it lacks.
- Exhaust cheap bounds before any EA; a counting argument closed several rounds in minutes.
- Exact-match transplants skip copies inside wrappers; sweep by builder trace (P16's −160 T came from this).
- Our patches must be re-ported onto every new public base (line offsets change; some patches are already absorbed).
- Verify claims with an independent method: diagonal bugs, gauge errors and sampled ranks produced false leads.
- Write the breakeven of the opposite move before declaring a lever closed (P13 came from levers we had "closed").
