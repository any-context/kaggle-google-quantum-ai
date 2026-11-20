# TB39 profile: the ThemBones Q39 invsqrt compared with P28 (Q44) and LOWQ_FEASIBILITY

Written 2026-11-21 by tb39-profile. This is analysis only. No circuit was built, nothing was submitted, and no file under `src/` was changed.

**Circuits**
- TB39 = `build/evo41/public-sweep/pf_best/invsqrt.kmb` (sha c639a045, md5 9af4b9c6), 63,055.044 = 39 × 1616.8.
- P28 = `build/sub/P28/pf/invsqrt.kmb` (md5 59d39260), 74,356.23 = 44 × 1690.

**Credit and licence.** danishlynxthembones / team ThemBones, "Gift from ThemBones VQCC 31.67924" and the dataset
vqcc-thembones-milestone-generators, Apache-2.0. Their FC generator is a fork of Syed Asad Ali's invsqrt generator (Apache-2.0).

**How the generator source was handled.** It sits under `build/evo41/public-sweep/dl/x_tb_gen/invsqrt/`. It was only *read* (docstrings, `build()`, `st_*`, cfg, the record log) and never executed. The reference integers used for anchoring were re-implemented in our own `anchors.py`.

**Measurements.** Every number comes from our own full-domain simulation (`src/gen_invsqrt/tests/sim.py`, all 3,133,452 x, HMR seed 1). The scripts are in this folder:
- `prof.py`: per-op profile.
- `anchors.py`, `mirror.py`: stage anchors.
- `stagemap.py`: stage table.
- `capinj.py`: capture and injectivity, in the style of evo32 cap/inj/infow/helpers.
- `detq.py`: rebuild fan-in and ANF.
- `roles.py`, `origin.py`: value-birth accounting.
- `idle.py`, `idle2.py`: idle-interval cover.
- `lazy.py`: HMR laziness.

The profile totals agree with the verifier: Toffoli-like 1379.380 against the record's 1379.377, T 3.0, 33 rotations, x restored, scratch clean.

## 0. Answer in one paragraph

TB39 does **not** come from the P28 (Syed → K6 → maoxin) family squeezed by 5 wires. It is a different family.

**What the family is**
- x → n = x·4^k with 4 flag wires.
- An **8-bit** non-restoring root Q of n>>6, computed in place. This makes the divisor **d = 2Q+1 odd and only 9 bits wide**.
- Then three **in-place non-restoring divisions** by that short divisor, with every quotient digit stored as the remainder's sign. No quotient register exists anywhere.
  - DIV1 θ ≈ 32δ/d, where δ = n − (8Q+4)²
  - DIV2 P = θ/d
  - MAIN N/d, with N = 2^35 + 2^8·U and U = H1(P), the higher-order series
- The 27-bit result word is phased in a **k-routed (cyclic) mantissa frame**: 27 slot rotations, 7 wrap features and 75 CSWAPs.
- The whole forward is undone by its mirror.

**Width.** Because every stage is an in-place bijection, the persistent state at the phase is word 27 + k 4 + **stash 5**. The stash is:
- 3 root bits held;
- the H1 carry q33;
- one k-threshold wire.

Four more root bits are **HMR-retired across END and rebuilt afterwards for about 15 Toffoli**. Their kicks are repaid by `Z if b` right after the rebuild, which is exactly LOWQ's R-T5 "HMR now, pay after rebuild". P28 by contrast holds window 27 + 12 residual stash + 4 = 43 at its phase.

**Toffoli.** Each division row is a 10-bit window add with Gidney cost: 8 AND forward and 8–9.5 in the undo, using only **2 clean wires** in the forward. So TB39 is also 71 Toffoli *cheaper* than P28: 1379.4 against 1450.3.

**Information floor.** TB39 reaches the 29–31 floor at the phase. The greedy-minimal injective set is **29** at END start and at the first rotation, while 36–37 wires are live.

**Q38.** The breakeven is ΔC ≤ +42.5. Every one of the 3,305 width-39 ops is covered by just **three idle intervals**. One of them, **q33 (the H1 held carry), is idle from op 6554 to op 16417 and alone covers 2,882 of them** (MAIN + END + MAIN_undo).
- q33 is a high-fan-in carry: 23–25 wires determine it at both ends. A rebuild is about 20 AND (estimate).
- The remaining 423 ops sit in DIV1/DIV2/H1 and in their undos.
- The undo rows are about 5 wires wider than their forward rows for the same Toffoli count.
- Our estimate for Q38 is **+40 to +55 Tof-eq against a +42.5 breakeven**. It is open and marginal.

**Q37** (≤ +87.4) is **not** reachable by this lever. After q33 the only idle values over MAIN/END/MAIN_undo are the 4 flags, which carry information and cannot be retired. A second wire there means one fewer clean wire in each of about 49 narrow division rows (+8 or more per row in Cuccaro form). That is **dead by count**.

## 1. Stage map (TB39 forward + END + undo; boundaries are exact, see §1.1)

| TB39 stage | op range | ops | Toffoli | T | rot | peak | ops@39 | HMR | role |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| NORM | 0–596 | 596 | 51.000 | 0 | 0 | 34 | 0 | 17 | x → n = x·4^k in place, flags k (q23 k0, q24 k1, q34 k2, q35 k3) |
| ROOT | 596–1292 | 696 | 35.000 | 0 | 0 | 35 | 0 | 35 | 7-step non-restoring root of n>>6 in place; root bits v = Q0..Q6 on q15..q21 |
| CENTRE | 1292–1473 | 181 | 9.000 | 0 | 0 | 36 | 0 | 9 | δ = n − (8Q+4)² (one framed add) |
| DIV1 | 1473–3380 | 1907 | 120.000 | 0 | 0 | 39 | 12 | 113 | self-consistent division of 2^5 δ by d = 2Q+1, 11 exact rows + line tail, digits = signs in place |
| DIV2 | 3380–5253 | 1873 | 122.000 | 0 | 0 | 39 | 6 | 111 | P = θ/d (line form, sched2 0,0,1,2,3,4,6,6) |
| H1 | 5253–6640 | 1387 | 88.000 | 0 | 0 | 39 | 24 | 87 | higher-order stage (cubic table + mux, FC2 patch h1c), merge to binary U; held carry q33 |
| MAIN | 6640–9240 | 2600 | 182.000 | 0 | 0 | 39 | 830 | 153 | N/d, 19 exact rows (8 Tof each) + line tail → 27-bit word; word-bit retires (w25ret) |
| END | 9240–10068 | 828 | 124.000 | 3.00 | 33 | 39 | 129 | 46 | retire root bits q18–q21 (HMR), k-routed ring: 75 CSWAP + 27 slot ZP + features; rebuild q18–q21 (13 Tof) + Z-fixups |
| MAIN_undo | 10068–16362 | 6294 | 218.130 | 0 | 0 | 39 | 1921 | 285 | mirror of MAIN; rows pay forward carry debts (9.5 Tof/row) |
| H1_undo | 16362–18444 | 2082 | 106.000 | 0 | 0 | 39 | 197 | 116 | incl. the q11 wire lending over H1's word un-add (FC game L8 Cc3) |
| DIV2_undo | 18444–20936 | 2492 | 122.000 | 0 | 0 | 39 | 150 | 111 | |
| DIV1_undo | 20936–23487 | 2551 | 115.000 | 0 | 0 | 39 | 36 | 114 | |
| CENTRE_undo | 23487–23668 | 181 | 9.000 | 0 | 0 | 36 | 0 | 9 | |
| ROOT_undo | 23668–24364 | 696 | 35.000 | 0 | 0 | 35 | 0 | 35 | |
| NORM_undo | 24364–24621 | 257 | 43.249 | 0 | 0 | 31 | 0 | 19 | |
| **total** | | 24621 | **1379.379** | 3 | 33 | 39 | **3305** | 1260 | C = 1379.38 + 237.4 (rotations) = 1616.8 |

### 1.1 How the boundaries were found

**Forward boundaries** are semantic anchors. Each is the first op at which a full-domain reference value appears on some wire (`anchors_tb39.txt`):
- flag bits k at ops 106 to 576;
- Q6..Q0 at ops 602 to 1292, one row every about 112 to 160 ops;
- δ bits at 1458–1472;
- DIV1 sign digits s1..s13 at 1587 to 2948, one per 112 ops;
- DIV2 s1..s4 at 3501 to 3837.

DIV2/H1 is the move of the digit wires at 5253–5262. H1/MAIN is the H1-output birth at 6454–6463 plus the MAIN sign copies at 6642–6678. MAIN/END is the HMR of q18 at L9272.

**Undo boundaries** come from matching the multiset of all live full-domain values (`mirror.py`). Six of them match with symmetric difference 0:
- 596 ↔ 24364
- 1292 ↔ 23668
- 1473 ↔ 23487
- 3380 ↔ 20936
- 6640 ↔ 16362
- 9240 ↔ 10068 (symmetric difference 1)

5253 ↔ 18444 matches with symmetric difference 2.

### 1.2 Alignment with the A–I groups (P28 = GEN_LEDGER 1b, stages from replay/p28/MANIFEST)

| group (P28 meaning) | P28 Tof | TB39 counterpart | TB39 Tof | Δ |
|---|---:|---|---:|---:|
| A normalise | 51 | NORM | 51 | 0 |
| B root (full consuming root) | 96 | ROOT (8-bit only) + CENTRE | 44 | −52 |
| C table1 + coef1 + seed + product15 (reciprocal seed) | 189 | DIV1 + DIV2 + H1 (reciprocal by 2 short divisions + series) | 330 | +141 |
| D + F divider before and after the phase (y and its uncompute) | 305 + 361 = 666 | MAIN + MAIN_undo | 400.1 | −266 |
| E phase (33 rot inline) | 39 | END (route ring + features + root-bit retire/rebuild) | 124 | +85 |
| G table2 … phase_debt (uncompute of C) | 271 | H1_undo + DIV2_undo + DIV1_undo + CENTRE_undo | 352 | +81 |
| H root inverse | 95.25 | ROOT_undo | 35 | −60 |
| I normalise inverse | 43 | NORM_undo | 43.25 | 0 |
| **total** | 1450.3 | | 1379.4 | **−70.9** |

The rotation charges are almost equal: 33 rotations, 239.6 for P28 against 237.4 for TB39 (LP-optimal per evo41 patch-invsqrt).

The cost structure is very different:
- **Gains.** TB39 saves 266 in the main divider. In P28 that divider is 20+-bit product rows; in TB39 it is 27 rows of a 10-bit window add. TB39 saves another 112 in root and root-inverse.
- **Costs.** TB39 pays 222 for the extra division and series stages (C+G). It pays 85 for the k-routed phase (75 CSWAP route) where P28 uses an absolute window.

### 1.3 Width per stage

P28 has 44-wire ops in 12 stages (table1 995, table2 1141, div_post 712, div_pre 805, …), 4,470 in total.

TB39 has 39-wire ops only from DIV1 onwards: 3,305 in total, 84 % of them in MAIN + MAIN_undo.

Peak-op accounting by value birth (`roles.py`):

| stage at peak | width |
|---|---|
| DIV1 | 21 register (δ<<5 and its sign digits, in place) + 7 v + 4 k + 6 adder temps + 1 |
| MAIN row | about 20 word + window + 2 carries + 8 U bits not yet consumed + 7 v + 4 k = 39 |
| MAIN_undo row | the same, 35 base + 4 temps |

Per row (`stagemap` row tables):

| rows | width (min/max) | Tof per row | HMR | CZ / debts | conditional Toffoli |
|---|---|---:|---:|---|---|
| MAIN forward | 37/39 | 8 | 7 | 0 (debts deferred) | — |
| MAIN undo | 35/39 | 9.5 | 10 | 10 | 3 |
| DIV2 forward | 32/34 | 8 | 7 | — | — |
| DIV2 undo | 32/39 | 8 | — | 7 | — |

**The undo rows use about 5 more wires than the forward rows for the same Toffoli count** (cap-greedy undo).

## 2. Information at the phase

Full-domain capture and greedy-minimal injective set (`capinj_tb39_scan.txt`, `capinj_tb39_q33.txt`; greedy = upper bound):

| point | live | min injective (greedy) | non-information (stash) wires |
|---|---:|---:|---|
| DIV1 op 2950 | 32 | 26 | 6 |
| DIV2 op 4600 | 33 | 30 | 3 |
| H1 op 5400 / 6000 | 37 / 36 | 31 / 31 | 6 / 5 |
| MAIN op 7000 / 8000 | 39 / 39 | 31 / 31 | 8 / 8 (incl. v bits q16–q19: functions of U at that point, but operands of every row) |
| **END start op 9264** | **36** | **29** | q15, q16, q17 (root bits, fan-in 22–23), q33 (H1 carry, fan-in 25), q19 (k-threshold, = f(q24, q34, q35)), plus 2 redundant word bits q0, q27 |
| **first rotation op 9307** | 37 | **29** | 8 (adds a ring temp) |
| MAIN_undo op 12000 / 15000 | 39 / 38 | 34 / 31 | 5 / 7 |
| H1_undo 17500, DIV2_undo 19500, DIV1_undo 22000 | 32 / 34 / 30 | 31 / 29 / 26 | 1 / 5 / 4 |

- **Floor.** TB39 sits exactly on LOWQ's 29–31 floor at the phase. Word 27 + k 4 = 31 is injective, and greedy drops two more word bits (q0, q27) → 29.
- **Stash.** At END start 36 wires are live. Of these, **5 are stash** (3 root bits + the q33 carry + the k-threshold). P28 has 12 (evo32: 43 live, 30–31 injective).
- **The other four root bits** (q18–q21) are not stash during the walk. They are HMR'd at L9272–9282 and rebuilt at ops 9848–10068 (13 Tof) from q17 + word bits (q18 by FC's 6-AND program). The `Z q18 if b655` … `Z q21 if b658` fixups come right after each rebuild.
- **Budget.** The information-plus-stash budget is 31 + 5 = 36 out of 39. The remaining 3 wires are the ring / threshold temps of END and the 2 carries of the division rows.

## 3. Which mechanisms bought 44 → 39

| # | mechanism (TB39) | evidence | wire effect | Toffoli effect | vs our rules / LOWQ |
|---|---|---|---|---|---|
| M1 | **Family change**: in-place non-restoring division by a short odd divisor (d = 2Q+1, 9 bits, Q = 8-bit root). Digits are stored as remainder signs, there is no quotient register, there is no ROM, and the reverse half is the mirror. | stage map §1; fc_gen / g8 docstrings | phase state 36 against P28's 43 (−7); stash 5 against 12 | **−70.9 overall** (1379.4 against 1450.3) | Beyond R1–R5. It is LOWQ §3 "K1, odd-divisor division undone digit by digit". LOWQ judged it dead (13–26 Tof per digit one way). TB39 does **8 Tof per digit forward, 8–9.5 in the undo**, because the divisor is only 9–10 bits. **The LOWQ K1 price was 1.6–3× too pessimistic.** |
| M2 | **HMR now, pay after rebuild** for 4 root bits across END (cfg ep_retire q18–q21; rebuild programs; ep_lend hands the freed wires to the ring) | HMR at L9272–9282, rebuild at ops 9848–10068, `Z qN if b65x` right after each rebuild | **−4 wires through END.** Without it END would need about 43. | +15 (2 before the walk + 13 rebuild), i.e. **≈ 3.8 Tof per wire** (our E18 retire/rebuild: 34.5 T per wire) | Exactly LOWQ R-T5 / §4 item 1. The prediction "s = 7 → Q = 32 + s = 39" is **met literally**: the s = 7 stash is v (7 root bits), and 32 = 27 + 4 + 1. The LOWQ price (+28 at s = 11, +132 at s = 8, relative to P28) was far too high, because the family change made the base C lower. |
| M3 | MAIN word-bit retire (cfg w25ret: digit 24 is X-measured after its last reader and rebuilt as w25 = 1 + q21 + q20·w24, 1 CCX) | g8 `_retire_digit24` / `_rebuild_w25`; cfg | −1 wire over MAIN rows below 24 and the matching undo | +1 CCX each way | R3 (recompute a cheap AND instead of holding it) applied to a result bit |
| M4 | Width step: R1 HMR-early ("HMR q21 moved back over 5 ops") + relabel (interval colouring) | record `stack_dq18c.log`: "wires before 40, peak busy 39, labels after 39" | **−1 wire (40 → 39)** | 0 | **R1** plus our planned interval-colouring pass. TB39's HMR laziness is 10× lower than P28's (sum of gaps 2,149 against 20,956 ops; gap > 10: 53 against 272; `lazy.py`). |
| M5 | Narrow 2-clean-wire rows: carries HMR'd at once, phase debts deferred to the undo rows (forward 0 CZ, undo 7–10 CZ + 3 cond CCX) | row tables §1.3 | each forward row at base + 2 | Gidney cost, 8 per 10-bit row | **R2** (HMR now, pay the fixup later). Conditional Toffoli-like gates: 177 in TB39 against 183 in P28 (the same amount of R2). |
| M6 | Wire lending: q11 lent over H1's word un-add (X-measured, phase repaid by Cliffords, re-made by 1 AND) | record `b196lend_SOURCE.txt` | 0 (the same 39) | **−1.125** | R3 variant. Their DP "FC game L8 Cc3" = our fixup-DP idea. |
| M7 | Post passes: P1 (19 sites), affine −3, T-fold −1 T, R91 split-debt (b312 carry) | record log: emit 1401.87 → 1379.38 | 0 | **−22.5** | the same class as our relocate / affine / zpow passes |
| — | R4 (pay a product's debt at once), R5 (ROM resynthesis) | — | n/a | n/a | TB39 has no product15 and no ROM |

Summary: the 5 wires against P28 come mostly from **M1**, which shrinks the stash from a 12-bit residual to the 7-bit divisor, plus **M2** + **M4**. M1 also *lowers* C. M2 keeps END inside 39 and M4 makes the last −1.

A count from the other side:
- LOWQ's model gives Q = 27 + 4 + 1 + s with s = 7, i.e. 39.
- TB39 at the MAIN rows: 27 (dividend window + word) + 7 v + 4 k + 1 (q33) = 39. The w25 retire offsets the 2nd carry of the row add.

## 4. Breakeven for Q38 / Q37 and the cheapest wire

At TB39's C = 1616.8: **Q38 needs C ≤ 1659.3 (ΔC ≤ +42.5); Q37 needs C ≤ 1704.2 (ΔC ≤ +87.4).**

### 4.1 Q38: every width-39 op must lose one wire (3,305 ops in 166 clusters, rule gap ≤ 10)

Greedy idle-interval cover (`idle.py`). An idle interval means the wire holds a value but no op references it, so it can be retired by HMR and rebuilt by R-T5. **3 intervals cover all 3,305 ops:**

| interval | wire / value | ops@39 covered | retire price |
|---|---|---:|---|
| ops 6554–16417 (L6578–L16441) | **q33**, the held carry of H1 (born L6487, consumed in H1_undo L16441–16755) | **2,882** (all of MAIN, END, MAIN_undo) | HMR 0 + rebuild before L16441. The greedy-minimal determining set is **23 wires** at op 16417 (q0–q22) and 25 at op 6555. It is a long carry or comparator, so the rebuild is ≈ 19–22 AND [estimate: Gidney chain n − 1 with measurement erase; not SAT-minimised]. The Z kick is paid after the rebuild (Clifford). |
| ops 9848–24370 and 594–9261 | q35 (= k3 flag) | 382 + 41 | **impossible**: a flag carries information (k is in every injective set; E17/E22) |

**After the q33 retire** (`idle2.py`), 423 ops remain at 39, in 41 clusters:

| stage | ops | clusters |
|---|---:|---:|
| DIV1 | 12 | 2 |
| DIV2 | 6 | 1 |
| H1 | 23 | 3 |
| H1_undo | 196 | 18 |
| DIV2_undo | 150 | 13 |
| DIV1_undo | 36 | 4 |

Cover with the flags excluded, priced with `detq.py` at each interval end:

| cluster set | idle value | rebuild fan-in / price | verdict |
|---|---|---|---|
| DIV2 op 4776–4802 (6 ops) | q33 (a DIV2 carry) = **MAJ(q19, q26, q32)** | 1 AND (exact ANF: degree 2, 3 monomials) | cheap, +1 |
| DIV2_undo op 19284–20943 (12 ops) | q29 = **constant 1** (const token) | X / X, 0 Tof | free |
| DIV2_undo 18442–20762 (138 ops) | q22 (sign digit s0) | 17 wires | expensive as a retire (≈ 16 AND). Better: narrow the undo rows instead (below). |
| DIV1_undo 20924–23313 (36 ops) | q22 | 11 wires, degree 11, a comparator | about 10 AND as a retire; again, narrowing the rows is cheaper |
| DIV1 1587–3391 (12 ops) | q22 | 20 wires | narrow the rows instead |
| H1 5252–6697 (23 ops) and H1_undo 16299–18443 (196 ops) | q21 (root bit v6) | **not determined by the other live wires = information** | no retire. These must come from row or temp squeezing inside H1 and H1_undo. |
| H1 peak op 5372 / H1_undo peak op 17413 (`capinj_tb39_h1.txt`) | active temps, not idle | 5372: q32 = f(5 wires), q29 = f(8), q11 / q12 = f(10). 17413: **q37 = f(q3, q13)**, q30 = f(3), q31 = f(5), q32 = f(7), q33 = f(9) | low fan-in carry temps → recompute instead of hold (R3), about 1–2 AND per cluster. This is the basis of the 0.5–1 per cluster estimate. |

**Row-squeeze prices** (pebble2 nested model, exact for that model):
- n = 8: w 8 → 0, w 7 → 0.5, w 6 → 1.0, w 5 → 1.5, w 4 → 2.0.
- n = 9: w 7 → 1.0, w 6 → 1.5.

So −1 carry wire costs **+0.5 per row** in the w ≥ 5 regime. The undo rows of DIV1 and DIV2 run 5–7 wires above their forward rows for the same 8 Toffoli. TB39's narrow row is outside pebble2 (pebble2 is infeasible at w ≤ 2), so +0.5 per row is an upper-side estimate.

**Q38 estimate:**

| item | Tof-eq |
|---|---:|
| q33 rebuild | 19–22 |
| DIV2_undo 13 clusters × 0.5 | 6.5 |
| DIV1_undo 4 × 0.5 | 2 |
| DIV1 + DIV2 forward clusters (2 + 1; one of them is the MAJ, +1) | 1.5–3 |
| H1 + H1_undo 21 clusters × 0.5–1 (q11 lending already squeezes H1_undo) | 10.5–21 |
| rotation margin (same arithmetic) | 0 |
| **total** | **≈ +40 to +55** |

The breakeven is +42.5, so **Q38 is marginal and not closed**.

**Cheapest first experiment:** retire q33 over ops 6554–16417 at Q39, with an SAT- or DP-minimal rebuild of the carry. This needs the generator, because H1's carry chain must be re-emitted there. It frees a 39th wire across 87 % of the width-39 ops, so it is also a lever for a **Toffoli** gain at Q39: give the freed wire to the MAIN rows and the ring (the forward rows pay debts later, the undo rows already use ≥ 4 temps). A rigorous lower bound for the q33 rebuild is not available: the don't-cares (3.1 M of 2^23 patterns) block a Schnorr degree bound.

### 4.2 Q37: a second wire across MAIN / END / MAIN_undo

Covering the 4,199 ops at ≥ 38 after the q33 retire needs, over MAIN + END + MAIN_undo:
- either a flag (information, impossible);
- or data words q28 / q16 / q38 / q31. These are word or U bits that are idle for long stretches of MAIN_undo, but their fan-in is high, so a rebuild ≈ a reverse division row.

The row alternative:
- MAIN forward rows go from 2 clean wires to 1. That is the Cuccaro form, about 2(n − 1) ≈ 17 against 8 Tof per row.
- That is about +9 × (19 forward rows + ~30 undo clusters).

**This is far above the +87.4 breakeven. Q37 is dead by count inside this family.** The next family-level lever would be a word or U encoding that frees a wire in MAIN itself (for example, retiring more top word bits by R3 relations, as w25ret already does). Each further bit's relation degree grows; FC's q18 program needs 6 AND.

## 5. What this means for our generator (src/gen_invsqrt)

1. **The 44Q replay base is the wrong family for M2.** The generator should add a K1/FC-family pipeline:
   - norm → 8-bit root → centre → DIV1 → DIV2 → H1 → MAIN (short-divisor non-restoring rows, digits in place) → k-routed phase → mirror.
   - Its per-row cost (8 Tof for a 10-bit window, 2 clean wires) is the number to reproduce first.
2. **R-T5 ("HMR now, pay after rebuild") is confirmed as the width lever**, at 3.8 Tof per wire for low-fan-in values (root bits rebuilt from the word top). It belongs in `passes/` as planned (LOWQ §6.2).
3. **The first own lever on top of TB39**: q33 retire over 6554–16417 (Q38 trial or a Q39 Toffoli trial), then narrow the undo rows by one wire. Needs the generator; TB39's generator is public (Apache-2.0) but was not run here.
4. **Correct LOWQ §3/§4:**
   - K1 "dead, ~2,600" is refuted by construction: C = 1616.8 at Q39.
   - The info floor of 29 is attained.
   - The "s = 7 → Q39" row of the HMR-postpay family is realised.
