# gen_invsqrt.q37 -- own stage builders toward a Q37 invsqrt (milestone (b), not yet a full circuit)

Own code. Stage structure after team ThemBones' FC kit (Apache-2.0, `build/gen/vendor/thembones_inv`) and the
register-level decode of the public Q37 blob (`tools/inv_decode`, `build/gen/inv-q37-gen/NOTES.md`). Nothing here
copies the 8befe348 gate list. Run from `src/` with `../.venv/bin/python`.

| module | what it builds | full-domain status (all 3,133,452 x) |
|---|---|---|
| `kit.py` | `Circ` (alloc / free, per-stage peak, `strict` width cap), temporary AND (`ANDC` 1 Toffoli, `ANDE` = HMR + CZ if b), `mirror`, `kmx_lines` | - |
| `psim.py` | packed simulator for kit ops (64 inputs per word, ANDE asserted, live-width trace, rotation angle per input) | ~1 s per 2,000 ops |
| `arith.py` | `add` (Gidney if `room()` allows, else Cuccaro; constant low bits resolved without wires; 1-2 constant high bits taken by a carry-out increment), `fadd` (framed +/-) | random layouts exact, mirror exact |
| `norm.py` | NORM x -> n = x 4^k in [2^20, 2^22), k binary (4 flags allocated one by one) | exact; peak 37 (F3 test: 22 + 1 + 14 chain temps); 84 Tof |
| `root.py` | ROOT (any L digits, radicand n >> sh, sign-as-digit in place); `centre9`: delta = n - (4 Q9 + 2)^2 on 14 wires | ROOT9 + CENTRE exact, peak 37, 54 Tof; ROOT14 (64 n) exact, peak 37, 150 Tof |
| `div.py` | MAIN Y = N / d9 on a plain two's-complement M = N - 2^35 at precision 2^p; exact rows b = 25 .. p, rounded-divisor tail b < p | word == `model.main_div` on every input (p = 8 .. 11); row-boundary register == R_b exactly; width 35 - p + 12 (+1 in the m = 1 tail row): p = 11 -> 37 |
| `model.py` | exact integer chain model (NORM, Q9 centre, N = 2^35 (1 + e)^(-1/2), MAIN rows/tail, word) -> err / tol table | `python -m gen_invsqrt.q37.model [p ...]` |

Tests: `python -m gen_invsqrt.tests.test_q37 [--quick]` (arith, NORM+ROOT9+CENTRE, ROOT14, MAIN p = 8 / 11; ~7 s).

## Width / precision law of MAIN (measured)

MAIN holds the dividend register (35 - p wires: 11-wire window + unconsumed dividend + digits), v (8), k (4) and
one adder wire in the m = 1 tail row. Word error of the plain chain with exact N rounded to 2^p
(`model.py`, all inputs, err / tol, tol = 2^-24 / sqrt x):

| p | MAIN width | err / tol (raw) | after best constant | after LP on word bits |
|---:|---:|---|---:|---:|
| 8 | 40 | -0.74 .. +0.40 | 0.57 | - |
| 9 | 39 | -1.07 .. +0.90 | 0.996 | 0.90 |
| 10 | 38 | -1.76 .. +1.97 | 1.89 | 1.66 |
| 11 | **37** | -3.56 .. +4.26 | 4.01 | 3.57 |

With an EXACT tail (p more low wires, so not at this width) the error would be -0.50..+0.49 (p = 10) and
-0.74..+0.74 (p = 11): the whole excess is the rounded-divisor tail. So a refinement-free (exact-word) design binds MAIN at 39-40 wires; Q37 needs p = 11 plus a nonlinear phase
refinement of the tail / final-remainder error (the public Q37 blob's word error is -3.0 .. +8.0 units, fixed by
nonlinear functions of (Y >> 2, k) in its PHASE), or a tail that stays exact at fixed width.
