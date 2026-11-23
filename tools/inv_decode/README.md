# inv_decode -- read-only decoding tools for invsqrt circuits (own code)

Used by `build/gen/gen-inv-q37` to decode the public Q37 blob (d2148a7c / P32X 8befe348) into a stage-level design.
All tools simulate with `src/gen_invsqrt/tests/sim.py` (full domain, HMR seed 1) and never modify a circuit.
Run with the repo venv from this folder (or with `tools/inv_decode` on `sys.path`).

| tool | what it does |
|---|---|
| `span.py` | `Sampler` (state at chosen ops on NS sampled inputs as GF(2) vectors), `Basis` (affine span), `int_bits` (bit vectors of a hypothesised integer register f(x, n, k), sign-extension planes dropped) |
| `cross.py REF CUTS TGT STEP [OUT]` | is the live state of circuit REF at each cut contained (up to an affine map) in circuit TGT at some op? Finds shared stages between families even after affine relabels |
| `acct.py KMX OPS` | width accounting: dim of the wire span shared with logical groups (k, Q8, Q14 low bits, n, top word bits) |
| `wordfit.py KMX OP [A]` | least-squares fit of 2^A/sqrt(n) on the wires; a binary word shows power-of-two weights and a residual of a few units |
| `frames.py [MINW] KMX` | lists add/sub row frames `(X t; CX s t)*` (sign wire s), i.e. the rows of TB-style non-restoring dividers |
| `tests/test_inv_decode.py` | unit checks (affine span on a toy circuit, word fit) |

Caveat: span membership is tested on 4096 sampled inputs (false positive ~2^-4000); `wordfit` uses 300k inputs.
