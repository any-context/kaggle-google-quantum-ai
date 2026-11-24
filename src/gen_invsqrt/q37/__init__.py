"""gen_invsqrt.q37 -- own stage builders toward a Q37 invsqrt generator (milestone (b), notes/GEN_LEDGER.md).

kit.py    circuit builder (wire accounting per stage, temporary AND with measurement erase, mirror) + kmx writer
psim.py   packed full-domain simulator for kit op lists (all 3,133,452 inputs, 64 per uint64 word)
arith.py  in-place adders (Gidney / Cuccaro with constant operands), framed +-add
norm.py   NORM  x -> n = x 4^k in [2^20, 2^22), k binary on 4 flags
root.py   ROOT  non-restoring square root in place (any digit count), digits stored as remainder signs
div.py    non-restoring divider rows by d = 2 Q + 1 (MAIN and MID divisions), exact rows + rounded-divisor tail
model.py  exact integer model of the chain: word error / tolerance on all inputs per design parameter
Design credit: the stage structure follows team ThemBones' FC kit (Apache-2.0, vendored in
build/gen/vendor/thembones_inv) and the register-level decode of the public Q37 blob (tools/inv_decode); the code here
is our own.
"""
