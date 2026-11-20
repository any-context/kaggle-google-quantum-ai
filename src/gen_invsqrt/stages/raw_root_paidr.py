"""Stage raw_root_paidR (ledger group G).

M0a: `generate` is a pass-through of the P28 replay block (GENERATED = False).
Replace the body with the real generator and set GENERATED = True; the contract is the boundary state
recorded by `gen_invsqrt.tests.boundary` (live wires + value hash at entry and exit of this stage).
"""
from .. import replay

NAME = 'raw_root_paidR'
GENERATED = False


def generate(ctx) -> list[str]:
    return replay.block(NAME, ctx.replay_base)
