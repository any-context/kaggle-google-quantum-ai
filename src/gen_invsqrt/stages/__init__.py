"""Stage registry.  One module per stage; each exposes `NAME`, `GENERATED` and `generate(ctx) -> list[str]`.

`GENERATED = False` means the module's `generate` is still a pass-through of the replay block (M0a);
flip it to True when the stage really synthesises its block (M0b progress is counted by these flags).

Stage names and order follow notes/GEN_LEDGER.md (17 Syed stage names mapped onto P28,
build/gen/recon/synthesis/chain_stages.json).  `prelude` is the register header (x on q0..q21).
"""
from __future__ import annotations

import importlib

# (stage name, module name)
STAGES: list[tuple[str, str]] = [
    ('prelude', 'prelude'),
    ('norm', 'norm'),
    ('root', 'root'),
    ('table1', 'table1'),
    ('coef1', 'coef1'),
    ('meta1+seed', 'meta1_seed'),
    ('product15', 'product15'),
    ('div_pre_phase', 'div_pre_phase'),
    ('div_phase', 'div_phase'),
    ('div_post_phase', 'div_post_phase'),
    ('table2', 'table2'),
    ('coef2', 'coef2'),
    ('invproduct', 'invproduct'),
    ('restore_coef_A', 'restore_coef_a'),
    ('raw_root_paidR', 'raw_root_paidr'),
    ('phase_debt', 'phase_debt'),
    ('root_inv', 'root_inv'),
    ('norm_inv', 'norm_inv'),
]
STAGE_NAMES = [s for s, _ in STAGES]
# Ledger stage groups (GEN_LEDGER 1b) -> work packages
GROUPS = {
    'A': ['norm'], 'B': ['root'], 'C': ['table1', 'coef1', 'meta1+seed', 'product15'],
    'D': ['div_pre_phase'], 'E': ['div_phase'], 'F': ['div_post_phase'],
    'G': ['table2', 'coef2', 'invproduct', 'restore_coef_A', 'raw_root_paidR', 'phase_debt'],
    'H': ['root_inv'], 'I': ['norm_inv'],
}


def module(stage: str):
    mod = dict(STAGES)[stage]
    return importlib.import_module(f'{__name__}.{mod}')


def resolve(name: str) -> str:
    """Accept a stage name, its module name, or case variants."""
    for s, m in STAGES:
        if name in (s, m) or name.lower() in (s.lower(), m.lower()):
            return s
    raise KeyError(f'unknown stage {name!r}; known: {STAGE_NAMES}')
