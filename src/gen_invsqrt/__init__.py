"""gen_invsqrt — own invsqrt circuit generator (tier 3, docs/GENERATOR_PLAN.md, notes/GEN_LEDGER.md).

Milestone M0a scaffold (WP2): every stage can be emitted as `replay` (the P28 stage block stored as data in
`replay/p28/`, derived from maoxin123's public acc7b9c8 circuit, Apache-2.0, plus our own final-tail port)
or as `gen` (the stage module's own generator; initially a pass-through of the replay block).

Entry point: `python -m gen_invsqrt.build --out X.kmb [--stage NAME=gen|replay ...] [--base p28|k6]`
(run from `src/` or with `PYTHONPATH=src`).
"""
from pathlib import Path

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]  # repo root
