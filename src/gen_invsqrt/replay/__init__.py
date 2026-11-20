"""Replay blocks: P28 stage blocks stored as data (see cut.py for provenance and LICENSE/NOTICE in p28/)."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def manifest(base: str = 'p28') -> dict:
    return json.loads((HERE / base / 'MANIFEST.json').read_text())


def block(stage: str, base: str = 'p28', check: bool = True) -> list[str]:
    """kmx lines of one stage block (provenance '#' lines stripped); sha-checked against the manifest."""
    m = manifest(base)
    for b in m['blocks']:
        if b['stage'] == stage:
            lines = [l for l in (HERE / base / b['file']).read_text().split('\n') if l and not l.startswith('#')]
            if check:
                h = hashlib.sha256(('\n'.join(lines) + '\n').encode()).hexdigest()
                if h != b['sha256']:
                    raise ValueError(f'replay block {stage} sha mismatch (edited data file?)')
            return lines
    raise KeyError(stage)


def bounds(base: str = 'p28') -> dict[str, tuple[int, int]]:
    """stage -> (lo, hi) 1-based source kmx lines."""
    return {b['stage']: tuple(b['lines']) for b in manifest(base)['blocks']}
