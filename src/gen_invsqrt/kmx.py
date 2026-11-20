"""kmx text helpers: read a circuit as kmx lines, write binary kmb, condition-depth bookkeeping.

A circuit is handled as a list of kmx text lines (no trailing newline).  The binary `.kmb` is always written
through kickmix (`Circuit.from_file(txt).to_file(out, format='kmb')`, AGENTS.md §5): a text kmx named `.kmb`
passes locally but fails on Kaggle.
"""
from __future__ import annotations

import hashlib
import io
import os
import tempfile
from pathlib import Path


def read_lines(path: str | os.PathLike) -> list[str]:
    """Read a .kmb (binary) or .kmx (text) circuit as kmx lines."""
    path = Path(path)
    if path.suffix == '.kmb':
        import kickmix as km
        with tempfile.TemporaryDirectory() as td:
            t = Path(td) / 'c.kmx'
            km.Circuit.from_file(str(path), format='kmb').to_file(str(t), format='kmx')
            text = t.read_text()
    else:
        text = path.read_text()
    lines = text.split('\n')
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def write_kmb(lines: list[str], out: str | os.PathLike) -> str:
    """Write kmx lines as a binary kmb; returns the file sha256."""
    import kickmix as km
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = '\n'.join(lines) + '\n'
    c = km.Circuit.from_file(io.StringIO(text), format='kmx')
    c.to_file(str(out), format='kmb')
    return sha256(out)


def write_kmx(lines: list[str], out: str | os.PathLike) -> None:
    Path(out).write_text('\n'.join(lines) + '\n')


def sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def cond_depth(lines: list[str]) -> list[int]:
    """depth[i] = PUSH_CONDITION nesting depth *before* line index i (0-based); len = len(lines) + 1."""
    d, out = 0, []
    for l in lines:
        out.append(d)
        k = l.split(' ', 1)[0]
        if k == 'PUSH_CONDITION':
            d += 1
        elif k == 'POP_CONDITION':
            d -= 1
    out.append(d)
    return out


def is_header(line: str) -> bool:
    k = line.split(' ', 1)[0]
    return k in ('APPEND_TO_REGISTER', 'REGISTER')
