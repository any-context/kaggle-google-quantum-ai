"""Unit checks for base_dziy155 (no build): kmx op codec, the 769 affine-carry matcher, the 772 span patcher.

    cd src && ../.venv/bin/python -m gen_invsqrt.tests.test_dziy155 [--kmb build/gen/gen-sources/inv/dziy155/invsqrt.kmb]

With --kmb it also checks that the codec round-trips that file to the same kmb bytes.
"""
from __future__ import annotations

import argparse
import tempfile
from fractions import Fraction
from pathlib import Path

from gen_invsqrt import base_dziy155 as D


def test_codec():
    for s in ('Z_POW q6 0.2500000074513263124791062619323156468453817069530487060546875', 'CCX q23 q35 q21',
              'HMR q21 b670', 'CZ q23 q35 if b670', 'Z_POW q21 0.25', 'Z_POW q6 1.75'):
        assert D.op_text(D.parse_line(s)) == s, s
    a = Fraction(12345, 1 << 63)
    assert Fraction(D.frac_text(a)) == a
    assert D.z_class(Fraction(1, 4)) == 't' and D.z_class(Fraction(1, 2)) == 'clifford'
    assert D.z_class(Fraction(1, 1 << 40)) == 'rotation'


def test_affine_carry():
    blk = ['CCX q29 q21 q30', 'CX q29 q30', 'CX q21 q30', 'CX q30 q28', 'CX q21 q30', 'CX q29 q30', 'HMR q30 b7',
           'CZ q29 q21 if b7']
    ops = [D.parse_line(x) for x in ['X q1'] + blk + ['X q2']]
    out, n = D.affine_carry(ops)
    assert n == 1 and [D.op_text(o) for o in out] == ['X q1', 'CX q29 q28', 'X q2']
    used = ops + [D.parse_line('X q3 if b7')]          # measurement bit read elsewhere -> no rewrite
    assert D.affine_carry(used)[1] == 0


def test_span_patch():
    ops = [D.parse_line(x) for x in ('X q0', 'X q1', 'X q2', 'X q3')]
    p = [{'start': 1, 'stop': 3, 'old': ['X q1', 'X q2'], 'new': ['CX q1 q2']}]
    a = D.span_patches(ops, p)
    b = D.span_patches([D.parse_line('X q9')] + ops, p, content_match=True)
    assert [D.op_text(o) for o in a] == ['X q0', 'CX q1 q2', 'X q3']
    assert [D.op_text(o) for o in b] == ['X q9', 'X q0', 'CX q1 q2', 'X q3']
    try:
        D.span_patches([D.parse_line('X q9')] + ops, p)
        raise AssertionError('index patch on a shifted base must fail')
    except RuntimeError:
        pass


def test_roundtrip(kmb: Path):
    h, ops = D.read_kmb(kmb)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / 'x.kmb'
        D.write_kmb(h, ops, out)
        assert D.sha256(out) == D.sha256(kmb), 'codec round trip changed the kmb'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--kmb', type=Path)
    a = ap.parse_args()
    test_codec()
    test_affine_carry()
    test_span_patch()
    if a.kmb:
        test_roundtrip(a.kmb)
    print('test_dziy155: OK')
