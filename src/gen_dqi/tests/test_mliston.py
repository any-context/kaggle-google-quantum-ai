"""Tests of the mliston route (own code).

    cd src && ../.venv/bin/python -m gen_dqi.tests.test_mliston            # vendor manifest + provisioning checks (~10 s)
    cd src && ../.venv/bin/python -m gen_dqi.tests.test_mliston --full     # + rebuild from a fresh temp dir == 3c03fa53,
                                                                           #   + our passes == db78cc48 (~4 min, ~4 GB)
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = 'gen_dqi.tests'

from .. import base_mliston as B, kmb as K  # noqa: E402
from ..passes import PASSES  # noqa: E402

PF1_SHA = 'db78cc480b6b8e2a744c733d3e7b36eb9f2a1833332cdba9865c02932197acf2'


def test_manifest():
    vend = B.KIT.parents[1]
    bad = []
    for line in (vend / 'MANIFEST.sha256').read_text().splitlines():
        h, rel = line.split(None, 1)
        p = vend / 'kit' / rel.lstrip('./')
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            bad.append(rel)
    assert not bad, bad
    print('manifest OK')


def test_provision():
    with tempfile.TemporaryDirectory(dir=B.REPO / 'build/gen/gen-dqi-mliston') as t:
        top = Path(t) / 'run'
        top.mkdir()
        root, out = B._provision(top)
        assert (root / 'runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit/source.zip').is_file()
        assert (out / 'src/dqi_source_zip').is_file() and (out / 'code/retain.py').is_file()
        (Path(t) / 'run2').mkdir()
        _, out2 = B._provision(Path(t) / 'run2', kernels=False)
        ce = (out2 / 'code/confluent_ext.py').read_text()
        assert 'USE_JA = False ' in ce and 'USE_JB = False ' in ce
    print('provision OK (hash checks of the Syed archive and official inputs pass; strict variant flags set)')


def test_full():
    with tempfile.TemporaryDirectory(dir=B.REPO / 'build/gen/gen-dqi-mliston') as t:
        kmb = B.build(Path(t))
        assert B.sha256(kmb) == B.WANT_SHA
        k = K.read(str(kmb))
        for name in ('leaf19', 'measure_first'):
            k, _ = PASSES[name](k)
        out = Path(t) / 'pf1.kmb'
        h = K.write(k, str(out))
        assert h['sha256'] == PF1_SHA, h
        shutil.rmtree(Path(t) / 'mliston_run')
    print('full OK: 3c03fa53 -> db78cc48')


if __name__ == '__main__':
    test_manifest()
    test_provision()
    if '--full' in sys.argv:
        test_full()
    print('ALL PASS')
