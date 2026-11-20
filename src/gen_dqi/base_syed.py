"""Syed Asad Ali v12 DQI base for gen_dqi: built FROM SOURCE (prize-eligible route).

Stages (each checked by SHA-256 against the published record):

  raw        Syed v12 DQI builder (dataset syed3000/vqcc-own-circuit-portfolio v12, dqi_source_zip 49e2b331,
             Apache-2.0), vendored in build/gen/vendor/syed_v12_dqi/dqi_source. We copy it into a fresh work dir and
             run its own build.sh there with a clean environment (CPython 3.13 + numpy = repo .venv; the official
             kickmix.so and verify_submission_dqi.py from data/). Output 7cbe8ecf (Q889, 384,003 static
             Toffoli-like), ~50 s, ~1 GB RSS.
  retained   exact retained products by team ThemBones' value numbering + retained-product emitter
             (dqi_pp_gvn.py / dqi_pp_ret.py, Apache-2.0) as driven by shade012's milestone_decoder_source_post.py
             (dataset shade012/vqcc-circuit-generators-and-femoco-model-inputs, Apache-2.0), vendored in
             build/gen/vendor/shade012_dqi. Run from a temp copy with a numba Python (NUMBA_PY). Output d19eebb3
             (-321 static, 161 chains), ~15 s, ~6 GB RSS.

Our own passes (gen_dqi.passes) then run on the `retained` circuit (build.py --base syed).
No published circuit is an input anywhere in this module.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SYED = REPO / 'build/gen/vendor/syed_v12_dqi/dqi_source'
SHADE = REPO / 'build/gen/vendor/shade012_dqi/decoder_build_source'
ENGINE_DIR = REPO / 'data/kickmix'
VERIFIERS_DIR = REPO / 'data/verifiers'
PY313 = os.environ.get('GEN_DQI_PY313', str(REPO / '.venv/bin/python'))
NUMBA_PY = os.environ.get('GEN_DQI_NUMBA_PY', '/home/koki/tools/hy3d-venv/bin/python')

RAW_SHA = '7cbe8ecf6f6e9743529b574f019504bb1712ce06fbb570c719ce9d9e2c914cd9'
RETAINED_SHA = 'd19eebb3cedf986d7f278500596a3ac593fc292803c181c8229c3e32ebe636ff'


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def _clean_env(home: Path, **extra):
    env = dict(PATH='/usr/bin:/bin', HOME=str(home), TMPDIR=str(home), LANG='C.UTF-8')
    env.update({k: str(v) for k, v in extra.items()})
    return env


def build_raw(work: Path, log=print) -> Path:
    """Run Syed's build.sh from a fresh copy; returns the path of the raw dqi.kmb (sha checked)."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    out = work / 'raw'
    if (out / 'dqi.kmb').exists() and sha256(out / 'dqi.kmb') == RAW_SHA:
        log(f'raw: reuse {out / "dqi.kmb"} (sha {RAW_SHA[:8]})')
        return out / 'dqi.kmb'
    src = Path(tempfile.mkdtemp(prefix='syed_src_', dir=work))
    shutil.copytree(SYED, src / 'dqi_source')
    scratch = Path(tempfile.mkdtemp(prefix='syed_work_', dir=work))
    log(f'raw: Syed v12 build.sh in {src} (about 1 min)')
    r = subprocess.run(['bash', str(src / 'dqi_source/build.sh'), str(ENGINE_DIR), str(VERIFIERS_DIR), str(out)],
                       env=_clean_env(scratch, PY=PY313, WORK=scratch / 'w'), cwd=scratch,
                       capture_output=True, text=True)
    (work / 'raw_build.log').write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f'Syed build.sh failed ({r.returncode}); see {work / "raw_build.log"}')
    got = sha256(out / 'dqi.kmb')
    assert got == RAW_SHA, f'raw build sha {got} != {RAW_SHA}'
    shutil.rmtree(src)
    shutil.rmtree(scratch)
    log(f'raw: built {out / "dqi.kmb"} sha {got[:8]} == published 7cbe8ecf')
    return out / 'dqi.kmb'


def build_retained(raw: Path, work: Path, log=print) -> Path:
    """ThemBones exact retained products on the raw build (shade012 driver, temp copy); sha checked."""
    work = Path(work)
    out = work / 'retained'
    if (out / 'dqi.kmb').exists() and sha256(out / 'dqi.kmb') == RETAINED_SHA:
        log(f'retained: reuse {out / "dqi.kmb"} (sha {RETAINED_SHA[:8]})')
        return out / 'dqi.kmb'
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    tools = Path(tempfile.mkdtemp(prefix='shade_', dir=work))
    shutil.copytree(SHADE, tools / 'src')
    home = tools / 'home'
    home.mkdir()
    log('retained: ThemBones dqi_pp_gvn + dqi_pp_ret (exact links) via shade012 driver')
    r = subprocess.run([NUMBA_PY, '-I', '-B', str(tools / 'src/milestone_decoder_source_post.py'), str(raw),
                        str(out / 'dqi.kmb'), '--tools', str(tools / 'src/third_party/thembones')],
                       env=_clean_env(home, NUMBA_CACHE_DIR=home / 'numba'), cwd=home,
                       capture_output=True, text=True)
    (work / 'retained.log').write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f'retention post-pass failed ({r.returncode}); see {work / "retained.log"}')
    got = sha256(out / 'dqi.kmb')
    assert got == RETAINED_SHA, f'retained sha {got} != {RETAINED_SHA}'
    shutil.rmtree(tools)
    log(f'retained: {out / "dqi.kmb"} sha {got[:8]} == shade012 record d19eebb3')
    return out / 'dqi.kmb'


def build(work: Path, stage: str = 'retained', log=print) -> Path:
    raw = build_raw(work, log=log)
    if stage == 'raw':
        return raw
    return build_retained(raw, work, log=log)
