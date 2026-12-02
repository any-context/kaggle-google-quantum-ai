"""mliston DQI base for gen_dqi: the 32.30740 kit's DQI compiler, built FROM SOURCE (prize-eligible route, no file A).

Source: Kaggle dataset mliston/vqcc-milestone-generators-32-30740, generators/dqi/ (Apache-2.0), vendored unchanged in
build/gen/vendor/mliston_dqi/kit/dqi (MANIFEST.sha256 there). The kit runs on Syed Asad Ali's v12 decoder source
(archive 49e2b331, inside the kit) and extends it (credits: kit CREDITS.md section C).

What build() does (our code; it replicates the provisioning of the kit's own rebuild.py, which we read but never run):
  1. copy kit/dqi/repo to a fresh WORK/mliston_run/repo (writable), rename source_zip -> source.zip (dataset hosts
     unpack *.zip, the kit stores it under another name), link the official data dir as repo/official/2026-10-27;
  2. check the kit.json hashes (Syed archive, official kickmix.so and DQI verifier);
  3. provision WORK/mliston_run/build/{code,src,home} as tools/dqi_pair_v12/sandbox.py does;
  4. run the frozen entry (runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit/frozen_entry.py) with the repo
     .venv CPython 3.13 + numpy under `python -I -B`, env -i, one BLAS thread, inside bubblewrap (no network, read-only
     root, private /tmp -- the kit writes /tmp/conf_build -- and ~/.kaggle, ~/.ssh masked; only WORK/mliston_run is
     writable). --no-sandbox drops bwrap (then /tmp/conf_build is the real /tmp).
  5. check sha256 == 3c03fa53 (the kit's published output, Q890).

No published circuit is read by the build (checked by strace, see build/gen/gen-dqi-mliston/NOTES.md); the kernel tables
J_A / J_B (tools/dqi_pair_v12/ja_terms.py, jb_terms.py) are DATA decoded by mliston from Syed's compiled v13 decoder --
listed as a caveat in the notes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KIT = REPO / 'build/gen/vendor/mliston_dqi/kit/dqi'
OFFICIAL = REPO / 'data'
PY313 = os.environ.get('GEN_DQI_PY313', str(REPO / '.venv/bin/python'))
WANT_SHA = '3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3'
ENTRY_REL = 'runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit/frozen_entry.py'


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


TAG_HOOK = Path(__file__).resolve().parent / 'tools/mliston_tag_hook.py'
FULL_MARK = "elif a.mode == 'full':\n"


def _provision(top: Path, tag_hook: bool = False, kernels: bool = True, layers=()) -> tuple[Path, Path]:
    root = top / 'repo'
    shutil.copytree(KIT / 'repo', root, symlinks=True)
    for d, _, fs in os.walk(root):
        for x in [d] + [os.path.join(d, f) for f in fs]:
            if not os.path.islink(x):
                os.chmod(x, os.stat(x).st_mode | 0o200)
    kit = root / 'runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit'
    if (kit / 'source_zip').is_file() and not (kit / 'source.zip').exists():
        (kit / 'source_zip').rename(kit / 'source.zip')
    (root / 'official').mkdir()
    (root / 'official/2026-10-27').symlink_to(OFFICIAL.resolve(), target_is_directory=True)
    cfg = json.loads((root / 'tools/dqi_public_cut18/kit.json').read_text())
    src = root / cfg['archive']['path']
    assert sha256(src) == cfg['archive']['sha256'], 'Syed v12 archive hash'
    for rel, h in cfg['host_inputs'].items():
        assert sha256(OFFICIAL / rel) == h, f'official input {rel} differs from the kit record'
    out = top / 'build'
    out.mkdir()
    for d in ('home', 'code', 'src'):
        (out / d).mkdir()
    pair = root / 'tools/dqi_pair_v12'
    for p in pair.glob('*.py'):
        shutil.copy(p, out / 'code' / p.name)
    shutil.copy(root / 'tools/dqi_public_cut18/notebook/retain.py', out / 'code' / 'retain.py')
    for p in ('LICENSE', 'NOTICE'):
        shutil.copy(pair / p, out / 'code' / p)
    shutil.copy(src, out / 'src/dqi_source_zip')
    if not kernels:   # strict variant: no J_A / J_B tables (decoded from Syed's compiled v13 circuit)
        ce = out / 'code/confluent_ext.py'
        t = ce.read_text()
        for flag in ('USE_JA', 'USE_JB'):
            assert t.count(f'{flag} = True ') == 1
            t = t.replace(f'{flag} = True ', f'{flag} = False ')
        ce.write_text(t)
    # Own layers: our files, exec'd in order in the globals of the kit's component.py at the start of its production
    # 'full' branch (names there: b = the circuit builder, V7 = Syed's pipeline module, CE = the kit's extractor
    # module, inst, a = the argparse namespace, CODE). tag_hook=True is the stage-tag layer (analysis).
    layers = ([TAG_HOOK] if tag_hook else []) + [Path(x) for x in layers]
    if layers:
        comp = out / 'code/component.py'
        t = comp.read_text()
        assert t.count(FULL_MARK) == 1
        lines = ''
        for i, src in enumerate(layers):
            name = f'_own_layer_{i}_{src.stem}.py'
            shutil.copy(src, out / 'code' / name)
            lines += f"    exec(compile((CODE / {name!r}).read_text(), {name!r}, 'exec'))\n"
        comp.write_text(t.replace(FULL_MARK, FULL_MARK + lines))
    return root, out


def build(work: Path, sandbox: bool = True, trace: bool = False, cpu: str = '0', tag_hook: bool = False,
          kernels: bool = True, layers=(), name: str | None = None, log=print) -> Path:
    """Build the mliston DQI from source into WORK/mliston_run/build/dqi.kmb (sha checked); reuse if present.
    layers: own layer files (see _provision); name: directory suffix for a build with layers (WORK/mliston_<name>).
    Any variant (layers, tag_hook, kernels=False) is rebuilt every time and is not checked against 3c03fa53."""
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    layers = [Path(x).resolve() for x in layers]
    variant = not kernels or tag_hook or bool(layers)
    assert not layers or name, 'a build with own layers needs a name'
    top = work / ('mliston' + (f'_{name}' if name else '') + ('_tagged' if tag_hook else '')
                  + ('_nokern' if not kernels else '') + ('' if variant else '_run'))
    kmb = top / 'build/dqi.kmb'
    if not variant and kmb.exists() and sha256(kmb) == WANT_SHA:
        log(f'mliston: reuse {kmb} (sha {WANT_SHA[:8]})')
        return kmb
    if top.exists():
        shutil.rmtree(top)
    top.mkdir()
    root, out = _provision(top, tag_hook, kernels, layers)
    entry = root / ENTRY_REL
    inner = ['/usr/bin/env', '-i', 'PATH=/usr/bin:/bin', f'HOME={out}/home', 'OPENBLAS_NUM_THREADS=1',
             'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'taskset', '-c', cpu]
    if trace:
        inner += ['/usr/bin/strace', '-f', '-qq', '-e', 'trace=open,openat,execve', '-o', str(out / 'strace.log')]
    inner += [PY313, '-I', '-B', str(entry), '--src', str(out / 'src'),
              '--official', str(root / 'official/2026-10-27'), '--out', str(out)]
    home = Path.home()
    masks = [x for d in ('.kaggle', '.ssh') if (home / d).is_dir() for x in ('--tmpfs', str(home / d))]
    box = ['bwrap', '--unshare-net', '--die-with-parent', '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc',
           '--tmpfs', '/tmp', *masks, '--bind', str(top), str(top), '--chdir', str(out)]
    argv = (box if sandbox else []) + inner
    log(f'mliston: frozen entry in {top} (sandbox={sandbox}, about 5 min)')
    t0 = time.time()
    with open(out / 'run.stdout', 'x') as so, open(out / 'run.stderr', 'x') as se:
        rc = subprocess.run(argv, stdout=so, stderr=se, stdin=subprocess.DEVNULL, cwd=out).returncode
    res = dict(exit_code=rc, seconds=round(time.time() - t0, 1))
    if kmb.exists():
        res['dqi_sha256'] = sha256(kmb)
        res['match'] = res['dqi_sha256'] == WANT_SHA
    (top / 'rebuild.json').write_text(json.dumps(res, indent=1))
    if variant:
        if rc != 0:
            raise RuntimeError(f'mliston variant build failed: {res}; see {out}/run.stderr')
        log(f'mliston variant (tag_hook={tag_hook}, kernels={kernels}, layers={[x.name for x in layers]}): {kmb} sha {res.get("dqi_sha256", "?")[:8]} '
            f'({res["seconds"]} s)')
        return kmb
    if rc != 0 or not res.get('match'):
        raise RuntimeError(f'mliston build failed or differs: {res}; see {out}/run.stderr')
    log(f'mliston: built {kmb} sha {WANT_SHA[:8]} == published 3c03fa53 ({res["seconds"]} s)')
    return kmb


def tb_retain(src: Path, work: Path, affine: bool = False, log=print) -> Path:
    """ThemBones exact retained products (dqi_pp_gvn + dqi_pp_ret, Apache-2.0) via shade012's driver
    (milestone_decoder_source_post.py, Apache-2.0), run from a temp copy with the numba Python, on our own build output.
    --affine: shade012's variant that shares products modulo Clifford updates. Returns WORK/tb_retained[_affine]/dqi.kmb."""
    from . import base_syed as BS
    import tempfile
    work = Path(work).resolve()
    src = Path(src).resolve()
    out = work / ('tb_retained_affine' if affine else 'tb_retained')
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    tools = Path(tempfile.mkdtemp(prefix='shade_', dir=work))
    shutil.copytree(BS.SHADE, tools / 'src')
    home = tools / 'home'
    home.mkdir()
    argv = [BS.NUMBA_PY, '-I', '-B', str(tools / 'src/milestone_decoder_source_post.py'), str(src), str(out / 'dqi.kmb'),
            '--tools', str(tools / 'src/third_party/thembones')] + (['--affine'] if affine else [])
    log(f'tb_retain: {"affine " if affine else ""}ThemBones gvn + ret on {src}')
    r = subprocess.run(argv, env=BS._clean_env(home, NUMBA_CACHE_DIR=home / 'numba'), cwd=home,
                       capture_output=True, text=True)
    (out / 'retain.log').write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f'tb_retain failed ({r.returncode}); see {out / "retain.log"}')
    shutil.rmtree(tools)
    log(f'tb_retain: {out / "dqi.kmb"} sha {sha256(out / "dqi.kmb")[:8]}')
    return out / 'dqi.kmb'
