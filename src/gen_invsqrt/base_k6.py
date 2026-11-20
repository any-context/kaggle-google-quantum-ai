#!/usr/bin/env python3
"""Rebuild the public K=6 invsqrt circuit (4560ac0c..., 46 Q, official 78,765.64) from vendored sources.

Derived from (Apache-2.0, see build/gen/vendor/*/LICENSE and NOTICE):
  * Syed Asad Ali, invsqrt generator v12 (Kaggle dataset syed3000/vqcc-own-circuit-portfolio, invsqrt_source_zip):
    build.sh steps (copy src/, host files, @FG_ROOT@ relocation, tools/build_variant.py, tools/pipeline.sh,
    agents/composer/post_inplace.sh with agents/micro47/scripts/relocate_cs2.py).
  * Ali Haydar Ozdag (Kaggle: ahoirg), notebook qcc-invk6-k6c: driver.py / fork.py / patch_k6.py / k6data.json /
    angles.json / hold_pass_k6.py. This module re-implements the steps of driver.py main() up to the kmb, without
    the official verifier run (call tools/local_cv.py on the output for that).

Nothing from the vendored tree is imported into this process: the fork step and the generator run as subprocesses
from a temp copy (python -I), the tree's own shell pipeline runs as in the release.

    .venv/bin/python src/gen_invsqrt/base_k6.py OUT.kmb [--keep DIR] [--no-check] [--polish]

build_k6(out_kmb) -> dict(sha256, kmb, cost_model, proof_status, raw_sha256, tree (if kept), ...)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'build' / 'gen' / 'vendor'
SYED_ZIP = VENDOR / 'syed_v12_invsqrt' / 'invsqrt_source_zip'
K6_CODE = VENDOR / 'ahoirg_k6c' / 'code'
MANIFEST = VENDOR / 'MANIFEST.sha256'
KICKMIX_SO = ROOT / 'data' / 'kickmix' / 'kickmix.so'
VERIFIER_DIR = ROOT / 'data' / 'verifiers' / 'invsqrt'
DEFAULT_PY = str(ROOT / '.venv' / 'bin' / 'python')

K6_SHA256 = '4560ac0c017bf6d1bf27c73320f2e30c247a2a18143d58ff92a601f8bc20b218'
K6_RAW_SHA256 = 'b03c65e4db26fc41bbdbb9297d7cdb108a3f406eba31ac91fc88a1e281b8544e'
# polish = passes q21_k6 (maoxin a4d46b17 opcode edits, -2 Tof) + angle_lp (own minimax refit): official 78,673.57 at the default
# draw (expected 78,673.53; maoxin a4d46b17 78,673.54 is the same circuit up to the HMR draw, identical rotation charge)
K6_POLISH_SHA256 = '4ccaf602086ad0568b9a3a66bd5f63893c1b0dbca5cbe18546521dd54dc79ff0'
PASS_STATUS = 'PASS_EXACT_NATIVE_TEXT_ALL_REQUESTED_INPUTS_ALL_HMR_TRANSCRIPTS'
KSO_SHA = 'c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
VER_SHA = 'ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'

# driver.py (ahoirg k6c): the patch list; 8 table-specific Syed patches are dropped, patch_k6.py is appended
K6_PATCHES = ['patch_fwd_narrow.py', 'patch_endpoint_v9e2.py', 'patch_hret_sat_s15k7a.py', 'patch_seedinv.py',
              'patch_proddisp.py', 'patch_k6.py']
K6_DROPPED = ['patch_w47_body.py', 'patch_coefdisp.py', 'patch_coef2_q46.py', 'patch_h2ret.py', 'patch_donor_first60.py',
              'patch_ld_first20_56b8.py', 'patch_second46_c19_70nb1.py', 'patch_q47_decoder_resynth2.py']
POST = 'agents/micro47/scripts/relocate_cs2.py'
LEAK_VARS = ('DIVIDER_FORCE_CAP DIVIDER_PLACEHOLDER DIVIDER_RETIRE LD_FIRST_JSON LEAD_SECOND_JSON TK46_SECOND_JSON W2_E_HOLD '
             'W2_F_HOLD W2_R2 W2_V10_G1 W2_V9_FORM W2_V9_PLACEHOLDER FG NARROW PYTHONPATH').split()


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def check_vendor() -> None:
    """Every file listed in the vendor manifest has its pinned sha256."""
    bad = []
    for line in MANIFEST.read_text().splitlines():
        want, rel = line.split(None, 1)
        p = VENDOR / rel
        if not p.exists() or sha256(p) != want:
            bad.append(rel)
    if bad:
        raise RuntimeError('vendor manifest mismatch: %s' % bad)
    for p, want in ((KICKMIX_SO, KSO_SHA), (VERIFIER_DIR / 'verify_submission_invsqrt.py', VER_SHA)):
        if sha256(p) != want:
            raise RuntimeError('host file sha differs: %s' % p)


def _run(cmd, logf, env, cwd, timeout=7200):
    t = time.time()
    with open(logf, 'w') as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd, timeout=timeout).returncode
    if rc != 0:
        tail = open(logf, errors='replace').read()[-2500:]
        raise RuntimeError('step failed rc=%s: %s\n--- %s\n%s' % (rc, ' '.join(map(str, cmd))[:300], logf, tail))
    return round(time.time() - t, 1)


def prepare_tree(work: Path, py: str = DEFAULT_PY, log=print) -> dict:
    """Extract the Syed v12 release into WORK/release, make the relocated work tree WORK/tree, install the host files,
    and apply the ahoirg K6 fork (model json, digest literal, angle refit, pin cascade, hold_pass_k6 tool edit),
    plus patches/patch_k6.py + patches/k6data.json. Returns dict(tree, code, fork_report)."""
    work = Path(work).resolve()
    rel = work / 'release'
    with zipfile.ZipFile(SYED_ZIP) as z:
        z.extractall(rel)
    src = rel / 'invsqrt_source' / 'src'
    X = work / 'tree'
    if '@' in str(X) or any(c.isspace() for c in str(X)):
        raise RuntimeError('work path must not contain spaces or @: %s' % X)
    shutil.copytree(src, X)
    subprocess.run(['chmod', '-R', 'u+w', str(X)], check=True)
    off = X / 'work/c10/narrow/base/official'
    (off / 'kickmix').mkdir(parents=True, exist_ok=True)
    (off / 'verifier_invsqrt').mkdir(parents=True, exist_ok=True)
    shutil.copy(KICKMIX_SO, off / 'kickmix/kickmix.so')
    for f in ('__init__.py', 'nr_reference_circuit.py', 'verify_submission_invsqrt.py'):
        if (VERIFIER_DIR / f).exists():
            shutil.copy(VERIFIER_DIR / f, off / 'verifier_invsqrt' / f)
    base = os.path.abspath(X / 'work' / 'c10')
    n = 0
    for d, sub, files in os.walk(X):
        if os.path.abspath(d) == base:
            sub[:] = []
            continue
        for f in files:
            p = os.path.join(d, f)
            b = open(p, 'rb').read()
            if b'@FG_ROOT@' in b:
                assert f.endswith(('.py', '.sh')), p
                open(p, 'wb').write(b.replace(b'@FG_ROOT@', str(X).encode()))
                n += 1
    log('tree %s (relocated %d files)' % (X, n))
    # ---- ahoirg fork, run from a temp copy of the vendored code in an isolated interpreter
    code = work / 'k6code'
    shutil.copytree(K6_CODE, code)
    shutil.copy(code / 'hold_pass_k6.py', X / 'tools' / 'hold_pass_k6.py')
    rep_path = work / 'fork_report.json'
    prog = (
        'import sys, json\n'
        'code, X, out = sys.argv[1:4]\n'
        'sys.path.insert(0, code)\n'
        'import fork\n'
        'A = json.load(open(code + "/angles.json")); D = json.load(open(code + "/k6data.json"))\n'
        'rep = fork.fork_tree(X, D, A["digest"], angles=A, tool_edits=[("tools/pipeline.sh", \'$T/hold_pass.py "$IN"\', '
        '\'$T/hold_pass_k6.py "$IN"\')])\n'
        'json.dump(rep, open(out, "w"), indent=1)\n')
    _run([py, '-I', '-c', prog, str(code), str(X), str(rep_path)], work / 'fork.log', _env(X, py), cwd=str(work))
    rep = json.loads(rep_path.read_text())
    for f in ('patch_k6.py', 'k6data.json'):
        shutil.copy(code / f, X / 'patches' / f)
    log('fork ok: %d model files, %d digest literals, %d pinned files, %d rounds' % (
        len(rep['model_files']), len(rep['digest_files']), len(rep['pinned_files_changed']), len(rep['pin_rounds'])))
    return dict(tree=X, code=code, fork_report=rep)


def _env(X: Path, py: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in LEAK_VARS}
    env.update(PY=py, MG='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', FG=str(X),
               NARROW=str(X / 'work/c10/narrow'))
    return env


def generate(X: Path, name: str, patches=None, extra_patches=(), Q: int = 46, py: str = DEFAULT_PY, logdir=None) -> dict:
    """Run the patched generator (tools/build_variant.py) in tree X. extra_patches (absolute paths) go before patch_k6.py,
    as in the E20 gen45.sh. Returns the build.json dict plus the raw kmx/kmb paths."""
    X = Path(X)
    patches = list(patches or K6_PATCHES)
    args = []
    for p in patches:
        if p == 'patch_k6.py':
            for e in extra_patches:
                args += ['--patch', str(e)]
        args += ['--patch', str(X / 'patches' / p)]
    B = X / 'build'
    B.mkdir(exist_ok=True)
    logf = Path(logdir or X.parent) / ('gen_%s.log' % name)
    cmd = [py, str(X / 'tools/macrun.py'), str(X / 'tools/build_variant.py'), '--out', str(B), '--name', name, '--Q', str(Q)] + args
    s = _run(cmd, logf, _env(X, py), cwd=str(X), timeout=3000)
    d = json.loads((B / (name + '.build.json')).read_text())
    d.update(raw_kmx=str(B / (name + '.kmx')), raw_kmb=str(B / (name + '.kmb')), gen_seconds=s, gen_log=str(logf))
    return d


def finish(X: Path, raw_kmx, name: str = 'k6c', Q: int = 46, post: str | None = POST, py: str = DEFAULT_PY, logdir=None) -> dict:
    """The release's mechanical pipeline (hold pass [K6 wrapper], affine rewrite, Z_POW merge, compile, exact proof) and the
    declared post pass (relocate_cs2) with recompile + re-proof. Returns paths and the final build/proof records."""
    X = Path(X)
    F = X / ('final_' + name)
    logdir = Path(logdir or X.parent)
    env = _env(X, py)
    s1 = _run(['bash', str(X / 'tools/pipeline.sh'), str(raw_kmx), str(F), name, str(Q)], logdir / ('pipeline_%s.log' % name), env, cwd=str(X))
    s2 = 0.0
    if post:
        s2 = _run(['bash', str(X / 'agents/composer/post_inplace.sh'), str(F), name, str(X), post], logdir / ('post_%s.log' % name), env, cwd=str(X))
    b = json.loads((F / (name + '.build.json')).read_text())
    pr = json.loads((F / (name + '.proof.json')).read_text())
    kmb = F / (name + '.kmb')
    return dict(final_dir=str(F), kmb=str(kmb), sha256=sha256(kmb), cost_model=b['cost_model'], proof_status=pr['status'],
                proved_inputs=pr.get('proved_inputs'), final_text=str(F / 'final_text.kmx'), pipeline_seconds=s1, post_seconds=s2)


def polish_k6(kmx_path, out_kmb, log=print) -> dict:
    """K6 text -> q21_k6 pass -> angle_lp pass -> binary kmb (kickmix). Needs the official engine; ~3.5 min."""
    for p in (ROOT / 'src', ROOT / 'data' / 'kickmix'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from gen_invsqrt.kmx import read_lines, write_kmb, write_kmx
    from gen_invsqrt.passes.q21_k6 import apply_q21
    from gen_invsqrt.passes.angle_lp import refit
    lines = read_lines(kmx_path)
    lines, r1 = apply_q21(lines)
    log('q21_k6: %s' % r1)
    lines, r2 = refit(lines, log=log)
    out = Path(out_kmb).resolve()
    h = write_kmb(lines, out)
    write_kmx(lines, out.with_suffix('.kmx'))
    return dict(kmb=str(out), sha256=h, q21=r1, angle_lp={k: v for k, v in r2.items() if k != 'deltas'},
                sha_ok=h == K6_POLISH_SHA256)


def build_k6(out_kmb, keep: str | os.PathLike | None = None, py: str = DEFAULT_PY, check: bool = True, polish: bool = False,
             log=print) -> dict:
    """Rebuild the K6 circuit into OUT_KMB. keep=DIR keeps the work tree there (must not exist or be empty); otherwise a
    temp dir is used and removed. check=True asserts the proof status and the 4560ac0c sha. polish=True writes the
    q21 + angle-LP circuit (polish_k6) to OUT_KMB instead and returns its record under 'polish'."""
    t0 = time.time()
    check_vendor()
    if keep:
        work = Path(keep).resolve()
        work.mkdir(parents=True, exist_ok=True)
        if any(work.iterdir()):
            raise RuntimeError('keep dir not empty: %s' % work)
    else:
        work = Path(tempfile.mkdtemp(prefix='gen_k6_'))
    try:
        t = prepare_tree(work, py=py, log=log)
        X = t['tree']
        g = generate(X, 'k6craw', py=py, logdir=work)
        raw_sha = g['kmb_sha256']
        log('generator: raw toffoli %s, raw sha %s (%.0fs)' % (g['exact_native_expectation']['mean_numeric']['toffoli_like'], raw_sha[:8], g['gen_seconds']))
        f = finish(X, g['raw_kmx'], 'k6c', py=py, logdir=work)
        log('final: %s %s %s' % (f['sha256'][:8], f['proof_status'], f['cost_model']))
        if check:
            if f['proof_status'] != PASS_STATUS:
                raise RuntimeError('exact proof status %s' % f['proof_status'])
            if f['sha256'] != K6_SHA256:
                raise RuntimeError('sha256 mismatch: got %s want %s' % (f['sha256'], K6_SHA256))
        out = Path(out_kmb).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f['kmb'], out)
        pol = None
        if polish:
            pol = polish_k6(Path(f['final_dir']) / 'k6c.kmx', out, log=log)
            log('polish: %s' % pol)
            if check and not pol['sha_ok']:
                log('WARNING: polish sha %s differs from the recorded %s' % (pol['sha256'], K6_POLISH_SHA256))
        res = dict(f, kmb=str(out), raw_sha256=raw_sha, raw_toffoli=g['exact_native_expectation']['mean_numeric']['toffoli_like'],
                   seconds=round(time.time() - t0, 1), sha_ok=f['sha256'] == K6_SHA256)
        if pol:
            res['polish'] = pol
        if keep:
            res.update(tree=str(X), raw_kmx=g['raw_kmx'], work=str(work))
        return res
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out_kmb')
    ap.add_argument('--keep', help='keep the work tree in this (new or empty) directory')
    ap.add_argument('--py', default=DEFAULT_PY)
    ap.add_argument('--no-check', action='store_true')
    ap.add_argument('--polish', action='store_true', help='apply q21_k6 + angle_lp (official 78,673.57 default draw)')
    a = ap.parse_args(argv)
    r = build_k6(a.out_kmb, keep=a.keep, py=a.py, check=not a.no_check, polish=a.polish)
    print(json.dumps({k: v for k, v in r.items()}, indent=1, default=str))
    h = r['polish']['sha256'] if a.polish else r['sha256']
    print('BUILT %s %s' % (r['kmb'], h))


if __name__ == '__main__':
    main()
