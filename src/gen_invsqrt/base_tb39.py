#!/usr/bin/env python3
"""Rebuild the ThemBones invsqrt circuit (Q39, sha256 c639a045..., official 63,055.04) from the vendored generator.

Derived from (Apache-2.0; see build/gen/vendor/thembones_inv/gen/LICENSE, NOTICE, third_party__*):
  * team ThemBones (danishlynxthembones), Kaggle dataset vqcc-thembones-milestone-generators, invsqrt/ (FC fork of
    Syed Asad Ali's public generator: s19hold pipeline, staged q18 program, width step, R91 b312 split-debt carry,
    S5 wire lending over H1's word un-add, measurement-fixup DP game) and its one-command driver
    invsqrt/tools/f9_i1_stack.sh (KIND q18).
  * upstream Syed Asad Ali, invsqrt generator (Apache-2.0).
This module re-implements the steps of f9_i1_stack.sh (KIND q18, VERIFY unset) as a Python driver with every knob
exposed through `params`. Nothing from the vendored tree is imported into this process: the tree is copied into a temp
root T, the literal '<HOME>' is replaced by T, HOME=T for the subprocesses, and every python call goes through a shim
(T/qcc/.venv/bin/python -> repo venv `python -I shim.py`) that emulates `python [-I] script|-c` in isolated mode
(script dir on sys.path only when the original call had no -I, as plain python would do; kickmix dir appended).
The dataset does not ship the FC18-M9 device (~/qcc/ws/invsqrt_fc/s18/cub/m9dev.json, cfg "_fc18m9"); we re-derived it
(gen_invsqrt/tb39_m9dev.py -> data/tb39_m9dev.json) and the emit matches the team's recorded emit sha 8358a08e...
One deviation from the driver: its first all-input check compares the emit against FC's fc18_M emit
(~/qcc/ws/invsqrt_fc/s18/files/M/invsqrt.kmx), which the dataset does not ship; it is skipped. The final exact proof is
run against the reference circuit (the milestone set's invsqrt.kmb) instead of b196lend's text (same file).

    .venv/bin/python src/gen_invsqrt/base_tb39.py OUT.kmb [--keep DIR] [--params P.json] [--no-checks] [--no-proof]

build_tb39(out_kmb, keep=None, params=None) -> dict(sha256, identical, kmb, wires, carry, emit, logs, ...)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'build' / 'gen' / 'vendor' / 'thembones_inv'
GEN = VENDOR / 'gen' / 'invsqrt'
MANIFEST = VENDOR / 'MANIFEST.sha256'
REF_KMB = VENDOR / 'ref' / 'set' / 'invsqrt.kmb'
KICKMIX_DIR = ROOT / 'data' / 'kickmix'
REPO_PY = str(ROOT / '.venv' / 'bin' / 'python')

TAGS_SNIPPET = r'''
import json, runpy, sys
out, xcrun = sys.argv.pop(1), sys.argv.pop(1)
sys.path.insert(0, sys.argv[2])
import invsqrt_fc_kit as K
orig = K.kmx_text
seen = []
def kt(c, xw, *a, **k):
    seen.append((c, xw))
    return orig(c, xw, *a, **k)
K.kmx_text = kt
sys.argv[0] = xcrun
runpy.run_path(xcrun, run_name='__main__')
c, xw = seen[-1]
outer = sys.modules['invsqrt_fc_kit'].kmx_text      # the outermost wrapper (fcpol / fcgen placeholders expanded)
class _P: pass
def nlines(ops):
    p = _P(); p.__dict__.update(c.__dict__); p.ops = ops
    return len([l for l in outer(p, xw).split(chr(10)) if l.strip()])
rows = [{'op': t[0], 'name': t[1], 'live': t[2], 'line': nlines(c.ops[:t[0]]) + 1} for t in c.tags]
json.dump({'tags': rows, 'stage_peaks': c.stage_peaks, 'n_ops': len(c.ops), 'n_lines': nlines(c.ops)}, open(out, 'w'), indent=1)
'''

TB39_SHA256 = 'c639a045edc88aedbe87a7befb716ae89fa3e2ad3227e3b3568787d7b104745c'
KSO_SHA = 'c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'

# f9_i1_stack.sh's exports (KIND q18). S5LEND = the b196lend lend of q11 over H1's word un-add.
DEFAULT_ENV = {
    'R41_XT': 'MAIN',          # fx_xc: which tag takes the extra-carry form
    'R41_XC': 'DIV1',          # fx_xc: carry form stage
    'C1ADD': '1',              # F3 c1_add: rows at < 2 clean wires, top carry straight into the top bit
    'C1PRED': 'ctop',          # ... only rows whose top-position source bit is a constant
    'C1UNDO': '1',             # hybrid/cuccaro undo -> c1_add
    'C1MIX': '1', 'C1CCZ': '1', 'C1MIXBEST': '1',
    'FCGEN': '7,3,0;9,3,1',    # (L, C, ccz) undo shapes for F3's general emitter (the fixup DP game)
    'FXACCCAP': '30',
    'I39_CAPS': '',            # per-tag caps, e.g. "H1=38,DIV1=39" (r64 xcrun knob)
    'S5LEND': '1',
}

DEFAULT_PARAMS = {
    'name': 'tb39',
    'env': {},                 # overrides / additions to DEFAULT_ENV (value None removes a key)
    'cfg_base': 'cfg_M.json',  # FC's cfg in invsqrt/cfg/
    'cfg': {},                 # deep-merged into the cfg (after fc2_src / cubprog / r91 are set)
    'r91_splitdebt': 'cfg_b312g.json',   # file in invsqrt/cfg/ holding the key, a list of entries, or None (no carry)
    'prog': None,              # staged q18 program: path / dict; default invsqrt/prog/dq18c.staged.json
    'angles': None,            # path / dict; default invsqrt/data/r59b0/angles.json
    'router': None,            # R55_NET; default invsqrt/data/r59b0/router.json
    'm9dev': str(Path(__file__).resolve().parent / 'data' / 'tb39_m9dev.json'),
                               # FC18-M9 device (cfg "_fc18m9"; NOT shipped by the dataset, re-derived by us with
                               # gen_invsqrt/tb39_m9dev.py; the emit then matches the record's 8358a08e...);
                               # path / dict; written where the cfg key points
    'tags': True,              # dump the generator's stage tags (emit-kmx lines) for tests/liveness_tb39.py
    'stop_after': None,        # 'emit' / 'width': return early (for program / knob scans)
    'genpatch': True,          # apply tools/s5_inv_h1end_genpatch.py to the source copy
    'src_edits': [],           # [[file, old, new], ...] exact text edits on the source copy (after genpatch)
    'early_wires': 'q18,q19,q20,q21',   # width step: HMRs moved back (r63_inv_ghost_early); '' skips
    'xpair': True, 'relabel': True,     # width step
    'own_squeeze': False,      # True / dict of passes.squeeze opts: TB's service squeeze (invsqrt_pp_squeeze.py in
                               # sh/invsqrt_fc_s7service.sh) is disabled and our squeeze runs on the post-chain file
                               # at target Q-1 (child taken only if it reaches the target and passes tests/equiv4)
    'tool_edits': [],          # [[path under tools/, old, new], ...] exact edits on the temp copy of TB's tools
    'own_width_step': False,   # True / dict of passes.width_step opts: our own width step replaces the three above
    'affpass': True,           # P1 exact affine pass
    'pubchain': True,          # post-chain: public fixed point -> service chain -> public fixed point -> T fold
    'chain_env': {'FC_TFOLD': '1', 'FC_ALAP': '1', 'FC_RELAX_ALL': '1'},   # (the chain sets SQ_P1=1 itself)
    'r91': True,               # R91 split-debt pass (needs the cfg key)
    'checks': True,            # the driver's vendored all-input checks (r63_inv_ghost_chk) after width step / r91
    'proof': True,             # exact proof of the final file against params['proof_ref']
    'proof_ref': str(REF_KMB),
    'q_target': 39,
    'cores': None,             # taskset list for the shell steps; default = this process's affinity
    'timeout': 7200,
}

SHIM = r'''
import os, runpy, sys
KM = %(km)r
a = sys.argv[1:]
iso = False
while a and a[0].startswith('-') and a[0] not in ('-c', '-m'):
    f = a.pop(0)
    if 'I' in f[1:] or 'P' in f[1:]:
        iso = True
if KM not in sys.path:
    sys.path.append(KM)
if not a:
    raise SystemExit('shim: no script')
if a[0] == '-c':
    code = a[1]
    sys.argv = ['-c'] + a[2:]
    if not iso:
        sys.path.insert(0, '')
    g = {'__name__': '__main__', '__builtins__': __builtins__}
    exec(compile(code, '<string>', 'exec'), g)
elif a[0] == '-m':
    sys.argv = a[1:]
    if not iso:
        sys.path.insert(0, os.getcwd())
    runpy.run_module(a[1], run_name='__main__', alter_sys=True)
else:
    script = os.path.abspath(a[0])
    sys.argv = a
    if not iso:
        sys.path.insert(0, os.path.dirname(script))
    runpy.run_path(script, run_name='__main__')
'''


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def check_vendor() -> None:
    bad = []
    for line in MANIFEST.read_text().splitlines():
        want, rel = line.split(None, 1)
        p = VENDOR / rel
        if not p.exists() or sha256(p) != want:
            bad.append(rel)
    if bad:
        raise RuntimeError('vendor manifest mismatch: %s' % bad[:10])
    if sha256(KICKMIX_DIR / 'kickmix.so') != KSO_SHA:
        raise RuntimeError('kickmix.so sha differs')


def merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _subst(root: Path, T: str) -> int:
    n = 0
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            if os.path.islink(p):
                continue
            b = open(p, 'rb').read()
            if b'<HOME>' in b:
                open(p, 'wb').write(b.replace(b'<HOME>', T.encode()))
                n += 1
    return n


def prepare_root(T: Path) -> dict:
    """The team's layout under T (= their HOME): ~/Quantum/tools, ~/qcc/ws/invsqrt_fc/{s18/srcM,s18/cfg,best/r59b0},
    ~/qcc/data/kickmix, ~/qcc/.venv/bin/python (shim)."""
    T = Path(T)
    if any(c.isspace() for c in str(T)) or '#' in str(T):
        raise RuntimeError('bad temp root %s' % T)
    shutil.copytree(GEN / 'tools', T / 'Quantum' / 'tools')
    S18 = T / 'qcc' / 'ws' / 'invsqrt_fc' / 's18'
    shutil.copytree(GEN / 'src_s18_srcM', S18 / 'srcM')
    shutil.copytree(GEN / 'cfg', S18 / 'cfg')
    shutil.copytree(GEN / 'data' / 'r59b0', T / 'qcc' / 'ws' / 'invsqrt_fc' / 'best' / 'r59b0')
    shutil.copytree(GEN / 'prog', T / 'qcc' / 'ws' / 'invsqrt_fc' / 's19' / 'q18')
    (T / 'qcc' / 'data').mkdir(parents=True, exist_ok=True)
    shutil.copytree(KICKMIX_DIR, T / 'qcc' / 'data' / 'kickmix')
    vb = T / 'qcc' / '.venv' / 'bin'
    vb.mkdir(parents=True)
    km = str(T / 'qcc' / 'data' / 'kickmix')
    (T / 'shim').mkdir()
    (T / 'shim' / 'pyshim.py').write_text(SHIM % {'km': km})
    for nm in ('python', 'python3'):
        p = vb / nm
        p.write_text('#!/bin/bash\nexec %s -I %s "$@"\n' % (REPO_PY, T / 'shim' / 'pyshim.py'))
        p.chmod(0o755)
    (T / 'tmp').mkdir()
    n = _subst(T / 'Quantum', str(T)) + _subst(T / 'qcc' / 'ws', str(T))
    return dict(S18=S18, R59=T / 'qcc' / 'ws' / 'invsqrt_fc' / 'best' / 'r59b0', Q=T / 'Quantum', PY=str(vb / 'python'),
                substituted=n)


class Runner:
    def __init__(self, T: Path, env: dict, logdir: Path, timeout: int):
        self.T, self.env, self.logdir, self.timeout = T, env, logdir, timeout
        self.times = {}

    def __call__(self, key, cmd, cwd, extra_env=None, check=True):
        env = dict(self.env)
        env.update(extra_env or {})
        logf = self.logdir / (key + '.log')
        t = time.time()
        with open(logf, 'w') as f:
            rc = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(cwd),
                                timeout=self.timeout).returncode
        self.times[key] = round(time.time() - t, 1)
        txt = logf.read_text(errors='replace')
        if check and rc != 0:
            raise RuntimeError('step %s failed rc=%s\n%s' % (key, rc, txt[-3000:]))
        return txt


def _load_json_arg(v, default: Path):
    if v is None:
        return json.loads(default.read_text())
    if isinstance(v, (dict, list)):
        return copy.deepcopy(v)
    return json.loads(Path(v).read_text())


def build_tb39(out_kmb, keep=None, params=None, log=print) -> dict:
    """Run the ThemBones q18 stack (f9_i1_stack.sh, KIND q18) with `params` (see DEFAULT_PARAMS) and write OUT_KMB."""
    P = merge(DEFAULT_PARAMS, params or {})
    check_vendor()
    out_kmb = Path(out_kmb).resolve()
    if keep:
        T = Path(keep).resolve()
        if T.exists():
            shutil.rmtree(T)
        T.mkdir(parents=True)
        tmp = None
    else:
        tmp = tempfile.mkdtemp(prefix='tb39_')
        T = Path(tmp)
    t0 = time.time()
    try:
        L = prepare_root(T)
        S18, R59, Q, PY = L['S18'], L['R59'], L['Q'], L['PY']
        TOOLS = Q / 'tools'
        name = P['name']
        tedits = list(P['tool_edits'] or [])
        if P['own_squeeze']:
            tedits.append(['sh/invsqrt_fc_s7service.sh',
                           'SQ_P1=${SQ_P1:-0} $P $T/invsqrt_pp_squeeze.py "$cur" s2_$k.kmb > squeeze_$k.log 2>&1',
                           'echo "TB squeeze disabled (own_squeeze)" > squeeze_$k.log'])
        for fn, old, new in tedits:
            p = TOOLS / fn
            s = p.read_text()
            if s.count(old) != 1:
                raise RuntimeError('tool_edit anchor in %s found %d times' % (fn, s.count(old)))
            p.write_text(s.replace(old, new))
        W = T / 'qcc' / 'ws' / 'f9_i1'
        F = W / 'files'
        for d in ('src', 'cfg', 'prog', 'check/' + name, 'files'):
            (W / d).mkdir(parents=True, exist_ok=True)
        C = W / 'check' / name
        cores = P['cores'] or ','.join(str(c) for c in sorted(os.sched_getaffinity(0)))
        env_knobs = dict(DEFAULT_ENV)
        for k, v in (P['env'] or {}).items():
            if v is None:
                env_knobs.pop(k, None)
            else:
                env_knobs[k] = str(v)
        base_env = {'HOME': str(T), 'PATH': '/usr/local/bin:/usr/bin:/bin', 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8',
                    'TMPDIR': str(T / 'tmp'), 'PYTHONDONTWRITEBYTECODE': '1', 'NUMBA_CACHE_DIR': str(T / 'tmp' / 'nb'),
                    'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        router = Path(P['router']).resolve() if P['router'] else R59 / 'router.json'
        base_env['R55_NET'] = str(router)
        env = dict(base_env)
        env.update(env_knobs)
        run = Runner(T, env, C, P['timeout'])
        res = {'params': P, 'root': str(T) if keep else None, 'substituted_files': L['substituted']}

        # ---- source copy + generator patch + staged program + cfg (f9_i1_stack.sh lines 35-77, KIND q18)
        SRC = W / 'src' / name
        shutil.copytree(S18 / 'srcM', SRC)
        shutil.rmtree(SRC / '__pycache__', ignore_errors=True)
        if P['genpatch']:
            run('genpatch', [PY, '-I', TOOLS / 's5_inv_h1end_genpatch.py', SRC], cwd=T / 'tmp')
        for fn, old, new in P['src_edits'] or []:
            p = SRC / fn
            s = p.read_text()
            if s.count(old) != 1:
                raise RuntimeError('src_edit anchor in %s found %d times' % (fn, s.count(old)))
            p.write_text(s.replace(old, new))
        prog = _load_json_arg(P['prog'], GEN / 'prog' / 'dq18c.staged.json')
        assert 'stages' in prog, "q18 needs GHOST's staged format (tools/invsqrt_fc_s19stage.py)"
        prog.setdefault('internal', 0)
        prog['target_name'] = 'q18'
        PG = W / 'prog' / (name + '.prog.json')
        json.dump(prog, open(PG, 'w'), indent=1)
        json.dump(prog, open(SRC / 'fcsup' / 'sc8_q18.prog.json', 'w'), indent=1)
        cfg = json.loads((S18 / 'cfg' / P['cfg_base']).read_text())
        cfg['fc2_src'] = str(SRC)
        cfg['h1c']['cubprog'] = str(SRC / 'cub_rot2e6e_acc.json')
        r91 = P['r91_splitdebt']
        if isinstance(r91, str):
            cfg['r91_splitdebt'] = json.loads((S18 / 'cfg' / r91).read_text())['r91_splitdebt']
        elif r91:
            cfg['r91_splitdebt'] = copy.deepcopy(r91)
        cfg = merge(cfg, P['cfg'])
        CFG = W / 'cfg' / ('cfg_%s.json' % name)
        json.dump(cfg, open(CFG, 'w'), indent=1)
        if cfg.get('_fc18m9') and P['m9dev'] is not None:
            mp = Path(os.path.expanduser(cfg['_fc18m9']).replace('~', str(T), 1))
            mp.parent.mkdir(parents=True, exist_ok=True)
            dev = P['m9dev'] if isinstance(P['m9dev'], dict) else json.loads(Path(P['m9dev']).read_text())
            json.dump(dev, open(mp, 'w'), indent=1)
            res['m9dev'] = dev
        angles = _load_json_arg(P['angles'], R59 / 'angles.json')

        # ---- emit (r64_inv_stack_xcrun.py emit)
        O = F / name
        WD = Path(str(O) + '_w')
        O.mkdir(parents=True)
        WD.mkdir(parents=True)
        shutil.copy(CFG, O / 'cfg.json')
        json.dump(angles, open(O / 'angles.json', 'w'), indent=1) if P['angles'] is not None else \
            shutil.copy(R59 / 'angles.json', O / 'angles.json')
        txt = run('emit', [PY, '-I', TOOLS / 'r64_inv_stack_xcrun.py', 'emit', SRC, O, O / 'angles.json', O / 'cfg.json'],
                  cwd=T / 'tmp')
        if not (O / 'invsqrt.kmx').exists():
            raise RuntimeError('EMIT FAILED (no .kmx)\n' + txt[-3000:])
        if env_knobs.get('S5LEND') == '1' and P['genpatch'] and 'S5LEND: lent' not in txt:
            raise RuntimeError('S5LEND DID NOT ACT in the emit')
        m = re.search(r'emit \S+: sha (\w+) toffolis_exp ([\d.]+) static (\d+) wires (\d+) peak (\d+) kmb qubits (\d+)', txt)
        res['emit'] = dict(zip(('sha20', 'toffolis_exp', 'static', 'wires', 'peak', 'kmb_qubits'),
                               (m.group(1), float(m.group(2)), *map(int, m.group(3, 4, 5, 6))))) if m else None
        res['emit_lines'] = [ln[:260] for ln in txt.splitlines() if re.search(r'S5LEND|R55 net|^emit |per-tag|Traceback|Error', ln)]
        log('emit: %s' % res['emit'])
        res['emit_kmx'] = str(O / 'invsqrt.kmx')
        if P['tags']:
            OT = Path(str(O) + '_tags')
            run('tags', [PY, '-I', '-c', TAGS_SNIPPET, C / 'tags.json', TOOLS / 'r64_inv_stack_xcrun.py', 'emit', SRC, OT,
                         O / 'angles.json', O / 'cfg.json'], cwd=T / 'tmp')
            if sha256(OT / 'invsqrt.kmx') != sha256(O / 'invsqrt.kmx'):
                raise RuntimeError('tags emit differs from the emit')
            res['tags'] = str(C / 'tags.json')
            shutil.rmtree(OT)
        if P['stop_after'] == 'emit':
            out_kmb = Path(out_kmb).resolve()
            out_kmb.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(O / 'invsqrt.kmb', out_kmb)
            res['sha256'] = sha256(out_kmb)
            res['times'] = run.times
            return res

        # ---- width step: HMRs early, X pairs, relabel to peak width
        cur = O / 'invsqrt.kmx'
        if P['own_width_step']:
            # our passes (gen_invsqrt/passes: hmr_early, xpair, relabel[, squeeze]) instead of TB's three tools
            if str(ROOT / 'src') not in sys.path:
                sys.path.insert(0, str(ROOT / 'src'))
            from gen_invsqrt.passes.width_step import own_width_step
            from gen_invsqrt.kmx import read_lines, write_kmx
            ow = P['own_width_step'] if isinstance(P['own_width_step'], dict) else {}
            lines, winfo = own_width_step(read_lines(cur), ow, log=log)
            write_kmx(lines, WD / 'invsqrt.kmx')
            res['own_width'] = winfo
            res['relabel'] = 'own: %s' % winfo.get('relabel')
        elif P['early_wires']:
            (Path(str(O) + '_e')).mkdir()
            run('w_early', [PY, 'r63_inv_ghost_early.py', cur, Path(str(O) + '_e') / 'invsqrt.kmx', P['early_wires']], cwd=TOOLS)
            cur = Path(str(O) + '_e') / 'invsqrt.kmx'
        if P['xpair'] and not P['own_width_step']:
            (Path(str(O) + '_x')).mkdir()
            run('w_xpair', [PY, 'inv_i39_xpair.py', cur, Path(str(O) + '_x') / 'invsqrt.kmx'], cwd=TOOLS)
            cur = Path(str(O) + '_x') / 'invsqrt.kmx'
        if P['own_width_step']:
            pass
        elif P['relabel']:
            t = run('w_relabel', [PY, 'inv_i39_relabel.py', cur, WD / 'invsqrt.kmx'], cwd=TOOLS)
            res['relabel'] = t.strip().splitlines()[-1][-200:] if t.strip() else ''
        else:
            shutil.copy(cur, WD / 'invsqrt.kmx')
        if not (WD / 'invsqrt.kmx').exists():
            raise RuntimeError('WIDTH STEP FAILED')
        if P['checks']:
            t = run('w_check', [PY, 'r63_inv_ghost_chk.py', 'check', O / 'invsqrt.kmx', WD / 'invsqrt.kmx', '0'], cwd=TOOLS)
            if 'CHECK PASS' not in t:
                raise RuntimeError('WIDTH ALL-INPUT CHECK FAILED\n' + t[-2000:])
        run('w_kmb', [PY, '-c', "import invsqrt_fw_rw as R; R.to_kmb('%s', '%s')" % (WD / 'invsqrt.kmx', WD / 'invsqrt.kmb')],
            cwd=TOOLS)
        shutil.copy(O / 'cfg.json', WD)
        shutil.copy(O / 'angles.json', WD)
        res['sha_width'] = sha256(WD / 'invsqrt.kmb')
        log('width step: %s' % res.get('relabel'))

        # ---- P1 affine pass + post-chain (cwd = ~/Quantum, as the driver)
        A = WD / 'invsqrt.kmb'
        if P['affpass']:
            t = run('affpass', ['bash', TOOLS / 'sh' / 'invsqrt_pp_affpass.sh', WD / 'invsqrt.kmb', str(WD) + '.aff', cores],
                    cwd=Q, check=False)
            res['affpass'] = ' '.join(ln for ln in t.splitlines() if re.search(r'expected Toffoli-class|sites [0-9]+, rewritten|CHECK', ln))
            if (Path(str(WD) + '.aff') / 'invsqrt.kmb').exists():
                A = Path(str(WD) + '.aff') / 'invsqrt.kmb'
        FIN = A
        if P['pubchain']:
            ce = {k: str(v) for k, v in (P['chain_env'] or {}).items()}
            t = run('pubchain', ['bash', TOOLS / 'sh' / 'invsqrt_fc_s7pubchain.sh', str(WD) + '.pc', cores, A], cwd=Q,
                    extra_env=ce)
            FIN = Path(str(WD) + '.pc') / A.parent.name / 'final.kmb'
            if not FIN.exists():
                raise RuntimeError('POST-CHAIN FAILED (no final.kmb)\n' + t[-2000:])
            res['pubchain'] = t.strip().splitlines()[-2:]
        res['sha_postchain'] = sha256(FIN)
        log('post-chain: %s' % res.get('pubchain'))
        if P['own_squeeze']:
            if str(ROOT / 'src') not in sys.path:
                sys.path.insert(0, str(ROOT / 'src'))
            from gen_invsqrt.passes.squeeze import squeeze
            from gen_invsqrt.kmx import read_lines, write_kmb
            from gen_invsqrt.tests.equiv4 import equiv4
            so = P['own_squeeze'] if isinstance(P['own_squeeze'], dict) else {}
            src_l = read_lines(FIN)
            si = {}
            new_l = squeeze(src_l, log=log, info=si, **so)
            si.pop('rebuild_list', None)
            res['own_squeeze'] = si
            if new_l is not src_l:
                if equiv4(src_l, new_l, log=log):
                    SQ = Path(str(WD) + '.sq')
                    SQ.mkdir(exist_ok=True)
                    write_kmb(new_l, SQ / 'invsqrt.kmb')
                    FIN = SQ / 'invsqrt.kmb'
                    res['sha_own_squeeze'] = sha256(FIN)
                else:
                    log('!! own squeeze child failed EQUIV4: not used')

        # ---- R91 split-debt pass (b312 carry)
        carry, LAST = 0, FIN
        if P['r91'] and cfg.get('r91_splitdebt'):
            R91 = Path(str(WD) + '.r91')
            t = run('r91', [PY, 'invsqrt_fc_s19r91pass.py', FIN, O / 'cfg.json', R91], cwd=TOOLS, check=False)
            res['r91'] = [ln[:240] for ln in t.strip().splitlines()[-6:]]
            if (R91 / 'invsqrt.kmb').exists():
                carry = 1
                if P['checks']:
                    t = run('r91_check', [PY, 'r63_inv_ghost_chk.py', 'check', R91 / 'x.kmx', R91 / 'invsqrt.kmx', '0'], cwd=TOOLS)
                    if 'CHECK PASS' not in t:
                        carry = 0
                if carry:
                    LAST = R91 / 'invsqrt.kmb'
            if not carry:
                log('!! b312 CARRY NOT INSTALLED: the final file is the post-chain file')
        res['carry'] = carry
        out_kmb.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(LAST, out_kmb)
        res['sha256'] = sha256(out_kmb)
        res['identical'] = res['sha256'] == TB39_SHA256
        res['kmb'] = str(out_kmb)
        # wires
        t = run('text', [PY, '-I', '-c', "import kickmix as km, sys; c = km.Circuit.from_file(sys.argv[1], format='kmb'); "
                         "c.to_file(sys.argv[2], format='kmx'); print('ops', len(c), 'qubits', c.num_qubits)",
                         out_kmb, C / 'final.kmx'], cwd=T / 'tmp')
        nq = len(set(re.findall(r'\bq\d+\b', (C / 'final.kmx').read_text())))
        res['wires'] = nq
        res['text'] = t.strip()
        log('final %s sha %s identical %s carry %d wires %d' % (out_kmb, res['sha256'][:16], res['identical'], carry, nq))
        if nq != P['q_target']:
            log('!! the file uses %d wires, not %d' % (nq, P['q_target']))
        if P['proof'] and P['proof_ref']:
            ref = Path(P['proof_ref']).resolve()
            run('ref_text', [PY, '-I', '-c', "import kickmix as km, sys; km.Circuit.from_file(sys.argv[1], format='kmb')"
                             ".to_file(sys.argv[2], format='kmx')", ref, C / 'ref.kmx'], cwd=T / 'tmp')
            t = run('proof', [PY, 'r63_inv_ghost_chk.py', 'check', C / 'ref.kmx', C / 'final.kmx', '0'], cwd=TOOLS, check=False)
            res['proof'] = [ln[:260] for ln in t.strip().splitlines()[-7:]]
            res['proof_pass'] = 'CHECK PASS' in t
        res['times'] = run.times
        res['seconds'] = round(time.time() - t0, 1)
        if keep:
            (T / 'build_report.json').write_text(json.dumps(res, indent=1, default=str) + '\n')
        return res
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--keep', help='work root to keep (deleted first if it exists)')
    ap.add_argument('--params', help='JSON file with params overrides')
    ap.add_argument('--no-checks', action='store_true')
    ap.add_argument('--no-proof', action='store_true')
    ap.add_argument('--report', help='write the result dict here as JSON')
    a = ap.parse_args(argv)
    p = json.loads(Path(a.params).read_text()) if a.params else {}
    if a.no_checks:
        p['checks'] = False
    if a.no_proof:
        p['proof'] = False
    r = build_tb39(a.out, keep=a.keep, params=p)
    s = json.dumps(r, indent=1, default=str)
    if a.report:
        Path(a.report).write_text(s + '\n')
    print(s)


if __name__ == '__main__':
    main()
