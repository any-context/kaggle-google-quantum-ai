"""ThemBones DQI Q901 base (file A 2c043a9a / ticket r46zd20Aa 859ff092) for gen_dqi.

Two sources:

  source='chain'   team ThemBones' generator chain (kit kv_unfused5 + 29 DQI_INT_EXT modules, driver
                   tools/sh/dqi_int_zc5b.sh -> zcgo -> mhr_go -> t54 -> r901repro -> r50c / c901 / spec901 / b901 /
                   f901 / dwxz). M0 finding (2026-11-21): the chain CANNOT be run from the published files; it reads
                   machine-only inputs that are not in the dataset (CHAIN_INPUTS below, each with the driver line
                   that reads it). `chain_inventory()` checks them; `build(source='chain')` raises ChainBlocked.
  source='ticket'  the published ticket (dataset vqcc-thembones-milestone-set dqi.kmb, 859ff092), stripped to file A
                   by our own ticket.strip (2c043a9a, checked). Not "generated": it is the team's compiled output.

Vendor: build/gen/vendor/thembones_dqi (MANIFEST.sha256, team manifest checked, LICENSE / NOTICE kept).
Credit: team ThemBones (danishlynxthembones, Apache-2.0); kit = atakanaldemir qcc-c44-five-helper-release-sources
working copy; upstream Syed Asad Ali.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from . import kmb as K
from . import ticket as T

REPO = Path(__file__).resolve().parents[2]
VENDOR = REPO / 'build/gen/vendor/thembones_dqi'
GEN = VENDOR / 'gen/dqi'
TICKET = VENDOR / 'set/dqi_ticket_859ff092.kmb'

TICKET_LABEL = 'r46zd20Aa'
TICKET_SHA = '859ff092df1a45fc48088b12eda6a36e0fe8d2be9b92c52aa6d4ee1033af6ebc'
FILE_A_SHA16 = '2c043a9afc55a640'          # the team's record (repro901 zd20) gives 16 hex digits

# The 29 extension modules of the zd20 run (record/best_q31zc14_repro901_zd20.txt line 1), in install order.
EXT_MODULES = ('dqi_int_tail901 dqi_zn_pdl2 dqi_zn_kpark dqi_zn_alias dqi_int_aliaslog dqi_z2_pdr r46_dqi_syn_tail '
               'r46_dqi_ext_fgret r48_dqi_ret2_lateflag dqi_int_root4 dqi_int_merge49b dqi_int_zpk2 dqi_int_kcg '
               'dqi_int_mhr dqi_int_zcache dqi_int_rinvc dqi_int_iicache dqi_dq3_npair dqi_dq3_w901 dqi_dq3_hflag '
               'dqi_dq3_kpn dqi_dq3_inv24 dqi_dq3_om36 dqi_dq5_c12 dqi_int_div6k dqi_dq5_c12n3 dqi_int_fdots '
               'dqi_int_prek dqi_int_mon1').split()

# Inputs the chain reads. (name, where it is read, vendored relative path or None if machine-only, note)
CHAIN_INPUTS = [
    ('kit kv_unfused5', 'r50c.sh EX: R12_SOURCE=.../kv_unfused5 (made by KIT_MK from kv_unfused4_z2)',
     'kit/kv_unfused5', 'shipped; maker check 353/353 by the team'),
    ('zero-trace oracle z9C', 't54.sh: B5_ZP_ORACLE=$D/zptrace/z9C_oracle.json', 'kit/z9C_oracle.json', 'shipped'),
    ('29 DQI_INT_EXT modules', 'repro901 record line 1', 'tools/<module>.py', 'shipped (checked below)'),
    ('build launcher dqi_int_pinvar.sh', 'r50c.sh: tr -d < $T/sh/dqi_int_pinvar.sh > $D/pinvar.sh; bash $D/pinvar.sh q8u ...',
     None, 'NOT shipped (README "Still missing (3)"): makes the pinned home and runs the build entry; its entry, '
     'env and output layout (r12/b_q8u/{dqi.kmb,quick.log,segments.json}) are unknown'),
    ('pin q8u', 'r50c.sh: (cd $D/pin/q8u && sha256sum -c MANIFEST.sha256); r46b.sh: MANIFEST sha a21a1ad8',
     None, 'NOT shipped: the pinned tool tree of the line; "restored by tools/sh/dqi_int_q8urestore.sh" (zc13 record), '
     'also not shipped'),
    ('overlay snapshot snap_b5r46n', 'r50c.sh: SN=$D/zsnap/snap_b5r46n, sha256sum -c SHA256SUMS.txt; files cp into the overlay',
     None, 'NOT shipped: frozen copies of tools (recursively snap_b5r46a <- snap_b5j6d), sums unknown'),
    ('a3 snapshot a3snap_k1j2', 'r50c.sh K3: DQI_INT_A3_SNAP_OVR=$D/zsnap/a3snap_k1j2', None, 'NOT shipped'),
    ('route snapshot route_3e862d11', 'r50c.sh: ROUTE_FROZEN=$V/snap/route_3e862d11/dqi_var_route.py (MANIFEST 8aac98c9)',
     'tools/dqi_var_route.py', 'file content shipped (sha 3e862d11 matches); MANIFEST not'),
    ('RET2 lf9 lateflag + forms copies', 'r50c.sh: R2=~/qcc/ws/r48_dqi_ret2/pinvar/lf9/home/Quantum/tools (lateflag 13b1c326)',
     'tools/r48_dqi_ret2_lateflag.py', 'lateflag sha 13b1c326 matches the shipped tool; forms copy unverified'),
    ('R54 tensor file jt_tensors_r54c.json', 'mhr_go.sh: t54.sh ... $D/src/jt_tensors_r54c.json (B5_R4JT)', None,
     'NOT shipped (R54-DQI-TENSOR output; 173-term even step)'),
    ('park spec base spec_k1.txt + idle_l9r4dp_902.txt', 'r901repro.sh: dqi_int_spec901.py $D/p901/idle_l9r4dp_902.txt '
     '$D/p901/spec_k1.txt ...', None, 'NOT shipped: outputs of an earlier run (l9r4dp) ported onto the new marker file'),
    ('INV17 profile build prof1', 'b901.sh B5_INV17=1: X=~/qcc/ws/r46_dqi_ext/prof1 {dqi.kmb, segments_real.json, '
     'stat_s5..s8.npz, s3u_0..3.npz}', None, 'NOT shipped: a full marker build of an older recipe + its stat samples; '
     'the INV17 site list A is mapped from it (dqi_int_inv17map3.py)'),
    ('numba env (.venv_work)', 'c901 / b901 / dwxz: ~/qcc/.venv_work/bin/python; 22 tools import numba without fallback',
     None, 'available locally as /home/koki/tools/hy3d-venv (numba 0.67, py3.11) -- not a blocker'),
]


class ChainBlocked(RuntimeError):
    pass


def chain_inventory() -> dict:
    rows, missing = [], []
    for name, where, rel, note in CHAIN_INPUTS:
        if rel is None:
            present = False
        elif rel == 'tools/<module>.py':
            absent = [m for m in EXT_MODULES if not (GEN / 'tools' / f'{m}.py').exists()]
            present = not absent
            note = note + (f'; absent {absent}' if absent else f'; all {len(EXT_MODULES)} present')
        else:
            present = (GEN / rel).exists()
        blocker = not present and 'not a blocker' not in note
        rows.append(dict(name=name, read_by=where, vendored=rel, present=present, blocker=blocker, note=note))
        if blocker:
            missing.append(name)
    return dict(rows=rows, blockers=missing, runnable=not missing)


def sha256_of(k: K.Kmb) -> str:
    h = hashlib.sha256()
    for c in K.serialize_chunks(k):
        h.update(c)
    return h.hexdigest()


def build(source: str = 'ticket', ticket_path: str | Path = TICKET, log=print):
    """Return (file A as Kmb, info)."""
    if source == 'chain':
        inv = chain_inventory()
        if not inv['runnable']:
            raise ChainBlocked('ThemBones DQI chain needs machine-only inputs that are not published: '
                               + '; '.join(inv['blockers']))
        raise NotImplementedError('chain inputs present but the launcher is not reimplemented')
    if source != 'ticket':
        raise ValueError(source)
    t = K.read(str(ticket_path))
    sha_t = sha256_of(t)
    if sha_t != TICKET_SHA:
        log(f'warning: ticket sha {sha_t[:16]} != published {TICKET_SHA[:16]}')
    label, a = T.strip(t)
    sha_a = sha256_of(a)
    if not sha_a.startswith(FILE_A_SHA16):
        raise RuntimeError(f'file A sha {sha_a[:16]} != the team record {FILE_A_SHA16}')
    log(f'tb901: ticket {sha_t[:16]} label {label!r} -> file A {sha_a[:16]}')
    return a, dict(source=source, ticket=str(ticket_path), ticket_sha256=sha_t, label=label, file_a_sha256=sha_a)
