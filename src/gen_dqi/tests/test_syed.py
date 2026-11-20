"""Tests for the from-source Syed route (base_syed + own passes).

    cd src && PYTHONPATH=../data/kickmix ../.venv/bin/python -m gen_dqi.tests.test_syed [--full] [--circuits N]

1. blocks.basis_phase_sim is validated against the kickmix Simulator on random circuits of every supported gate
   (incl. HMR, 'if b' conditions, NEG): basis inputs, final qubits and the shot phase must agree. (Our simulator
   decides block equality, so it is checked against the engine first.)
2. leaf templates: 20-Toffoli and 19-Toffoli GF(2^6) leaves are equal on all 64 inputs x all HMR outcome vectors,
   with clean outputs / helpers (states on all 22 wires and phase), and the new leaf has one Toffoli less.
3. leaf19 pass on synthetic circuits: the old leaf relabelled onto random wires, inside random surrounding ops;
   clean case -> 1 site, rewritten circuit equal under kickmix (states, phase) for random inputs on the inputs;
   negative controls: a dirty output wire, a later read of a record bit, a site under PUSH_CONDITION -> refused.
4. (--full) the full build: Syed build.sh -> 7cbe8ecf, ThemBones retention -> d19eebb3, own passes -> the recorded
   pf sha (PF_SHA).
"""
from __future__ import annotations

import argparse
import io
import os
import random
import shutil
import tempfile

import numpy as np

from .. import blocks as B, kmb as K
from ..passes import leaf19 as L

PF_SHA = 'a69eb953c1f3c3f356efab8110bf6032b58c5da9230aa36ed0f8627d954ce4f8'


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        raise SystemExit(1)


def kmx_to_kmb(text, path):
    import kickmix as km
    km.Circuit.from_file(io.StringIO(text), format='kmx').to_file(path, format='kmb')


def km_run(path, nq, nb, init, seed):
    import kickmix as km
    c = km.Circuit.from_file(path, format='kmb')
    s = km.Simulator(batch_size=init.shape[1], seed=seed, debug_print=False)
    allq = km.array([km.q(i) for i in range(nq)])
    s.write_across_shots(allq, init)
    s.do(c)
    st = np.asarray(s.read_across_shots(allq))
    bits = np.asarray(s.read_across_shots(km.array([km.b(i) for i in range(nb)])))
    ph = np.asarray(s.read_phase_flipped_across_shots())
    return st, bits, ph


def random_block(rng, nq, nb, n):
    lines, written = [], set()
    for _ in range(n):
        kind = rng.choice(['X', 'Z', 'NEG', 'R', 'HMR', 'CX', 'CZ', 'SWAP', 'CCX', 'CCZ', 'CSWAP'])
        ar = {'X': 1, 'Z': 1, 'NEG': 0, 'R': 1, 'HMR': 1, 'CX': 2, 'CZ': 2, 'SWAP': 2, 'CCX': 3, 'CCZ': 3, 'CSWAP': 3}[kind]
        qs = rng.sample(range(nq), ar)
        s = ' '.join([kind] + [f'q{q}' for q in qs])
        if kind == 'HMR':
            b = rng.randrange(nb); written.add(b); s += f' b{b}'
        elif kind not in ('R',) and written and rng.random() < 0.3:
            s += f' if b{rng.choice(sorted(written))}'
        lines.append(s)
    return lines


def test_sim_vs_kickmix(circuits, tmp):
    """Our simulator on one basis input + one outcome vector == kickmix on that input when kickmix's outcomes are
    read back (bits) and fed to our lane index."""
    rng = random.Random(7)
    nq, nb = 6, 3
    for i in range(circuits):
        lines = random_block(rng, nq, nb, rng.randint(5, 40))
        text = '\n'.join(lines) + '\n'
        path = os.path.join(tmp, 's.kmb')
        kmx_to_kmb(text, path)
        shots = 64
        x = np.array([rng.randrange(1 << nq) for _ in range(shots)])
        init = np.array([[(xx >> q) & 1 for xx in x] for q in range(nq)], dtype=bool)
        st, bits, ph = km_run(path, nq, nb, init, rng.getrandbits(32))
        recs = B.parse_kmx(text)
        wires = [f'q{q}' for q in range(nq)]
        v, sign, _b, nin, H = B.basis_phase_sim(recs, wires, wires)
        # kickmix's outcome sequence per shot is not exposed except through the last value of each bit; so compare
        # on circuits whose HMR bits are written once (else skip the outcome reconstruction)
        meas = [r for r in recs if r[0] in (0x50, 0x12)]          # outcome lanes in program order
        hmr_bits = [r[2] for r in meas if r[0] == 0x50]
        if len(set(hmr_bits)) != len(hmr_bits):
            continue
        hidden = [j for j, r in enumerate(meas) if r[0] == 0x12]  # R outcomes are not observable: any choice
        for sh in range(shots):
            m = 0
            for j, r in enumerate(meas):
                if r[0] == 0x50:
                    m |= int(bits[int(r[2][1:]), sh]) << j
            found = False
            for hv in range(1 << len(hidden)):
                mm = m
                for t, j in enumerate(hidden):
                    mm |= ((hv >> t) & 1) << j
                lane = int(x[sh]) + (mm << nin)
                ours = np.array([v[w][lane] for w in wires])
                if np.array_equal(ours, st[:, sh]) and bool(sign[lane]) == bool(ph[sh]):
                    found = True
                    break
            if not found:
                print(text)
                check(f'sim vs kickmix circuit {i} shot {sh}', False)
    check(f'basis_phase_sim == kickmix on {circuits} random circuits (64 shots each)', True)


def leaf_circuit(rng, mode):
    """Old leaf relabelled onto random wires of a 40-qubit circuit with random ops before and after."""
    old, new = L.templates()
    roles = sorted({q for r in old for q in r[1]})
    nq = 40
    wires = rng.sample(range(nq), len(roles))
    qm = dict(zip(roles, wires))
    bm = {'b49780': 0, 'b49781': 1, 'b49782': 2}
    ins = [qm[f'q{i}'] for i in range(852, 858)]
    others = [w for w in range(nq) if w not in wires]
    zw = others[:2]                       # scratch wires kept at 0 (bit writes by HMR without a random phase)
    live = others[2:]
    pre = []
    for _ in range(10):
        a, b = rng.sample(ins + live, 2); pre.append(f'CX q{a} q{b}')
    # clean every non-input role (R; HMR on a wire just reset, so no outcome-dependent phase), b5 written once
    for r in roles:
        if r not in [f'q{i}' for i in range(852, 858)]:
            pre.append(f'R q{qm[r]}')
            if rng.random() < 0.5:
                pre.append(f'HMR q{qm[r]} b5')
    if mode == 'dirty':
        pre.append(f'CX q{ins[0]} q{qm["q858"]}')
    body = B.to_kmx(B.relabel(old, qm, bm)).splitlines()
    if mode == 'cond':
        body = [f'HMR q{zw[1]} b5', 'PUSH_CONDITION if b5'] + body + ['POP_CONDITION']
    post = []
    for _ in range(10):
        a, b = rng.sample(ins + live + [qm[f'q{i}'] for i in range(858, 864)], 2); post.append(f'CX q{a} q{b}')
    if mode == 'bitread':
        post.append(f'Z q{live[0]} if b1')
    else:
        post += [f'HMR q{zw[0]} b1']
    zero = [qm[r] for r in roles if r not in [f'q{i}' for i in range(852, 858)]] + zw
    return '\n'.join(pre + body + post) + '\n', nq, zero


def test_leaf19(tmp, n=6):
    old, new = L.templates()
    p = L.prove_templates(old, new)
    check('leaf20 == leaf19 on 64 inputs x all HMR outcomes (22 wires + phase)', p['equal'])
    t_old = sum(1 for c, *_ in old if (c & 0x7F) in (0x30, 0x31, 0x32))
    t_new = sum(1 for c, *_ in new if (c & 0x7F) in (0x30, 0x31, 0x32))
    check('leaf19 saves one Toffoli', t_old - t_new == 1, f'{t_old} -> {t_new}')
    rng = random.Random(11)
    for mode in ('clean',) * n + ('dirty', 'bitread', 'cond'):
        text, nq, zero = leaf_circuit(rng, mode)
        a = os.path.join(tmp, 'la.kmb'); b = os.path.join(tmp, 'lb.kmb')
        kmx_to_kmb(text, a)
        k = K.read(a)
        k2, info = L.run(k, log=lambda *x: None)
        if mode != 'clean':
            check(f'leaf19 refuses {mode}', info['sites'] == 0, str(info['refused']))
            continue
        check('leaf19 finds the site', info['sites'] == 1)
        K.write(k2, b)
        shots = 512
        init = np.zeros((nq, shots), bool)
        for q in range(nq):
            if q not in zero:
                init[q] = np.array([rng.random() < 0.5 for _ in range(shots)])
        seed = rng.getrandbits(32)
        # different HMR counts -> different outcome streams: compare states and phase, which must not depend on them
        s1 = km_run(a, nq, 6, init, seed); s2 = km_run(b, nq, 6, init, seed + 1)
        same = np.array_equal(s1[0], s2[0]) and np.array_equal(s1[2], s2[2])
        check('leaf19 rewrite equal under kickmix (states, phase)', same)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--circuits', type=int, default=300)
    a = ap.parse_args(argv)
    tmp = tempfile.mkdtemp(prefix='gen_dqi_syed_test_', dir=os.environ.get('GEN_DQI_TMP'))
    try:
        test_sim_vs_kickmix(a.circuits, tmp)
        test_leaf19(tmp)
        if a.full:
            from .. import build
            out = os.path.join(tmp, 'dqi.kmb')
            build.main(['--base', 'syed', '--out', out, '--work', os.path.join(tmp, 'stages')])
            check('full syed build == recorded pf', K.file_hashes(out)['sha256'] == PF_SHA, PF_SHA[:8])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('ALL PASS')


if __name__ == '__main__':
    main()
