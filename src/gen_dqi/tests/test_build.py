"""gen_dqi acceptance tests.

    cd src && ../.venv/bin/python -m gen_dqi.tests.test_build [--fast] [--tb-crosscheck] [--shots N --circuits N]

1. own kmb reader/writer: the published ticket round-trips byte for byte (859ff092).
2. own ticket strip -> file A 2c043a9a (team record); own append(file A, r46zd20Aa) -> 859ff092.
3. (--tb-crosscheck) ThemBones' midprize_nb_reroll.py (temp copy, python -I) strips the ticket to the same bytes.
4. measure_first exactness on random small circuits, kickmix Simulator (all qubits, all bits, shot phase), plus
   negative controls (a touch of t or m inside the window must be refused).
5. (not --fast) the full build == P30 dqi 52ba9691 / md5 36891911.
"""
from __future__ import annotations

import argparse
import io
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .. import base_tb901, kmb as K, ticket as T
from ..build import P30_DQI
from ..passes import measure_first as MF

REPO = Path(__file__).resolve().parents[3]


def check(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        raise SystemExit(1)


def kmx_to_kmb(text: str, path: str):
    import kickmix as km
    km.Circuit.from_file(io.StringIO(text), format='kmx').to_file(path, format='kmb')


def simulate(path: str, nq: int, nb: int, init: np.ndarray, seed: int):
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


def random_site_circuit(rng: random.Random, nq: int, poison: str | None):
    """One site: random prefix; CCX a b t; random ops avoiding t and m (or touching one, if poison); HMR t m;
    random suffix using m. The only HMR is the site's, so kickmix draws the same outcome in both circuits."""
    qs = list(range(nq))
    lines = []

    def rand_op(avoid):
        pool = [q for q in qs if q not in avoid]
        kind = rng.choice(['CX', 'CCX', 'X', 'CZ', 'Z', 'CCZ'])
        if kind in ('CX', 'CZ'):
            a, b = rng.sample(pool, 2); return f'{kind} q{a} q{b}'
        if kind in ('CCX', 'CCZ'):
            a, b, c = rng.sample(pool, 3); return f'{kind} q{a} q{b} q{c}'
        return f'{kind} q{rng.choice(pool)}'
    for _ in range(rng.randint(3, 12)):
        lines.append(rand_op(()))
    a, b, t = rng.sample(qs, 3)
    if poison == 'cond':                       # the CCX under a condition: refused (conservative)
        lines.append('PUSH_CONDITION if b1')
    lines.append(f'CCX q{a} q{b} q{t}')
    win = [rand_op((t,)) for _ in range(rng.randint(0, 8))]
    if poison == 't':
        win.insert(rng.randint(0, len(win)), f'CX q{a} q{t}')
    if poison == 'm':
        win.insert(rng.randint(0, len(win)), 'BIT_STORE1 b0')
    if poison == 'cond':
        win.append('POP_CONDITION')
    if poison is None and rng.random() < 0.3:  # a conditioned block inside the window: still a site, still exact
        k = rng.randint(0, len(win))
        win[k:k] = ['PUSH_CONDITION if b1', rand_op((t,)), 'POP_CONDITION']
    lines += win
    lines.append(f'HMR q{t} b0')
    for _ in range(rng.randint(0, 6)):
        o = rand_op((t,))
        lines.append(o + (' if b0' if o.split()[0] in ('CX', 'CZ', 'X', 'Z') and rng.random() < 0.5 else ''))
    return '\n'.join(lines) + '\n'


def test_exactness(circuits: int, shots: int, tmp: str):
    rng = random.Random(20261121)
    nq, nb = 7, 2
    for poison in (None, 't', 'm', 'cond'):
        n_sites = 0
        for i in range(circuits if poison is None else max(20, circuits // 5)):
            text = random_site_circuit(rng, nq, poison)
            src = os.path.join(tmp, 'a.kmb'); dst = os.path.join(tmp, 'b.kmb')
            kmx_to_kmb(text, src)
            k = K.read(src)
            sites, _ = MF.find_sites(k, log=lambda *x: None)
            if poison is not None:
                check(f'refuse poison={poison} #{i}', len(sites) == 0)
                continue
            check(f'site found #{i}', len(sites) == 1)
            n_sites += 1
            k2 = MF.apply_sites(k, sites)
            K.write(k2, dst)
            c1 = k.static_counts(); c2 = k2.static_counts()
            assert c2['toffoli_like'] == c1['toffoli_like'] - 1 and c2['ops'] == c1['ops']
            init = np.array([[rng.random() < 0.5 for _ in range(shots)] for _ in range(nq)], dtype=bool)
            seed = rng.getrandbits(64)
            s1 = simulate(src, nq, nb, init, seed); s2 = simulate(dst, nq, nb, init, seed)
            same = all(np.array_equal(x, y) for x, y in zip(s1, s2))
            if not same:
                print(text)
            check(f'exact #{i}', same)
        if poison is None:
            print(f'exactness: {n_sites} random sites x {shots} shots: states, bits, phases equal')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true')
    ap.add_argument('--tb-crosscheck', action='store_true')
    ap.add_argument('--circuits', type=int, default=200)
    ap.add_argument('--shots', type=int, default=256)
    a = ap.parse_args(argv)
    tmp = tempfile.mkdtemp(prefix='gen_dqi_test_', dir=os.environ.get('GEN_DQI_TMP'))
    try:
        test_exactness(a.circuits, a.shots, tmp)
        t = K.read(str(base_tb901.TICKET))
        check('kmb round trip (ticket)', base_tb901.sha256_of(t) == base_tb901.TICKET_SHA)
        label, fa = T.strip(t)
        sha_a = base_tb901.sha256_of(fa)
        check('strip -> file A', sha_a.startswith(base_tb901.FILE_A_SHA16) and label == base_tb901.TICKET_LABEL, sha_a)
        check('append(file A, r46zd20Aa) -> ticket', base_tb901.sha256_of(T.append(fa, label)) == base_tb901.TICKET_SHA)
        if a.tb_crosscheck:
            tool = base_tb901.GEN / 'tools/midprize_nb_reroll.py'
            d = tempfile.mkdtemp(dir=tmp)
            shutil.copy(tool, d)
            out = os.path.join(tmp, 'fileA_tb.kmb')
            r = subprocess.run([sys.executable, '-I', os.path.join(d, 'midprize_nb_reroll.py'), 'strip',
                                str(base_tb901.TICKET), out], capture_output=True, text=True, cwd=d,
                               env={'PATH': '/usr/bin:/bin'})
            print(r.stdout.strip())
            check('TB strip == own strip', K.file_hashes(out)['sha256'] == sha_a)
            os.remove(out)
        if not a.fast:
            from .. import build
            out = os.path.join(tmp, 'dqi.kmb')
            build.main(['--out', out])
            check('build == P30 dqi', K.file_hashes(out) == P30_DQI, str(P30_DQI))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('ALL PASS')


if __name__ == '__main__':
    main()
