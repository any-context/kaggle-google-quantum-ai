"""Block-level helpers for content-match passes (own code).

- kmx text <-> op records: an op record is (code, qubits tuple, b0 or None, bc or None), codes as in kmb.py.
- decode(k, a, e, idx): the op records of k.ops[a:e] (needs kmb.operand_index(k.ops)).
- splice(k, edits): rebuild the streams with windows replaced, edits = {start: (end, [records])}, disjoint windows.
- basis_phase_sim(records, ...): exact simulator for blocks of X/Z/NEG/CX/CZ/SWAP/CCX/CCZ/CSWAP/R/HMR (+ 'if b'):
  on a computational-basis input every such block maps |v> to (+-1)|g(v, m)> for HMR outcome vector m, so running
  all inputs x all outcome vectors (bit-parallel) decides block equality exactly, phase included.
  kickmix semantics (checked against the engine in tests/test_syed.py): R = reset with an unrecorded X-basis kick,
  i.e. like HMR it multiplies by (-1)^(m v) for a fresh random m that is not stored; so R gets an outcome lane too
  and a block that applies R to a non-zero value fails the outcome-independence check (it decoheres).
"""
from __future__ import annotations

import re

import numpy as np

from . import kmb as K

NAME = {'NEG': 0x00, 'Z': 0x10, 'X': 0x11, 'R': 0x12, 'HMR': 0x50, 'CZ': 0x20, 'CX': 0x21, 'SWAP': 0x22,
        'CCZ': 0x30, 'CCX': 0x31, 'CSWAP': 0x32}
CODE = {v: k for k, v in NAME.items()}
_tok = re.compile(r'([qb])(\d+)')


def parse_kmx(text):
    """Parse a (small) kmx text block into records with symbolic labels ('q852', 'b49781')."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        cond = None
        if ' if ' in line:
            line, c = line.split(' if ')
            cond = c.strip()
        parts = line.split()
        name, args = parts[0], parts[1:]
        code = NAME[name]
        qs = tuple(a for a in args if a[0] == 'q')
        bs = [a for a in args if a[0] == 'b']
        assert len(qs) == (code >> 4) & 3, line
        b0 = bs[0] if bs else None
        if b0 is not None:
            code |= 0x40
        if cond is not None:
            code |= 0x80
        out.append((code, qs, b0, cond))
    return out


def decode(k: K.Kmb, a: int, e: int, idx):
    i3, i2, i1, ib, ic = idx
    s = k.s
    recs = []
    for j in range(a, e):
        t = int(k.ops[j])
        c = t & 0x30
        if c == 0x30:
            p = i3[j]; qs = (int(s['qqq0'][p]), int(s['qqq1'][p]), int(s['qqq2'][p]))
        elif c == 0x20:
            p = i2[j]; qs = (int(s['qq0'][p]), int(s['qq1'][p]))
        elif c == 0x10:
            qs = (int(s['q0'][i1[j]]),)
        else:
            qs = ()
        b0 = int(s['b0'][ib[j]]) if t & 0x40 else None
        bc = int(s['bc'][ic[j]]) if t & 0x80 else None
        recs.append((t, qs, b0, bc))
    return recs


def relabel(recs, qmap, bmap):
    return [(c, tuple(qmap[q] for q in qs), None if b0 is None else bmap[b0], None if bc is None else bmap[bc])
            for c, qs, b0, bc in recs]


def match_labels(tmpl, recs):
    """Injective label maps (qubits, bits) taking template records onto recs, or None."""
    if len(tmpl) != len(recs):
        return None
    qm, bm, qinv, binv = {}, {}, {}, {}

    def bind(m, inv, a, b):
        if a in m:
            return m[a] == b
        if b in inv:
            return False
        m[a] = b; inv[b] = a
        return True

    for (c1, q1, b01, bc1), (c2, q2, b02, bc2) in zip(tmpl, recs):
        if c1 != c2:
            return None
        for a, b in zip(q1, q2):
            if not bind(qm, qinv, a, b):
                return None
        if b01 is not None and not bind(bm, binv, b01, b02):
            return None
        if bc1 is not None and not bind(bm, binv, bc1, bc2):
            return None
    return qm, bm


def splice(k: K.Kmb, edits) -> K.Kmb:
    """edits: {start: (end, records)}; op window [start, end) replaced by records (disjoint windows)."""
    ops = k.ops
    names = ('qqq0', 'qqq1', 'qqq2', 'qq0', 'qq1', 'q0', 'b0', 'bc')
    idx = K.operand_index(ops)
    out_ops, out = [], {nm: [] for nm in names}
    keyof = dict(qqq0=0, qqq1=0, qqq2=0, qq0=1, qq1=1, q0=2, b0=3, bc=4)
    pos = 0
    for st in sorted(edits):
        en, recs = edits[st]
        assert st >= pos and en >= st
        out_ops.append(ops[pos:st])
        for nm in names:
            pi = idx[keyof[nm]]
            out[nm].append(k.s[nm][pi[pos]:pi[st]])
        for code, qs, b0, bc in recs:
            assert (code & 0x30) >> 4 == len(qs)
            out_ops.append(np.array([code], np.uint8))
            slots = {3: ('qqq0', 'qqq1', 'qqq2'), 2: ('qq0', 'qq1'), 1: ('q0',), 0: ()}[len(qs)]
            for nm, q in zip(slots, qs):
                out[nm].append(np.array([q], np.uint32))
            assert (b0 is not None) == bool(code & 0x40) and (bc is not None) == bool(code & 0x80)
            if b0 is not None:
                out['b0'].append(np.array([b0], np.uint32))
            if bc is not None:
                out['bc'].append(np.array([bc], np.uint32))
        pos = en
    out_ops.append(ops[pos:])
    for nm in names:
        pi = idx[keyof[nm]]
        out[nm].append(k.s[nm][pi[pos]:])
    new_s = {nm: np.concatenate(out[nm]).astype('<u4') for nm in names}
    return K.Kmb(k.num_qubits, k.num_bits, k.registers_raw, k.num_registers, np.concatenate(out_ops), new_s,
                 k.angles_raw, k.tag_ends, k.tag_chars, meta=dict(k.meta))


def to_kmx(recs):
    lines = []
    for code, qs, b0, bc in recs:
        name = CODE[code & 0x7F]
        s = ' '.join([name] + [f'q{q}' if isinstance(q, int) else q for q in qs]
                     + ([f'b{b0}' if isinstance(b0, int) else b0] if b0 is not None else []))
        if bc is not None:
            s += f' if {"b%d" % bc if isinstance(bc, int) else bc}'
        lines.append(s)
    return '\n'.join(lines) + '\n'


def basis_phase_sim(recs, wires, inputs, init=None, outcome_lanes=None):
    """Run records on all 2^len(inputs) basis inputs x all 2^H HMR outcome vectors (H = number of HMR ops).

    wires: every qubit label used; inputs: labels set to the input bits; others start at init.get(w, 0).
    Returns (state dict wire -> bool lanes, sign lanes, bits dict, nx, H). Lane = x + 2^nin * m, m bit j = the
    outcome of the j-th HMR or R in program order."""
    H = sum(1 for c, *_ in recs if c in (0x50, 0x12))
    nin = len(inputs)
    L = 1 << (nin + H)
    lane = np.arange(L, dtype=np.int64)
    v = {}
    for w in wires:
        v[w] = np.zeros(L, bool) if not (init and init.get(w)) else np.ones(L, bool)
    for i, w in enumerate(inputs):
        v[w] = ((lane >> i) & 1).astype(bool)
    sign = np.zeros(L, bool)
    bits = {}
    h = 0
    for code, qs, b0, bc in recs:
        base = code & 0x7F & ~0x40
        en = bits[bc] if bc is not None else None

        def gate(mask):
            return mask if en is None else (mask & en)
        if base == 0x00:
            sign ^= gate(np.ones(L, bool))
        elif base == 0x10 and not (code & 0x40):
            sign ^= gate(v[qs[0]])
        elif base == 0x11:
            v[qs[0]] = v[qs[0]] ^ gate(np.ones(L, bool))
        elif base == 0x12:
            assert en is None
            m = ((lane >> (nin + h)) & 1).astype(bool)
            h += 1
            sign ^= m & v[qs[0]]
            v[qs[0]] = np.zeros(L, bool)
        elif base == 0x10 and (code & 0x40):  # HMR (0x50)
            assert en is None
            m = ((lane >> (nin + h)) & 1).astype(bool)
            h += 1
            sign ^= m & v[qs[0]]
            v[qs[0]] = np.zeros(L, bool)
            bits[b0] = m
        elif base == 0x20:
            sign ^= gate(v[qs[0]] & v[qs[1]])
        elif base == 0x21:
            v[qs[1]] = v[qs[1]] ^ gate(v[qs[0]])
        elif base == 0x22:
            g = gate(np.ones(L, bool))
            a, b = v[qs[0]].copy(), v[qs[1]].copy()
            v[qs[0]] = np.where(g, b, a); v[qs[1]] = np.where(g, a, b)
        elif base == 0x30:
            sign ^= gate(v[qs[0]] & v[qs[1]] & v[qs[2]])
        elif base == 0x31:
            v[qs[2]] = v[qs[2]] ^ gate(v[qs[0]] & v[qs[1]])
        elif base == 0x32:
            g = gate(v[qs[0]])
            a, b = v[qs[1]].copy(), v[qs[2]].copy()
            v[qs[1]] = np.where(g, b, a); v[qs[2]] = np.where(g, a, b)
        else:
            raise ValueError(f'op 0x{code:02x} not supported')
    return v, sign, bits, nin, H


def block_function(recs, wires, inputs, init=None):
    """Exact action on basis inputs: returns (final state matrix [2^nin, nwires] bool, sign [2^nin] bool) after
    checking that neither depends on the HMR outcomes; raises AssertionError otherwise."""
    v, sign, _bits, nin, H = basis_phase_sim(recs, wires, inputs, init)
    nx = 1 << nin
    st = np.stack([v[w].reshape(1 << H, nx) for w in wires], axis=-1)   # [m, x, w]
    sg = sign.reshape(1 << H, nx)
    assert (st == st[0:1]).all(), 'final wires depend on HMR outcomes'
    assert (sg == sg[0:1]).all(), 'phase depends on HMR outcomes'
    return st[0], sg[0]
