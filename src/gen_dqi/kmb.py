"""Own reader / writer for kickmix binary circuits (.kmb, format version 2), stream level.

Layout (as kickmix writes it): 16-byte magic | <IIII version, num_qubits, num_bits, num_registers |
<9Q counts (ops, qqq, qq, q, b, c, angles, info_tags, info_tag_chars) | register packets (type 0) |
packet 1 op types (1 byte / op) | packets 2..9 u32 streams qqq0 qqq1 qqq2 qq0 qq1 q0 b0 bc | packet 10 angles
(16 bytes each) | packet 11 info tags ('<Q n' + n u64 end offsets + chars). Every packet = '<QQ type, length' + payload.

Op-type byte: 0x30 bits = qubit arity class (0x30: 3 qubits, 0x20: 2, 0x10: 1), 0x40 = has a target bit (b0),
0x80 = has a condition bit (bc). Base op = code & 0x7F, except PUSH_CONDITION = 0x81 (which has bc, no 0x80 meaning).

This module is our own code (gen_dqi); the format is kickmix's.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = bytes.fromhex('d750c7d5c329d326e3cc9f6834f2b8bf')
U32_STREAMS = ('qqq0', 'qqq1', 'qqq2', 'qq0', 'qq1', 'q0', 'b0', 'bc')
COUNT_KEYS = ('ops', 'qqq', 'qq', 'q', 'b', 'c', 'angle', 'info_tags', 'info_tag_chars')
STREAM_COUNT = dict(qqq0='qqq', qqq1='qqq', qqq2='qqq', qq0='qq', qq1='qq', q0='q', b0='b', bc='c')

# op codes used by the passes
INFO_TAG = 0x06
POP_CONDITION = 0x01
PUSH_CONDITION = 0x81
Z, X, R, Z_POW = 0x10, 0x11, 0x12, 0x13
HMR = 0x50
CZ, CX, SWAP = 0x20, 0x21, 0x22
CCZ, CCX, CSWAP = 0x30, 0x31, 0x32
IF = 0x80
TOFFOLI_LIKE = (CCZ, CCX, CSWAP, CCZ | IF, CCX | IF, CSWAP | IF)


@dataclass
class Kmb:
    """A .kmb held as numpy arrays (op types and the 8 u32 streams) plus the raw bytes of everything else."""
    num_qubits: int
    num_bits: int
    registers_raw: bytes            # the register packets, verbatim
    num_registers: int
    ops: np.ndarray                 # uint8
    s: dict                         # name -> uint32 array
    angles_raw: bytes
    tag_ends: np.ndarray            # uint64
    tag_chars: bytes
    path: str = ''
    meta: dict = field(default_factory=dict)

    # ---- derived ----
    def counts(self):
        return [len(self.ops), len(self.s['qqq0']), len(self.s['qq0']), len(self.s['q0']), len(self.s['b0']),
                len(self.s['bc']), len(self.angles_raw) // 16, len(self.tag_ends), len(self.tag_chars)]

    def tags(self):
        out, a = [], 0
        for e in self.tag_ends.tolist():
            out.append(self.tag_chars[a:e].decode('utf-8', 'replace'))
            a = e
        return out

    def static_counts(self):
        t = self.ops
        base = np.where(t == PUSH_CONDITION, t, t & 0x7F)
        tof = int(np.isin(t, TOFFOLI_LIKE).sum())
        return dict(ops=len(t), toffoli_like=tof, num_qubits=self.num_qubits, num_bits=self.num_bits,
                    hmr=int((base == HMR).sum()), cz_if=int((t == (CZ | IF)).sum()),
                    ccx=int((t == CCX).sum()), ccz=int((t == CCZ).sum()))


def read(path: str) -> Kmb:
    with open(path, 'rb') as fh:
        buf = fh.read()
    return parse(buf, path)


def parse(buf: bytes, path: str = '') -> Kmb:
    mv = memoryview(buf)
    if bytes(mv[:16]) != MAGIC:
        raise ValueError(f'{path}: not a .kmb (magic)')
    version, nq, nb, nreg = struct.unpack_from('<4I', mv, 16)
    if version != 2:
        raise ValueError(f'{path}: kmb version {version}')
    counts = dict(zip(COUNT_KEYS, struct.unpack_from('<9Q', mv, 32)))
    pos = 104
    reg0 = pos
    for _ in range(nreg):
        ptype, plen = struct.unpack_from('<QQ', mv, pos)
        assert ptype == 0, 'register packet expected'
        pos += 16 + plen
    registers_raw = bytes(mv[reg0:pos])

    def packet(want):
        nonlocal pos
        ptype, plen = struct.unpack_from('<QQ', mv, pos)
        if ptype != want:
            raise ValueError(f'{path}: packet {ptype}, expected {want}')
        off = pos + 16
        pos = off + plen
        return off, plen

    off, n = packet(1)
    ops = np.frombuffer(buf, dtype=np.uint8, count=n, offset=off)
    s = {}
    for i, name in enumerate(U32_STREAMS):
        off, n = packet(2 + i)
        s[name] = np.frombuffer(buf, dtype='<u4', count=n // 4, offset=off)
        assert len(s[name]) == counts[STREAM_COUNT[name]], name
    off, n = packet(10)
    angles_raw = bytes(mv[off:off + n])
    off, n = packet(11)
    (ntag,) = struct.unpack_from('<Q', mv, off)
    tag_ends = np.frombuffer(buf, dtype='<u8', count=ntag, offset=off + 8)
    tag_chars = bytes(mv[off + 8 + 8 * ntag: off + n])
    if pos != len(buf):
        raise ValueError(f'{path}: {len(buf) - pos} trailing bytes')
    assert len(ops) == counts['ops']
    return Kmb(nq, nb, registers_raw, nreg, ops, s, angles_raw, tag_ends, tag_chars, path)


def serialize_chunks(k: Kmb):
    """Yield the bytes of k as a .kmb, in order (no full copy in memory)."""
    yield MAGIC
    yield struct.pack('<4I', 2, k.num_qubits, k.num_bits, k.num_registers)
    yield struct.pack('<9Q', *k.counts())
    yield k.registers_raw
    ops = np.ascontiguousarray(k.ops, dtype=np.uint8)
    yield struct.pack('<QQ', 1, len(ops))
    yield memoryview(ops)
    for i, name in enumerate(U32_STREAMS):
        a = np.ascontiguousarray(k.s[name], dtype='<u4')
        yield struct.pack('<QQ', 2 + i, 4 * len(a))
        yield memoryview(a).cast('B')
    yield struct.pack('<QQ', 10, len(k.angles_raw))
    yield k.angles_raw
    ends = np.ascontiguousarray(k.tag_ends, dtype='<u8')
    yield struct.pack('<QQ', 11, 8 + 8 * len(ends) + len(k.tag_chars))
    yield struct.pack('<Q', len(ends))
    yield memoryview(ends).cast('B')
    yield k.tag_chars


def write(k: Kmb, out_path: str) -> dict:
    """Write k; return its sha256 and md5."""
    h, m = hashlib.sha256(), hashlib.md5()
    with open(out_path, 'wb') as fh:
        for c in serialize_chunks(k):
            h.update(c)
            m.update(c)
            fh.write(c)
    return dict(sha256=h.hexdigest(), md5=m.hexdigest())


def file_hashes(path: str) -> dict:
    h, m = hashlib.sha256(), hashlib.md5()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 24), b''):
            h.update(b)
            m.update(b)
    return dict(sha256=h.hexdigest(), md5=m.hexdigest())


def operand_index(ops: np.ndarray):
    """Per-op start index into each stream class: (i3, i2, i1, ib, ic) arrays of length len(ops)+1 (exclusive prefix
    sums), so op j's 3-qubit operands are qqq*[i3[j]] when it has them."""
    t = ops
    cls = t & 0x30
    pre = lambda m: np.concatenate([[0], np.cumsum(m, dtype=np.int64)])
    return (pre(cls == 0x30), pre(cls == 0x20), pre(cls == 0x10), pre((t & 0x40) != 0), pre((t & 0x80) != 0))
