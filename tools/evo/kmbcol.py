# Own column-level reader/writer for binary kmb (format inferred from reading a public applier; not their code).
# header 104 bytes; u32 @20 = num_qubits, @24 = num_bits, @28 = nregs; 9 x u64 counts @32.
# then nregs register blocks (k=0,len), then 11 columns (k,len): 1 = op bytes, 2..4 = 3q a,b,t, 5..6 = 2q a,t,
# 7 = 1q target (cat 1,5), 8 = bit (cat 4,5), 9 = guard (op&128).
import struct, hashlib, numpy as np

def cat(o):
    return (o & 127) >> 4

class Kmb:
    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            self.header = bytearray(f.read(104))
            regs = struct.unpack_from('<I', self.header, 28)[0]
            for _ in range(regs):
                k, n = struct.unpack('<QQ', f.read(16)); assert k == 0; f.seek(n, 1)
            self.prefix = f.tell(); self.columns = {}
            for _ in range(11):
                k, n = struct.unpack('<QQ', f.read(16)); self.columns[k] = (f.tell(), n); f.seek(n, 1)
        self.ops = np.memmap(path, 'u1', 'r', offset=self.columns[1][0], shape=self.columns[1][1])
        self.arr = {k: np.memmap(path, '<u4', 'r', offset=self.columns[k][0], shape=self.columns[k][1] // 4) for k in range(2, 10)}
        self.nq = struct.unpack_from('<I', self.header, 20)[0]; self.nb = struct.unpack_from('<I', self.header, 24)[0]
        self._cum = None

    def counts(self, o):
        c = cat(o); n3 = int(np.count_nonzero(c == 3)); n2 = int(np.count_nonzero(c == 2))
        return {2: n3, 3: n3, 4: n3, 5: n2, 6: n2, 7: int(np.count_nonzero((c == 1) | (c == 5))),
                8: int(np.count_nonzero((c == 4) | (c == 5))), 9: int(np.count_nonzero(o & 128))}

    def cursor(self, s):
        return self.counts(np.asarray(self.ops[:s]))

    def decode(self, s, e, cur=None):
        cur = dict(cur or self.cursor(s)); out = []
        for o in np.asarray(self.ops[s:e]):
            o = int(o); c = cat(o); a = b = t = bit = g = 0
            if c == 3:
                a = int(self.arr[2][cur[2]]); b = int(self.arr[3][cur[3]]); t = int(self.arr[4][cur[4]]); cur[2] += 1; cur[3] += 1; cur[4] += 1
            elif c == 2:
                a = int(self.arr[5][cur[5]]); t = int(self.arr[6][cur[6]]); cur[5] += 1; cur[6] += 1
            elif c in (1, 5):
                t = int(self.arr[7][cur[7]]); cur[7] += 1
            if c in (4, 5):
                bit = int(self.arr[8][cur[8]]); cur[8] += 1
            if o & 128:
                g = int(self.arr[9][cur[9]]); cur[9] += 1
            out.append([o, a, b, t, bit, g])
        return out, cur

def encode(gates):
    r = {k: [] for k in range(1, 10)}
    for op, a, b, t, bit, g in gates:
        r[1].append(op); c = cat(op)
        if c == 3: r[2].append(a); r[3].append(b); r[4].append(t)
        elif c == 2: r[5].append(a); r[6].append(t)
        elif c in (1, 5): r[7].append(t)
        if c in (4, 5): r[8].append(bit)
        if op & 128: r[9].append(g)
    return r

def apply(src, dest, plans):
    """plans: list of (start, end, old_gates, new_gates) sorted by start; asserts old block equality."""
    K = Kmb(src); counts = list(struct.unpack_from('<9Q', K.header, 32))
    maxbit = K.nb - 1; maxq = K.nq - 1; edits = {k: [] for k in range(1, 10)}
    prev = 0; cur = {k: 0 for k in range(2, 10)}
    for start, end, old_g, new_g in plans:
        assert start >= prev
        adv = K.counts(np.asarray(K.ops[prev:start])); cur = {k: cur[k] + adv[k] for k in cur}
        old, new = encode(old_g), encode(new_g)
        assert len(old[1]) == end - start and np.array_equal(np.asarray(K.ops[start:end]), np.array(old[1], dtype='u1')), ('ops', start)
        edits[1].append((start, end, bytes(new[1])))
        for k in range(2, 10):
            assert np.array_equal(np.asarray(K.arr[k][cur[k]:cur[k] + len(old[k])]), np.array(old[k], dtype='<u4')), (start, k)
            edits[k].append((cur[k] * 4, (cur[k] + len(old[k])) * 4, b''.join(struct.pack('<I', v) for v in new[k])))
            cur[k] += len(old[k])
        for idx, k in ((0, 1), (1, 2), (2, 5), (3, 7), (4, 8), (5, 9)):
            counts[idx] += len(new[k]) - len(old[k])
        for v in new[8]: maxbit = max(maxbit, v)
        for v in new[9]: maxbit = max(maxbit, v & 0x7fffffff)
        for k in (2, 3, 4, 5, 6, 7):
            if new[k]: maxq = max(maxq, max(new[k]))
        prev = end
    hdr = bytearray(K.header); struct.pack_into('<9Q', hdr, 32, *counts); struct.pack_into('<II', hdr, 20, maxq + 1, maxbit + 1)
    with open(src, 'rb') as f, open(dest, 'wb') as o:
        o.write(hdr); f.seek(104); o.write(f.read(K.prefix - 104))
        def copy(off, n):
            f.seek(off)
            while n:
                b = f.read(min(n, 1 << 22)); assert b; o.write(b); n -= len(b)
        for k in range(1, 12):
            off, n = K.columns[k]; items = edits.get(k, []); last = 0
            o.write(struct.pack('<QQ', k, n + sum(len(b) - (e - s) for s, e, b in items)))
            for s, e, b in items:
                assert last <= s <= e <= n; copy(off + last, s - last); o.write(b); last = e
            copy(off + last, n - last)
    h = hashlib.sha256()
    with open(dest, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''): h.update(blk)
    return h.hexdigest()

def toff_static(K):
    # Toffoli-like = CCX/CCZ/CSWAP (+init_and): count cat-3 ops
    return int(np.count_nonzero(cat(np.asarray(K.ops)) == 3))
