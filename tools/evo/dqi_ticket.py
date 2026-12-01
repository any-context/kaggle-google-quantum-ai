#!/usr/bin/env python3
"""dqi_ticket.py IN.kmb OUT.kmb TAG: a byte variant of a circuit = the same gates plus one trailing INFO_TAG.

The verifier seeds its draw from the file's sha256 (plus a salt), so the variant gets an independent DQI draw
(failed-shot lottery) at the same static cost. Own stream-level writer (src/gen_dqi/kmb.py); the gates are not
touched: op types and all operand streams are asserted identical up to the appended tag.

    .venv/bin/python -I tools/evo/dqi_ticket.py build/sub/P37/pf/dqi.kmb OUT.kmb t1
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from gen_dqi import kmb as K  # noqa: E402


def main():
    src, dst, tag = sys.argv[1], sys.argv[2], sys.argv[3].encode()
    k = K.read(src)
    n0, t0 = len(k.ops), len(k.tag_ends)
    ops = np.concatenate([k.ops, np.array([K.INFO_TAG], dtype=np.uint8)])
    ends = np.concatenate([k.tag_ends, np.array([len(k.tag_chars) + len(tag)], dtype="<u8")])
    k2 = K.Kmb(k.num_qubits, k.num_bits, k.registers_raw, k.num_registers, ops, k.s, k.angles_raw, ends,
               k.tag_chars + tag, dst)
    h = K.write(k2, dst)
    back = K.read(dst)
    assert np.array_equal(back.ops[:n0], k.ops) and len(back.ops) == n0 + 1 and back.ops[-1] == K.INFO_TAG
    assert all(np.array_equal(back.s[x], k.s[x]) for x in K.U32_STREAMS) and back.angles_raw == k.angles_raw
    assert back.tags()[:t0] == k.tags() and back.tags()[-1] == tag.decode()
    print(f"{dst}: ops {n0} + 1 INFO_TAG '{tag.decode()}', sha256 {h['sha256'][:12]}, md5 {h['md5'][:8]}, "
          f"static {back.static_counts()}")


if __name__ == "__main__":
    main()
