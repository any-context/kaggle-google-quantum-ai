"""inv_decode.frames [MINW] KMX : conditional-complement frames (X t ; CX s t)* with one control s over >= MINW targets (own code).
Each frame = start of an add/sub row whose sign wire is s. Prints op index, s, targets."""
import sys
import sys as _s
from pathlib import Path
_s.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gen_invsqrt.tests.sim import parse
def load(p=_s.argv[2] if len(_s.argv) > 2 else None):
    o, s = parse(Path(p).read_text().split("\n")); return o, s, None
ops, src, lines = load()
MINW = int(sys.argv[1]) if len(sys.argv) > 1 else 5
i = 0; out = []
while i < len(ops) - 1:
    s = None; tg = []; j = i
    while j + 1 < len(ops) and ops[j][0] == 'X' and ops[j + 1][0] == 'CX' and ops[j + 1][1][1] == ops[j][1][0] and ops[j][2] is None and ops[j + 1][2] is None \
            and (s is None or ops[j + 1][1][0] == s):
        s = ops[j + 1][1][0]; tg.append(ops[j][1][0]); j += 2
    if len(tg) >= MINW:
        out.append((i, s, tg)); i = j
    else:
        i += 1
for o in out: print(o[0], 'q%d' % o[1], len(o[2]), ' '.join('q%d' % t for t in o[2]))
print('frames', len(out))
