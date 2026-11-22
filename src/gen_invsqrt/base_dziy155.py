"""Diana / Quantum 2026 v155 invsqrt (Q39, sha256 b4ba2126..., official 62,993.55) rebuilt from source.

Source: Kaggle dataset dziyanavalenta/q2026-v155-isr-generator (Apache-2.0, Quantum 2026 / Diana), vendored in
build/gen/vendor/dziy_isr155/src (MANIFEST.sha256; her own files only -- the 285 ThemBones generator files her archive
carries are byte-identical to build/gen/vendor/thembones_inv, checked 2026-11-23). Lineage: Syed Asad Ali (v12/v13
builder) -> team ThemBones (generator, Apache-2.0) -> Quantum 2026 (m9 phase form, affine last DIV2 carry, w8 dial).

What build_dziy155() does (our code; the vendored scripts are read as DATA only, never run):
  1. base_tb39.build_tb39 with her m9 device (769/package/build/m9form.json) in place of ours and the final proof
     against c639a045 off (the device differs, so the file differs) -> sha 709c9452 (her ISR 763/769 base).
  2. her ISR 769 rewrite, re-implemented: the two blocks
       CCX q29 q21 q30; CX q29 q30; CX q21 q30; CX q30 q28; CX q21 q30; CX q29 q30; HMR q30 bM; CZ q29 q21 if bM
     become CX q29 q28 (affine last DIV2 carry; bM is used nowhere else), then the 33 rotation angles get her stored
     offsets (carry_offsets.json, units of 2^-63 half turns) -> sha 2b0906d4.
  3. her ISR 772 dial rewrite: two exact-text span patches (dial_recipe.json) and her 33 refitted rotation angles
     -> sha b4ba2126.
Eligibility caveat: the 33+33 angle values are stored outputs of her fit (the fit code is not in the archive); the
two dial spans are stored as text against her own source-built base (no public circuit is read).

    .venv/bin/python -m gen_invsqrt.build --out X.kmb --base dziy155 [--keep DIR]
"""
from __future__ import annotations

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VENDOR = REPO / 'build/gen/vendor/dziy_isr155'
IT = VENDOR / 'src/repo/experiments/isr/iterations'
P769 = IT / '769_isr_764_m9form/package/build'
P772 = IT / '772_isr_769_dial_w8/package/build'
SHA_BASE = '709c9452ae261096288829e94c9b23d2ad8d388cf06d5f0bf807428d72a664eb'
SHA_769 = '2b0906d4a89da73722ebed6853d5eb8cc7caf361ad41b4d435a708a244a9e247'
SHA_772 = 'b4ba2126a1ac435af2ab4e8e8394eb79bdf9dfae1ccb2aad06e5fad177e47608'
KICKMIX_DIR = REPO / 'data/kickmix'


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_vendor():
    for line in (VENDOR / 'MANIFEST.sha256').read_text().splitlines():
        h, rel = line.split(None, 1)
        if sha256(VENDOR / rel) != h:
            raise RuntimeError(f'vendor file changed: {rel}')


# ---- minimal kmx op codec (same field order as the ThemBones invsqrt_lib) -------------------------------------
def parse_line(s: str):
    tok = s.split()
    name = tok[0]
    cond = None
    if 'if' in tok:
        i = tok.index('if')
        cond = int(tok[i + 1][1:])
        tok = tok[:i]
    qs, bit, ang = [], None, None
    for t in tok[1:]:
        if t[0] == 'q':
            qs.append(int(t[1:]))
        elif t[0] == 'b':
            bit = int(t[1:])
        else:
            ang = Fraction(t)
    return name, tuple(qs), bit, cond, ang


def frac_text(a: Fraction) -> str:
    a = a % 2
    n, d = a.numerator, a.denominator
    assert d & (d - 1) == 0, 'angle must be dyadic'
    k = d.bit_length() - 1
    if not k:
        return f'{n}.0'
    digits = str(n * 5 ** k).rjust(k, '0')
    return (digits[:-k] or '0') + '.' + digits[-k:]


def op_text(op) -> str:
    name, qs, bit, cond, ang = op
    s = name + ''.join(f' q{q}' for q in qs)
    if bit is not None:
        s += f' b{bit}'
    if ang is not None:
        s += ' ' + frac_text(ang)
    if cond is not None:
        s += f' if b{cond}'
    return s


def read_kmb(kmb: Path):
    if str(KICKMIX_DIR) not in sys.path:
        sys.path.insert(0, str(KICKMIX_DIR))
    import kickmix
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        t = Path(td) / 'x.kmx'
        kickmix.Circuit.from_file(str(kmb), format='kmb').to_file(str(t), format='kmx')
        header, ops = [], []
        for line in t.read_text().splitlines():
            s = line.split('#')[0].strip()
            if not s:
                continue
            if s.split()[0] in ('REGISTER', 'APPEND_TO_REGISTER'):
                header.append(s)
            else:
                ops.append(parse_line(s))
    return header, ops


def write_kmb(header, ops, kmb: Path, kmx: Path | None = None) -> int:
    if str(KICKMIX_DIR) not in sys.path:
        sys.path.insert(0, str(KICKMIX_DIR))
    import kickmix
    import tempfile
    text = '\n'.join(list(header) + [op_text(o) for o in ops]) + '\n'
    with tempfile.TemporaryDirectory() as td:
        t = Path(td) / 'x.kmx'
        t.write_text(text)
        c = kickmix.Circuit.from_file(str(t), format='kmx')
        c.to_file(str(kmb), format='kmb')
    if kmx:
        Path(kmx).write_text(text)
    return c.num_qubits


def z_class(a: Fraction) -> str:   # = verify_submission_invsqrt.z_pow_class
    if a % Fraction(1, 2) == 0:
        return 'clifford'
    if a % Fraction(1, 4) == 0:
        return 't'
    return 'rotation'


def rotation_sites(ops):
    return [i for i, o in enumerate(ops) if o[0] == 'Z_POW' and z_class(o[4]) == 'rotation']


# ---- ISR 769 / 772 rewrites ------------------------------------------------------------------------------------
def affine_carry(ops, a=29, b=21, t=30, d=28):
    """CCX a b t; CX a t; CX b t; CX t d; CX b t; CX a t; HMR t m; CZ a b if m  ->  CX a d (m unused elsewhere).
    The block does d ^= a ^ b ^ ab (= a OR b) and leaves t clean; CX a d does d ^= a. They agree only on the reachable
    states (Diana's "affine last DIV2 carry": features [a, b], constant 1); correctness rests on the official all-input
    verifier run of the output, not on this function. Returns (ops, number of sites rewritten)."""
    out, i, n = [], 0, 0
    while i < len(ops):
        o = ops[i]
        if o == ('CCX', (a, b, t), None, None, None) and i + 8 <= len(ops):
            body = ops[i:i + 8]
            m = body[6][2]
            want = [o, ('CX', (a, t), None, None, None), ('CX', (b, t), None, None, None),
                    ('CX', (t, d), None, None, None), ('CX', (b, t), None, None, None),
                    ('CX', (a, t), None, None, None), ('HMR', (t,), m, None, None), ('CZ', (a, b), None, m, None)]
            if body == want and sum(m == x[2] or m == x[3] for x in ops) == 2:
                out.append(('CX', (a, d), None, None, None))
                n += 1
                i += 8
                continue
        out.append(o)
        i += 1
    return out, n


import re as _re

# Context of Diana's insertion cut 145 in her 769 base (3 ops each side; measurement bits normalised), used to place
# the empty-'old' dial insertion on a base whose op indices / bit numbers shifted (lend29 mode).
DIAL_CUT_BEFORE = ['CX q33 q32', 'X q1', 'CCX q33 q1 q24']
DIAL_CUT_AFTER = ['X q1', 'CX q33 q23', 'CX q24 q23']


def _norm(texts, angle_free=False):
    """Rename measurement bits b<N> by first appearance inside the window (b0, b1, ...); angle_free: also replace
    rotation-class Z_POW angles by ROT (for bases whose rotation angles are not Diana's fitted ones)."""
    m, out = {}, []
    for t in texts:
        t = _re.sub(r'b(\d+)', lambda g: 'b%d' % m.setdefault(g.group(1), len(m)), t)
        if angle_free and t.startswith('Z_POW'):
            parts = t.split()
            if z_class(Fraction(parts[2])) == 'rotation':
                parts[2] = 'ROT'
                t = ' '.join(parts)
        out.append(t)
    return out


def _find(text, pat, angle_free=False):
    L, want = len(pat), _norm(pat, angle_free)
    first = pat[0].split()[0]
    return [i for i in range(len(text) - L + 1)
            if text[i].split()[0] == first and _norm(text[i:i + L], angle_free) == want]


def span_patches(ops, patches, content_match=False, angle_free=False):
    """Apply Diana's exact-text span patches. content_match=True: locate each span by its text with measurement-bit
    numbers normalised (unique match), and the empty-'old' insertion by DIAL_CUT_BEFORE/AFTER (unique), instead of by
    the recorded indices (for bases whose op indices shifted, e.g. with LEND29). Bit names inside 'new' are taken
    from the matched span (renamed back)."""
    text = [op_text(o) for o in ops]
    spans = []
    for p in patches:
        a, b, new = p['start'], p['stop'], list(p['new'])
        if content_match:
            if p['old']:
                hits = _find(text, p['old'], angle_free)
                if len(hits) != 1:
                    raise RuntimeError(f'dial patch found {len(hits)} times by content')
                a, b = hits[0], hits[0] + len(p['old'])
                ren, shift = {}, {}
                for o_old, o_new in zip(p['old'], text[a:b]):
                    for x, y in zip(_re.findall(r'b(\d+)', o_old), _re.findall(r'b(\d+)', o_new)):
                        ren[x] = y
                    po, pn = o_old.split(), o_new.split()
                    if po[0] == 'Z_POW' and z_class(Fraction(po[2])) == 'rotation':
                        shift[po[1]] = Fraction(pn[2]) - Fraction(po[2])   # base angle minus Diana's angle, per wire
                new = [_re.sub(r'b(\d+)', lambda g: 'b' + ren.get(g.group(1), g.group(1)), t) for t in new]
                for j, t in enumerate(new):
                    pt = t.split()
                    if pt[0] == 'Z_POW' and pt[1] in shift and z_class(Fraction(pt[2])) == 'rotation':
                        new[j] = ' '.join([pt[0], pt[1], frac_text(Fraction(pt[2]) + shift[pt[1]])] + pt[3:])
            else:
                ctx = DIAL_CUT_BEFORE + DIAL_CUT_AFTER
                hits = _find(text, ctx)
                if len(hits) != 1:
                    raise RuntimeError(f'dial cut found {len(hits)} times by context')
                a = b = hits[0] + len(DIAL_CUT_BEFORE)
        elif text[a:b] != p['old']:
            raise RuntimeError(f'dial patch anchor {a}:{b} differs')
        spans.append((a, b, new))
    out, start = [], 0
    for a, b, new in sorted(spans):
        assert start <= a <= b <= len(ops)
        out.extend(ops[start:a])
        out.extend(parse_line(x) for x in new)
        start = b
    out.extend(ops[start:])
    return out


# LEND29 / "x0g8" (idea: Almond Labs; implementation: mliston kit generators/invsqrt/recipe/sp/x0g8.py, Apache-2.0):
# the x0g guard lend also on the x0 row without an auxiliary carry wire; the lent guard R[0] is recorded as the
# chain's AUX wire. Same two exact-text edits as x0g8.py, expressed as base_tb39 src_edits.
_X0G8_B = (
    "            if aux_ is not None:\n"
    "                _M3x.AUX[nb0_] = ((pre_, post_, aw_, gops_ + pre_, post_ + gops_[::-1]) if gl_ else\n"
    "                                  (pre_, post_, aw_))\n"
    "                c.free_([aw_])\n")
LEND29_EDITS = [
    ['invsqrt_fc2_patch_h1c.py', 'gl_ = bool(o.get("x0g")) and aux_ is not None and R[0] is not None',
     'gl_ = bool(o.get("x0g")) and True and R[0] is not None'],
    ['invsqrt_fc2_patch_h1c.py', _X0G8_B,
     _X0G8_B + "            elif gl_:\n                _M3x.AUX[nb0_] = ([], [], R[0], gops_, gops_[::-1])\n"],
]
MLISTON_INV_SHA = '50f0140e0b6f37d4728047fc0791cc85958ee40977a54d84ad597f94ee5c0e19'


OWN_M9DEV = Path(__file__).resolve().parent / 'data' / 'dziy155_m9dev.json'
DIANA_FORMS = 'v4^v5^d^t7^1,v3^v4,v3^d'


def build_dziy155(out_kmb, keep=None, params=None, lend29=False, own=False, log=print) -> dict:
    """Diana's route. lend29=True: base built WITH the LEND29 source edits (mliston x0g8). own=True: our own data
    instead of her stored values -- m9 device = data/dziy155_m9dev.json (re-derived by tb39_m9dev.py from the emit with
    her three forms, --min-terms --order vdt; content-identical to her m9form.json, checked here), her 2x33 stored
    angles NOT used (base angles kept, dial angle shifted with its span) and all 33 rotations refitted by our minimax LP
    (passes/angle_lp.py). With lend29 or own the sha checks only report; correctness = official verifier."""
    from . import base_tb39
    check_vendor()
    out_kmb = Path(out_kmb).resolve()
    out_kmb.parent.mkdir(parents=True, exist_ok=True)
    work = Path(keep).resolve() if keep else out_kmb.parent / (out_kmb.stem + '_dziy155')
    work.mkdir(parents=True, exist_ok=True)
    tag = ('_lend29' if lend29 else '') + ('_own' if own else '')
    exact = not (lend29 or own)
    res = {'lend29': lend29, 'own': own}
    dev_path = OWN_M9DEV if own else P769 / 'm9form.json'
    if own:
        mine, hers = json.loads(OWN_M9DEV.read_text()), json.loads((P769 / 'm9form.json').read_text())
        res['m9dev_equals_diana'] = all(mine[k] == hers[k] for k in hers)
    base = work / f'base709{tag}.kmb'
    if not base.exists() or (exact and sha256(base) != SHA_BASE):
        P = dict(params or {})
        P.setdefault('name', 'tb39')
        P['m9dev'] = str(dev_path)
        P['proof'] = False
        if lend29:
            P['src_edits'] = list(P.get('src_edits') or []) + LEND29_EDITS
        r = base_tb39.build_tb39(base, keep=work / f'tb39{tag}', params=P)
        res['tb39'] = {k: r.get(k) for k in ('sha256', 'wires', 'emit')}
    res['base_sha256'] = sha256(base)
    if exact and res['base_sha256'] != SHA_BASE:
        raise RuntimeError(f'base {res["base_sha256"]} != 709c9452 (Diana 763/769 base)')
    header, ops = read_kmb(base)
    spec = json.loads((P769 / 'carry_offsets.json').read_text())
    assert spec['affine'] == {'features': [0, 1], 'constant': 1}
    ops, n = affine_carry(ops)
    assert n == 2, n
    sites = rotation_sites(ops)
    assert len(sites) == len(spec['fit_offsets']) == 33
    if not own:
        for i, off in zip(sites, spec['fit_offsets']):
            nm, w, b, c, ang = ops[i]
            ops[i] = (nm, w, b, c, (ang + Fraction(off, 1 << 63)) % 2)
    m769 = work / f'v769{tag}.kmb'
    write_kmb(header, ops, m769)
    res['sha_769'] = sha256(m769)
    if exact and res['sha_769'] != SHA_769:
        raise RuntimeError(f'769 step {res["sha_769"]} != 2b0906d4')
    rec = json.loads((P772 / 'dial_recipe.json').read_text())
    assert rec['source_sha256'] == SHA_769 and not rec.get('angle_edits')
    ops = span_patches(ops, rec['patches'], content_match=not exact, angle_free=own)
    fine = rotation_sites(ops)
    assert len(fine) == len(rec['fit_turn_units'])
    if own:
        from .passes import angle_lp
        lines = list(header) + [op_text(o) for o in ops]
        lines, rep = angle_lp.refit(lines, log=log)
        res['angle_lp'] = {k: v for k, v in rep.items() if k != 'deltas'}
        ops = [parse_line(t) for t in lines[len(header):]]
    else:
        for i, u in zip(fine, rec['fit_turn_units']):
            nm, w, b, c, _ = ops[i]
            new = Fraction(u, 1 << 63)
            assert z_class(new) == 'rotation'
            ops[i] = (nm, w, b, c, new)
    nq = write_kmb(header, ops, out_kmb, kmx=work / f'v772{tag}.kmx')
    assert nq == 39
    res['sha256'] = sha256(out_kmb)
    res['identical'] = res['sha256'] == SHA_772
    (work / f'dziy155{tag}_report.json').write_text(json.dumps(res, indent=1))
    if not exact:
        log(f'dziy155{tag}: {out_kmb} sha {res["sha256"][:8]} (own stack; verify with the official verifier)')
        return res
    if not res['identical']:
        raise RuntimeError(f'built {res["sha256"]}, expected b4ba2126')
    log(f'dziy155: {out_kmb} sha {res["sha256"][:8]} == Diana v155 b4ba2126')
    return res


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--keep')
    ap.add_argument('--lend29', action='store_true')
    ap.add_argument('--own', action='store_true')
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gen_invsqrt.base_dziy155 import build_dziy155 as _b
    print(json.dumps(_b(a.out, keep=a.keep, lend29=a.lend29, own=a.own), indent=1))
