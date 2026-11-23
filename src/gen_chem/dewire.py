"""dewire: turn a chain-dependent ANGLE_k loader into an Eq. 72 XOR oracle (address-only, every z).

Own code (2026-11-23). Background (build/gen/xor-dziy/NOTES.md): every competitive 7-bit loader family (maoxin123
3,357 T/pass in P32, ThemBones / dziy 3,493, our loader_compile 3,709) reads the input words only through the five
"wires" W_j = z_{j,5} XOR z_{j,6}. On the verifier's chain W_j is a fixed low-address function m_j(l) (the set's
bit5 xor bit6 helpers are the same in every batch), so the wire qubit serves as a free cached low monomial. Off the
chain it is not, and the loader is not the XOR oracle |a>|z> -> |a>|z XOR delta[k,a]> of SCORING_README.

This module
  1. decompiles a loader symbolically: every qubit = GF(2) form over atoms (const, the 11 selection bits, one
     atom per distinct nonlinear AND) plus its linear z-part; every CCX defines AND(f1, f2) of its control forms,
     with the z-part of a control replaced by the chain value of the wires (an address-only form, new AND atoms
     for the low monomials m_j). Duplicate ANDs (same truth table on the 1219 addresses) and ANDs already in the
     linear span of the atoms so far are merged (they cost nothing). Result: a Plan = AND atoms (forms of
     earlier atoms) + 35 output forms R_o with word_o(final) = z_o XOR R_o(a), checked exactly against delta[k];
  2. re-emits the plan as a fresh address-only circuit: atoms that only feed outputs ("leaves") are computed
     straight into their word fan-out; atoms that feed other ANDs ("caches", grouped into one qubit when nothing
     reads the members apart) live on workspace qubits between their definition and their measured uncompute
     (HMR + CZ of the two control forms, carriers built in place by CX and undone), in the source's AND order.
     No recomputation: a plan whose caches exceed the 82 workspace qubits (128 - 11 - 35) raises.
The emitted circuit touches the word qubits only as CX/CCX targets with z-free controls, so
tools/chem/angle_xor_check.py proves it (static GF(2) z-linearity) and the official verifier's chain fixes
g = delta.

    cd src
    ../.venv/bin/python -m gen_chem.dewire dewire FAMILY_DIR OUT_DIR [--words NPZ] [--ks 0-14]
    ../.venv/bin/python -m gen_chem.dewire k0table NPZ K OUT.npz      # batch 0 := delta[k] (k0 route on delta[k])
    ../.venv/bin/python -m gen_chem.dewire family OUT --npz NPZ SPEC... # assemble a compliant family slot by slot
SPEC: K:DIR:copy (binary copy of an already z-free loader), K:DIR (dewire DIR/angle_k_K.kmb on the NPZ words),
K:FILE:dewire0:TABLE (a loader-0 circuit built for batch 0 = delta[K] of TABLE, i.e. the k0 route run on
`k0table`'s output; checked against the NPZ words).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NSEL, BROT, J = 11, 7, 5
NOUT = BROT * J
NA = 1219
QCAP = 128
FULL = (1 << NA) - 1


def _kickmix():
    p = str(ROOT / "data" / "kickmix")
    if p not in sys.path:
        sys.path.insert(0, p)
    import kickmix as km  # noqa: E402
    return km


# ------------------------------------------------------------------------------------------- truth tables
def _bits_tt(col: np.ndarray) -> int:
    """(NA,) 0/1 array -> int with bit a = col[a]."""
    b = np.packbits(col.astype(np.uint8)[::-1])
    return int.from_bytes(b.tobytes(), "big") >> (len(b) * 8 - NA)


def batch_tts(words: np.ndarray, k: int) -> list:
    """35 truth tables (word j bit b at 7j+b) of batch k; batch -1 = 0."""
    if k < 0:
        return [0] * NOUT
    B = words[:, J * k:J * k + J].astype(np.int64)
    return [_bits_tt((B[:, j] >> b) & 1) for j in range(J) for b in range(BROT)]


def sel_tts() -> list:
    a = np.arange(NA)
    return [_bits_tt((a >> i) & 1) for i in range(NSEL)]


def parity(x: int) -> int:
    return bin(x).count("1") & 1


# ------------------------------------------------------------------------------------------- plan
@dataclass
class Plan:
    k: int
    tts: list                     # atom id -> truth table (atom 0 = const 1, 1..11 = selection bits)
    defs: dict                    # atom id -> (f1, f2) forms (bit masks over atom ids) for AND atoms
    outputs: list                 # 35 forms R_o
    stats: dict = field(default_factory=dict)

    def tt(self, form: int) -> int:
        v = 0
        i = 0
        while form:
            if form & 1:
                v ^= self.tts[i]
            form >>= 1
            i += 1
        return v


class _Span:
    """incremental GF(2) span of truth tables with the atom combination of every row (pivot = top bit)."""

    def __init__(self):
        self.rows = {}

    def reduce(self, v: int):
        comb = 0
        while v:
            p = v.bit_length() - 1
            r = self.rows.get(p)
            if r is None:
                return v, comb
            v ^= r[0]
            comb ^= r[1]
        return 0, comb

    def add(self, v: int, form: int):
        r, comb = self.reduce(v)
        if r:
            self.rows[r.bit_length() - 1] = (r, comb ^ form)
            return True
        return False


def decompile(circuit, words: np.ndarray, k: int, merge_span: bool = True) -> Plan:
    """symbolic GF(2) run of one loader (see module doc). Raises if a control or an output uses z outside the
    wire span, or if the plan does not reproduce delta[k] exactly."""
    zt = batch_tts(words, k - 1)                     # chain value of the input words
    target = [x ^ y for x, y in zip(batch_tts(words, k), zt)]
    tts = [FULL] + sel_tts()
    defs = {}
    span = _Span()
    for i, t in enumerate(tts):
        span.add(t, 1 << i)
    by_tt = {}

    def form_tt(f):
        v = 0
        i = 0
        while f:
            if f & 1:
                v ^= tts[i]
            f >>= 1
            i += 1
        return v

    def express_or_new(tt, f1, f2):
        r, comb = span.reduce(tt)
        if r == 0 and merge_span:
            return comb
        if tt in by_tt:
            return 1 << by_tt[tt]
        aid = len(tts)
        tts.append(tt)
        defs[aid] = (f1, f2)
        by_tt[tt] = aid
        span.add(tt, 1 << aid)
        return 1 << aid

    # z-part -> address form for z masks in the span the chain makes address-only (checked per use)
    zsub_cache = {}

    def zsub(L):
        """address-only form equal to L.z on the chain, built from low/any atoms by ANF over the selection."""
        if L == 0:
            return 0
        if L in zsub_cache:
            return zsub_cache[L]
        v = 0
        for i in range(NOUT):
            if L >> i & 1:
                v ^= zt[i]
        r, comb = span.reduce(v)
        if r == 0:
            zsub_cache[L] = comb
            return comb
        # must be a function of the 4 low bits (the wires); build its ANF from AND atoms
        a = np.arange(NA)
        vals = np.array([(v >> x) & 1 for x in range(NA)], np.uint8)
        lo = a & 15
        tab = np.zeros(16, np.uint8)
        tab[lo[:16]] = vals[:16]
        if not np.array_equal(tab[lo], vals):
            raise ValueError(f"k{k}: z mask {L:#x} is not an address-only low function on the chain")
        anf = list(tab)
        for b in range(4):
            for x in range(16):
                if x >> b & 1:
                    anf[x] ^= anf[x ^ (1 << b)]
        form = 0
        mono_form = {0: 1, 1: 1 << 1, 2: 1 << 2, 4: 1 << 3, 8: 1 << 4}
        for m in sorted(range(16), key=lambda m: (bin(m).count("1"), m)):
            if m not in mono_form:
                hb = 1 << (m.bit_length() - 1)
                f1, f2 = mono_form[m ^ hb], mono_form[hb]
                mono_form[m] = express_or_new(form_tt(f1) & form_tt(f2), f1, f2)
            if anf[m]:
                form ^= mono_form[m]
        assert form_tt(form) == v
        zsub_cache[L] = form
        return form

    km = _kickmix()
    nq = circuit.num_qubits
    F = [0] * nq
    Z = [0] * nq
    for i in range(NSEL):
        F[i] = 1 << (i + 1)
    for o in range(NOUT):
        Z[NSEL + o] = 1 << o
    nccx = 0
    for line in str(circuit).splitlines():
        w = line.split()
        op = w[0]
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        if "if" in w:
            if op not in ("Z", "CZ"):
                raise ValueError(f"k{k}: conditioned {op} not supported")
            continue
        qs = [int(t[1:]) for t in w[1:] if t.startswith("q")]
        if op == "CX":
            for c, t in zip(qs[0::2], qs[1::2]):
                F[t] ^= F[c]
                Z[t] ^= Z[c]
        elif op == "X":
            for t in qs:
                F[t] ^= 1
        elif op == "CCX":
            for a, b, t in zip(qs[0::3], qs[1::3], qs[2::3]):
                nccx += 1
                f1 = F[a] ^ zsub(Z[a])
                f2 = F[b] ^ zsub(Z[b])
                F[t] ^= express_or_new(form_tt(f1) & form_tt(f2), f1, f2)
        elif op in ("HMR", "R", "MR"):
            for q in qs:
                F[q] = 0
                Z[q] = 0
        elif op in ("Z", "CZ"):
            pass
        else:
            raise ValueError(f"k{k}: op {op} not supported")
    for q in range(NSEL):
        assert F[q] == 1 << (q + 1) and Z[q] == 0, f"k{k}: selection qubit {q} changed"
    for q in range(NSEL + NOUT, nq):
        assert F[q] == 0 and Z[q] == 0, f"k{k}: workspace qubit {q} not clean"
    outs = []
    for o in range(NOUT):
        q = NSEL + o
        r = Z[q] ^ (1 << o)
        outs.append(F[q] ^ zsub(r))
    plan = Plan(k, tts, defs, outs)
    for o in range(NOUT):
        if plan.tt(outs[o]) != target[o]:
            raise AssertionError(f"k{k}: decompiled output {o} != delta")
    plan.stats = dict(k=k, src_toffoli=nccx, src_qubits=nq)
    prune(plan)
    return plan


def prune(plan: Plan):
    """keep the AND atoms the outputs need (transitively)."""
    need = set()
    stack = [i for f in plan.outputs for i in _ids(f) if i in plan.defs]
    while stack:
        i = stack.pop()
        if i in need:
            continue
        need.add(i)
        f1, f2 = plan.defs[i]
        stack.extend(j for j in _ids(f1 | f2) if j in plan.defs)
    plan.defs = {i: d for i, d in plan.defs.items() if i in need}
    users = {i: set() for i in plan.defs}
    for i, (f1, f2) in plan.defs.items():
        for j in _ids(f1 | f2):
            if j in users:
                users[j].add(i)
    plan.users = users
    plan.stats.update(ands=len(plan.defs), caches=sum(1 for u in users.values() if u),
                      leaves=sum(1 for u in users.values() if not u))


def _ids(form: int):
    i = 0
    while form:
        if form & 1:
            yield i
        form >>= 1
        i += 1


# ------------------------------------------------------------------------------------------- emission
class _Out:
    def __init__(self):
        self.lines = []
        self.ntof = 0
        self.maxq = NSEL + NOUT

    def cx(self, c, t):
        self.lines.append(f"CX q{c} q{t}")

    def x(self, t):
        self.lines.append(f"X q{t}")

    def ccx(self, a, b, t):
        self.lines.append(f"CCX q{a} q{b} q{t}")
        self.ntof += 1
        self.maxq = max(self.maxq, t + 1)

    def text(self, nq) -> str:
        head = [f"APPEND_TO_REGISTER q{i} r0" for i in range(NSEL)] + ['REGISTER r0 "selection"']
        for j in range(J):
            head += [f"APPEND_TO_REGISTER q{NSEL + BROT * j + b} r{j + 1}" for b in range(BROT)]
            head.append(f'REGISTER r{j + 1} "word_{j}"')
        # make every workspace qubit exist (the verifier counts circuit.num_qubits)
        return "\n".join(head + self.lines) + "\n"


def _split(f1: int, f2: int):
    """rewrite (f1, f2) -> (g1, g2) with g1 g2 = f1 f2 and atom sets A1 \\ A2, A2 \\ A1 both non-empty."""
    A1, A2 = f1 & ~1, f2 & ~1
    if A1 & ~A2 == 0:                      # A1 subset of A2: f1 f2 = f1 (f1 + f2 + 1)
        f2 = f1 ^ f2 ^ 1
    elif A2 & ~A1 == 0:
        f1 = f1 ^ f2 ^ 1
    A1, A2 = f1 & ~1, f2 & ~1
    assert A1 & ~A2 and A2 & ~A1, (f1, f2)
    return f1, f2


def _units(plan: Plan):
    """group cache atoms with identical usage (same user forms, same outputs) onto one qubit: a qubit may hold a
    sum of ANDs when nothing ever reads the members separately (maoxin's rank-2/3 mixed caches)."""
    sig = {}
    for u, (f1, f2) in plan.defs.items():
        for side, f in ((1, f1), (2, f2)):
            for i in _ids(f):
                if i in plan.defs:
                    sig.setdefault(i, []).append((u, side))
    for o, f in enumerate(plan.outputs):
        for i in _ids(f):
            if i in plan.defs:
                sig.setdefault(i, []).append(("o", o))
    groups = {}
    for i in sorted(plan.defs):
        if plan.users[i]:
            groups.setdefault(tuple(sig[i]), []).append(i)
    unit_of = {}
    for g in groups.values():
        for i in g:
            unit_of[i] = g[0]
    return unit_of


def emit(plan: Plan, qcap: int = QCAP, group: bool = True):
    """address-only circuit text for the plan. Caches (grouped into units, see _units) live on workspace qubits
    from their first definition until every user is done, released in reverse dependency order by measured
    uncompute; leaves go straight into the words."""
    out = _Out()
    defs, users = plan.defs, plan.users
    ids = sorted(defs)
    unit_of = _units(plan) if group else {i: i for i in ids if users[i]}
    members = {}
    for i, u in unit_of.items():
        members.setdefault(u, []).append(i)
    in_out = {}
    for o, f in enumerate(plan.outputs):
        for i in _ids(f):
            in_out.setdefault(i, []).append(o)
    qof = {i + 1: i for i in range(NSEL)}  # selection atoms
    free = list(range(qcap - 1, NSEL + NOUT - 1, -1))
    live = set()
    peak = 0

    def uform(f):
        """atom form -> unit form (every unit all-or-none)."""
        g = f & 1
        seen = {}
        for i in _ids(f & ~1):
            if i <= NSEL:
                g |= 1 << i
            else:
                u = unit_of[i]
                seen[u] = seen.get(u, 0) + 1
        for u, n in seen.items():
            assert n == len(members[u]), (plan.k, u, n)
            g |= 1 << u
        return g

    def build(f, carrier):
        for i in _ids(f & ~1):
            if qof[i] != carrier:
                out.cx(qof[i], carrier)
        if f & 1:
            out.x(carrier)

    def with_controls(f1, f2, body):
        g1, g2 = _split(uform(f1), uform(f2))
        c1 = qof[next(i for i in _ids(g1 & ~1) if not (g2 >> i & 1))]
        c2 = qof[next(i for i in _ids(g2 & ~1) if not (g1 >> i & 1))]
        build(g1, c1)
        build(g2, c2)
        body(c1, c2)
        build(g2, c2)
        build(g1, c1)

    # pending: unit -> set of user atoms not yet finished (leaf computed / cache unit released)
    pending = {u: set() for u in members}
    for i in ids:
        f1, f2 = defs[i]
        for j in _ids(f1 | f2):
            if j in unit_of:
                pending[unit_of[j]].add(i)
    remaining = {u: len(m) for u, m in members.items()}

    def finish(i):
        f1, f2 = defs[i]
        for j in _ids(f1 | f2):
            if j in unit_of:
                pending[unit_of[j]].discard(i)

    def try_release():
        changed = True
        while changed:
            changed = False
            for u in sorted(live, reverse=True):
                if pending[u] or remaining[u]:
                    continue
                q = qof[u]
                out.lines.append(f"HMR q{q} b0")
                for i in members[u]:
                    f1, f2 = defs[i]
                    with_controls(f1, f2, lambda a, b: out.lines.append(f"CZ q{a} q{b} if b0"))
                live.discard(u)
                del qof[u]
                free.append(q)
                for i in members[u]:
                    finish(i)
                changed = True

    for i in ids:
        f1, f2 = defs[i]
        if i in unit_of:
            u = unit_of[i]
            if u not in qof:
                if not free:
                    raise RuntimeError(f"k{plan.k}: qubit cap {qcap} exceeded at atom {i} (live {len(live)})")
                qof[u] = free.pop()
                live.add(u)
                peak = max(peak, len(live))
            q = qof[u]
            with_controls(f1, f2, lambda a, b: out.ccx(a, b, q))
            remaining[u] -= 1
            if remaining[u] == 0:
                for o in in_out.get(i, []):     # same outputs for every member
                    out.cx(q, NSEL + o)
        else:
            os_ = in_out[i]
            t = NSEL + os_[0]
            for o in os_[1:]:
                out.cx(t, NSEL + o)
            with_controls(f1, f2, lambda a, b: out.ccx(a, b, t))
            for o in os_[1:]:
                out.cx(t, NSEL + o)
            finish(i)
        try_release()
    assert not live, live
    for o, f in enumerate(plan.outputs):
        for j in _ids(f):
            if j == 0:
                out.x(NSEL + o)
            elif j <= NSEL:
                out.cx(j - 1, NSEL + o)
    nq = max(out.maxq, NSEL + NOUT)
    plan.stats.update(toffoli=out.ntof, qubits=nq, peak_caches=peak, units=len(members))
    return out.text(nq), nq


def dewire_loader(circuit, words, k, qcap=QCAP):
    plan = decompile(circuit, words, k)
    text, nq = emit(plan, qcap)
    return text, plan


def k0table(npz: Path, k: int, out: Path):
    """a copy of NPZ whose batch 0 is delta[k] (for the generator's k0 route: z = 0 in, delta[k] out)."""
    z = dict(np.load(npz))
    W = z["angle_words"].astype(np.int64)
    w = W.copy()
    w[:, 0:J] = W[:, J * k:J * k + J] ^ W[:, J * k - J:J * k]
    z["angle_words"] = w.astype(z["angle_words"].dtype)
    np.savez(out, **z)


def build_family(out: Path, npz: Path, specs, pf: Path | None = None) -> dict:
    """assemble OUT/dfthcsos (15 loaders + NPZ copy) from slot specs (module doc); returns the per-slot report."""
    import json
    import shutil
    km = _kickmix()
    words = np.load(npz)["angle_words"]
    d = out / "dfthcsos"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(npz, d / "submission.npz")
    if pf is not None:
        for f in ("invsqrt.kmb", "dqi.kmb"):
            p = out / f
            if not p.exists():
                p.symlink_to((pf / f).resolve())
    rep, tot = {}, 0
    for s in specs:
        parts = s.split(":")
        k, src = int(parts[0]), Path(parts[1])
        mode = parts[2] if len(parts) > 2 else "dewire"
        if mode == "copy":
            shutil.copyfile(src / f"angle_k_{k}.kmb", d / f"angle_k_{k}.kmb")
            c = km.Circuit.from_file(str(d / f"angle_k_{k}.kmb"))
            info = dict(toffoli=c.operation_statistics().num_toffoli_like, qubits=c.num_qubits)
        else:
            if mode == "dewire0":
                w0 = np.load(parts[3])["angle_words"]
                assert (w0[:, :J] == (words[:, J * k:J * k + J] ^ words[:, J * k - J:J * k])).all(), \
                    f"slot {k}: table batch 0 != delta[{k}] of {npz}"
                text, plan = dewire_loader(km.Circuit.from_file(str(src)), w0, 0)
            else:
                text, plan = dewire_loader(km.Circuit.from_file(str(src / f"angle_k_{k}.kmb")), words, k)
            circ = km.Circuit(text)
            circ.to_file(str(d / f"angle_k_{k}.kmb"), format="kmb")
            info = dict(plan.stats, toffoli=circ.operation_statistics().num_toffoli_like, qubits=circ.num_qubits)
        rep[k] = dict(info, src=str(src), mode=mode)
        tot += rep[k]["toffoli"]
    assert sorted(rep) == list(range(15)), sorted(rep)
    res = dict(per=rep, total=tot)
    (out / "family.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("dewire")
    a1.add_argument("family", type=Path)
    a1.add_argument("out", type=Path)
    a1.add_argument("--words", type=Path, default=None, help="npz with angle_words (default FAMILY/submission.npz)")
    a1.add_argument("--ks", default="0-14")
    a2 = sub.add_parser("k0table")
    a2.add_argument("npz", type=Path)
    a2.add_argument("k", type=int)
    a2.add_argument("out", type=Path)
    a3 = sub.add_parser("family")
    a3.add_argument("out", type=Path)
    a3.add_argument("--npz", type=Path, required=True)
    a3.add_argument("--pf", type=Path, default=None, help="portfolio whose invsqrt.kmb / dqi.kmb are linked")
    a3.add_argument("specs", nargs="+")
    a = ap.parse_args()
    if a.cmd == "k0table":
        k0table(a.npz, a.k, a.out)
        return
    if a.cmd == "family":
        res = build_family(a.out, a.npz, a.specs, a.pf)
        for k in range(15):
            r = res["per"][k]
            print(k, r["mode"], r["toffoli"], r["qubits"], r["src"])
        print("total /pass", res["total"])
        return
    km = _kickmix()
    words = np.load(a.words or a.family / "submission.npz")["angle_words"]
    lo, hi = (int(x) for x in a.ks.split("-")) if "-" in a.ks else (int(a.ks), int(a.ks))
    a.out.mkdir(parents=True, exist_ok=True)
    for k in range(lo, hi + 1):
        c = km.Circuit.from_file(str(a.family / f"angle_k_{k}.kmb"))
        try:
            text, plan = dewire_loader(c, words, k)
        except RuntimeError as e:
            print(f"k{k}: {e}")
            continue
        km.Circuit(text).to_file(str(a.out / f"angle_k_{k}.kmb"), format="kmb")
        print(plan.stats)


if __name__ == "__main__":
    main()
