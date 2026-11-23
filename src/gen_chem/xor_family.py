"""xor_family: assemble an Eq. 72 compliant dfthcsos family, loader by loader.

Own code (2026-11-23). SCORING_README "What a submission must do": ANGLE_k maps |a>|z> -> |a>|z ^ delta[k, a]> for
EVERY z (delta[0] = batch[0], delta[k] = batch[k] ^ batch[k-1]); the official verifier only feeds the chain values.

A loader that is z-linear (static proof below) and loads delta_k at z = 0 is the XOR oracle for every z. Such
loaders do not depend on what the previous slot wrote, so ANY mix of compliant loaders for the same word table is
compliant: slot k simply takes the cheapest compliant candidate for delta_k (no chain DP needed, unlike
tools/chem/loader_mix_dp.py for chain loaders).

    (cd src && ../.venv/bin/python -m gen_chem.xor_family TARGET_NPZ OUT_DIR CAND_DIR [CAND_DIR ...] [--json R])

TARGET_NPZ: submission.npz with `angle_words` (the table; copied to OUT_DIR as is). CAND_DIR: directories with
angle_k_<k>.kmb (any subset of k). Each candidate is checked by
  1. `z_linear_proof`: symbolic GF(2) run, every qubit carries its z-part L (mask over the 35 word input bits);
     CX moves L, X keeps it, CCX controls / CZ / Z / HMR must see L = 0, at the end every word bit carries exactly
     its own input bit and every other qubit none (same rule as tools/chem/angle_xor_check.py, re-implemented);
  2. `loads_delta`: kickmix simulation at z = 0 on every address (`shots` HMR records each): words == delta_k,
     clean workspace, unchanged selection, unflipped phase.
The fewest static Toffolis (CCX/CCZ/CSWAP count; HMR-free loaders, so static = executed) wins each slot; ties keep
the first candidate directory. The output is then judged by the official verifier and BOTH compliance tools.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "data" / "verifiers") not in sys.path:
    sys.path.insert(0, str(ROOT / "data" / "verifiers"))
import kickmix as km  # noqa: E402

NSEL, J, BROT = 11, 5, 7
WORD0 = NSEL


def _ops(circuit):
    for line in str(circuit).splitlines():
        w = line.split()
        if not w or w[0] in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        yield w[0], [int(t[1:]) for t in w[1:] if t.startswith("q")]


def z_linear_proof(circuit) -> dict:
    n = circuit.num_qubits
    L = [0] * n
    words = list(range(WORD0, WORD0 + J * BROT))
    for i, q in enumerate(words):
        L[q] = 1 << i
    bad = {}

    def flag(kind):
        bad[kind] = bad.get(kind, 0) + 1

    for op, qs in _ops(circuit):
        if op == "CX":
            for c, t in zip(qs[0::2], qs[1::2]):
                L[t] ^= L[c]
        elif op == "X":
            pass
        elif op in ("CCX", "CCZ"):
            for c1, c2, t in zip(qs[0::3], qs[1::3], qs[2::3]):
                if L[c1] or L[c2] or (op == "CCZ" and L[t]):
                    flag(f"{op} on z")
        elif op in ("CZ", "Z"):
            if any(L[q] for q in qs):
                flag(f"{op} on z")
        elif op in ("HMR", "R", "MR", "M"):
            for q in qs:
                if L[q]:
                    flag(f"{op} on z")
                if op != "M":
                    L[q] = 0
        elif op == "SWAP":
            for a, b in zip(qs[0::2], qs[1::2]):
                L[a], L[b] = L[b], L[a]
        else:
            flag(f"op {op}")
    for i, q in enumerate(words):
        if L[q] != 1 << i:
            flag("word bit not z_i ^ f(a)")
    if any(L[q] for q in range(n) if not WORD0 <= q < WORD0 + J * BROT):
        flag("z left in workspace")
    return {"proven": not bad, "reasons": bad}


def delta_table(words: np.ndarray, k: int) -> np.ndarray:
    W = np.asarray(words, dtype=np.int64)
    B = W[:, J * k:J * k + J]
    return B ^ W[:, J * k - J:J * k] if k else B.copy()


def _bits(values, n):
    return ((np.asarray(values)[None, :] >> np.arange(n, dtype=np.int64)[:, None]) & 1).astype(bool)


def loads_delta(circuit, words: np.ndarray, k: int, shots: int = 4, seed: int = 1) -> dict:
    """simulate at z = 0 on every address; compare with delta_k."""
    W = np.asarray(words, dtype=np.int64)
    A = W.shape[0]
    want = delta_table(W, k)
    sim = km.Simulator(batch_size=A * shots, debug_print=False, seed=seed)
    sim.use_same_registers_as(circuit)
    sel = km.array([km.q(i) for i in range(NSEL)])
    wregs = [km.array([km.q(WORD0 + BROT * j + b) for b in range(BROT)]) for j in range(J)]
    addr = np.tile(np.arange(A, dtype=np.int64), shots)
    sel_bits = _bits(addr, NSEL)
    sim.write_across_shots(sel, sel_bits)
    sim.do(circuit)
    place = np.int64(1) << np.arange(BROT, dtype=np.int64)
    got = np.stack([place @ sim.read_across_shots(r).astype(np.int64) for r in wregs], axis=1)
    wrong = np.any(got != np.tile(want, (shots, 1)), axis=1)
    work = [km.q(i) for i in range(NSEL + J * BROT, circuit.num_qubits)]
    dirty = np.any(sim.read_across_shots(km.array(work)), axis=0) if work else np.zeros(len(addr), bool)
    phase = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
    selch = np.any(sim.read_across_shots(sel) != sel_bits, axis=0)
    return {"wrong": int(wrong.sum()), "dirty": int(dirty.sum()), "phase": int(phase.sum()),
            "selection": int(selch.sum()), "ok": not (wrong.any() or dirty.any() or phase.any() or selch.any())}


def toffolis(circuit) -> int:
    return int(circuit.operation_statistics().num_toffoli_like)


def check_loader(path: Path, words, k) -> dict:
    c = km.Circuit.from_file(str(path))
    rec = {"path": str(path), "k": k, "toffoli": toffolis(c), "qubits": c.num_qubits}
    rec["proof"] = z_linear_proof(c)
    rec["delta"] = loads_delta(c, words, k) if rec["proof"]["proven"] else None
    rec["compliant"] = bool(rec["proof"]["proven"] and rec["delta"]["ok"] and c.num_qubits <= 128)
    return rec


def assemble(target_npz, out_dir, cand_dirs, K: int = 15, log=print) -> dict:
    words = np.load(target_npz)["angle_words"].astype(np.int64)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {"target": str(target_npz), "slots": {}}
    total = 0
    for k in range(K):
        best = None
        cands = []
        for d in cand_dirs:
            p = Path(d) / f"angle_k_{k}.kmb"
            if not p.is_file():
                continue
            r = check_loader(p, words, k)
            cands.append({kk: r[kk] for kk in ("path", "toffoli", "qubits", "compliant")})
            if r["compliant"] and (best is None or r["toffoli"] < best["toffoli"]):
                best = r
        if best is None:
            raise SystemExit(f"slot {k}: no compliant candidate among {[c['path'] for c in cands]}")
        shutil.copyfile(best["path"], out / f"angle_k_{k}.kmb")
        total += best["toffoli"]
        report["slots"][k] = {"pick": best["path"], "toffoli": best["toffoli"], "candidates": cands}
        log(f"k{k}: {best['toffoli']} from {best['path']}  (" +
            ", ".join(f"{Path(c['path']).parent.name}:{c['toffoli']}{'' if c['compliant'] else 'x'}" for c in cands)
            + ")")
    shutil.copyfile(target_npz, out / "submission.npz")
    report["toffoli_per_pass"] = total
    log(f"total {total}/pass")
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="per-slot cheapest Eq. 72 compliant family")
    ap.add_argument("target_npz")
    ap.add_argument("out")
    ap.add_argument("cands", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    rep = assemble(a.target_npz, a.out, a.cands)
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
