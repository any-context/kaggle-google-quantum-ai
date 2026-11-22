#!/usr/bin/env python3
"""Check that every ANGLE_k of a dfthcsos family is the XOR oracle of SCORING_README "What a submission must do".

    ANGLE_k : |a>|z> -> |a>|z XOR delta[k, a]>   for EVERY word-register value z,
    delta[0, a] = batch[0, a], delta[k, a] = batch[k, a] XOR batch[k-1, a].

The official verifier only feeds z = batch[k-1, a] (forward) and z = batch[k, a] (reverse), so a family can pass
it and still not be this oracle (forum 760938 found one). This tool is a local compliance metric:

1. word recovery with the official routine (`recover_words_from_circuits`, same seed rule as verify.py);
2. STATIC PROOF (exact, all 2^(J*brot) z at once): symbolic GF(2) run in which every qubit carries the linear
   z-part L (a bit mask over the J*brot input word bits). CX t ^= c moves L, X keeps it; CCX, CZ/Z (incl.
   conditioned), HMR must only touch qubits with L = 0. At the end the word bits must carry exactly their own
   input bit (L = e_i) and every other qubit L = 0. Then for each address and measurement record the output is
   z XOR g(a) with g independent of z, the phase and workspace do not depend on z, and the verifier's own pass
   (z = batch[k-1]) fixes g = delta. A circuit that uses the words non-linearly is reported NOT PROVEN (not
   necessarily wrong) and is judged by the probes;
3. PROBES (sampling): each circuit on all addresses with z = 0, z = all ones and `--random` random z, `--shots`
   shots each (independent HMR records), checking words == z XOR delta, clean workspace, unflipped phase,
   unchanged selection.

usage: .venv/bin/python -I tools/chem/angle_xor_check.py FAMILY_DIR [--random 4] [--shots 4] [--seed 1] [--json OUT]
exit 0 iff every circuit is PROVEN or all probes agree; 2 if a probe disagrees. Idea credit: forum topic 760938
(probe design); implementation and the static proof are ours.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "verifiers"))
import kickmix as km  # noqa: E402
from dfthcsos.scoreinfra.circuits import (read_circuit_family, recover_words_from_circuits,  # noqa: E402
                                          )

NUM_ANGLES = 75
NUM_ORB = 76


def static_proof(circuit: km.Circuit, layout) -> dict:
    """Symbolic z-linearity proof of one circuit. Returns {'proven': bool, 'reasons': {...}}."""
    n = circuit.num_qubits
    L = [0] * n
    word_ids = [q.id for reg in layout.words for q in reg]
    for i, q in enumerate(word_ids):
        L[q] = 1 << i
    bad = {}

    def flag(kind):
        bad[kind] = bad.get(kind, 0) + 1

    for line in str(circuit).splitlines():
        w = line.split()
        op = w[0]
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        qs = [int(t[1:]) for t in w[1:] if t.startswith("q")]
        if op == "CX":
            for c, t in zip(qs[0::2], qs[1::2]):
                L[t] ^= L[c]
        elif op == "X":
            pass
        elif op == "CCX":
            for c1, c2, t in zip(qs[0::3], qs[1::3], qs[2::3]):
                if L[c1] or L[c2]:
                    flag("CCX control depends on z")
        elif op in ("CZ", "Z"):
            if any(L[q] for q in qs):
                flag(f"{op} on a z-dependent qubit")
        elif op in ("HMR", "R", "M", "MR"):
            for q in qs:
                if L[q]:
                    flag(f"{op} of a z-dependent qubit")
                if op != "M":
                    L[q] = 0
        elif op == "SWAP":
            for a, b in zip(qs[0::2], qs[1::2]):
                L[a], L[b] = L[b], L[a]
        else:
            flag(f"unhandled op {op}")
    for i, q in enumerate(word_ids):
        if L[q] != 1 << i:
            flag("word bit does not end as z_i XOR f(a)")
    wset = set(word_ids)
    if any(L[q] for q in range(n) if q not in wset):
        flag("workspace/selection ends z-dependent")
    return {"proven": not bad, "reasons": bad}


def words_to_bits(values, nbits):
    return ((values[None, :] >> np.arange(nbits, dtype=np.int64)[:, None]) & 1).astype(bool)


def probe(circuit, layout, z, delta, shots, seed):
    n_vec = z.shape[0]
    J, brot = layout.batch_size, layout.brot
    sim = km.Simulator(batch_size=n_vec * shots, debug_print=False, seed=seed)
    sim.use_same_registers_as(circuit)
    addr = np.tile(np.arange(n_vec, dtype=np.int64), shots)
    sel_bits = words_to_bits(addr, len(layout.selection))
    sim.write_across_shots(layout.selection, sel_bits)
    zt = np.tile(z, (shots, 1))
    for j, reg in enumerate(layout.words):
        sim.write_across_shots(reg, words_to_bits(zt[:, j], brot))
    sim.do(circuit)
    place = np.int64(1) << np.arange(brot, dtype=np.int64)
    got = np.stack([place @ sim.read_across_shots(reg).astype(np.int64) for reg in layout.words], axis=1)
    want = np.tile(z ^ delta, (shots, 1))
    wrong = np.any(got != want, axis=1)
    public = layout.public_qubits
    work = [km.q(i) for i in range(circuit.num_qubits) if i not in public]
    dirty = np.any(sim.read_across_shots(km.array(work)), axis=0) if work else np.zeros(len(addr), bool)
    phase = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
    selch = np.any(sim.read_across_shots(layout.selection) != sel_bits, axis=0)
    bad_addr = (wrong | dirty | phase | selch).reshape(shots, n_vec).any(axis=0)
    return {"wrong": int(wrong.sum()), "dirty": int(dirty.sum()), "phase": int(phase.sum()),
            "selection": int(selch.sum()), "bad_addresses": int(bad_addr.sum())}


def check_family(family: Path, n_random=4, shots=4, seed=1, verbose=True) -> dict:
    circuits = read_circuit_family(family)
    npz = family / "submission.npz"
    R, B = np.load(npz)["W"].shape[:2]
    n_vec = NUM_ORB + R * B
    vseed = 12345  # HMR record seed; a correct family recovers the same words for any seed
    words, layout, tof = recover_words_from_circuits(circuits, num_vectors=n_vec, num_angles=NUM_ANGLES,
                                                     shots_per_address=4, seed=vseed)
    J, brot = layout.batch_size, layout.brot
    padded = np.zeros((n_vec, J * len(circuits)), dtype=np.int64)
    padded[:, :NUM_ANGLES] = words
    batch = [padded[:, k * J:(k + 1) * J] for k in range(len(circuits))]
    rng = np.random.default_rng(seed)
    out = {"family": str(family), "J": J, "brot": brot, "num_vectors": n_vec, "toffoli_per_pass_x2": tof,
           "circuits": []}
    n_bad = 0
    n_unproven = 0
    for k, c in enumerate(circuits):
        delta = batch[k] ^ batch[k - 1] if k else batch[0]
        st = static_proof(c, layout)
        rec = {"k": k, "static": st, "probes": {}}
        zs = [("zero", np.zeros_like(delta)), ("ones", np.full_like(delta, (1 << brot) - 1))]
        zs += [(f"rand{i}", rng.integers(0, 1 << brot, size=delta.shape, dtype=np.int64)) for i in range(n_random)]
        for name, z in zs:
            p = probe(c, layout, z, delta, shots, seed * 1000 + k * 17 + len(rec["probes"]))
            rec["probes"][name] = p
            n_bad += p["bad_addresses"]
        n_unproven += not st["proven"]
        if verbose:
            pb = sum(p["bad_addresses"] for p in rec["probes"].values())
            print(f"  ANGLE_{k:<2d} static {'PROVEN' if st['proven'] else 'NOT PROVEN ' + json.dumps(st['reasons'])}"
                  f"  probes bad-address-hits {pb}" + ("" if not pb else " " + json.dumps(rec["probes"])), flush=True)
        out["circuits"].append(rec)
    out["all_proven"] = n_unproven == 0
    out["probe_bad"] = n_bad
    out["verdict"] = ("PROVEN" if n_unproven == 0 and n_bad == 0 else
                      "VIOLATION" if n_bad else "PROBES_OK_NOT_PROVEN")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family", type=Path)
    ap.add_argument("--random", type=int, default=4)
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    print(f"{a.family}:")
    r = check_family(a.family, a.random, a.shots, a.seed)
    print(f"RESULT {r['verdict']}  (static proven {sum(c['static']['proven'] for c in r['circuits'])}/"
          f"{len(r['circuits'])}, probe bad-address hits {r['probe_bad']})")
    if a.json:
        a.json.write_text(json.dumps(r, indent=1))
    sys.exit(2 if r["probe_bad"] else 0)


if __name__ == "__main__":
    main()
