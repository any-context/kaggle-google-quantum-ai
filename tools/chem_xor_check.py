#!/usr/bin/env python3
"""Full-XOR (paper Eq. 72) check of a dfthcsos ANGLE_k family — a local extra report, NOT the score.

The official verifier (``verifiers/dfthcsos/scoreinfra/circuits.py``, ``recover_words_from_circuits``) runs
ANGLE_k only on the word-register values of its own chain: ``z = theta^[k-1]`` going forward and
``z = theta^[k]`` in reverse. The paper (Eq. 72) and ``SCORING_README.md`` define ANGLE_k as the XOR oracle

    ANGLE_k |a>|z> -> |a>|z XOR delta[k, a]>    for EVERY word value z,
    delta[0] = batch[0],  delta[k] = batch[k] XOR batch[k-1],

with the workspace returned to |0>, the selection unchanged and no phase left behind (forum topic 760938).
A loader that reads the previous batch's words (instead of only the address) passes the verifier but is
wrong off the chain. This tool measures that.

Method (deterministic: fixed seeds, no dependence on wall clock):
 1. The words are recovered with the verifier's own ``recover_words_from_circuits`` and its own seed
    ``initial_seed(submission_sha256(...), "")`` (the default-salt official run), so a family that the
    verifier rejects is reported as such and nothing else is run.
 2. Every ANGLE_k (k = 0 .. K-1) is run once more on every valid address a < N + R*B with these z probes:
      chain    z = batch[k-1] (forward) and z = batch[k] (reverse; expect batch[k-1]) — harness sanity
      zero     z = 0
      ones     z = all-ones in every word
      random   ``--random`` independent seeded random words per address
      onehot   every single bit of every word set alone (J * brot probes)
      sweep    every value 0 .. 2^brot - 1 of one word, the other words 0, on every address when that
               costs <= ``--sweep-shots`` shots per circuit, else on a seeded subset of addresses
    and each shot is checked for wrong word bits (popcount of got XOR (z XOR delta)), dirty workspace
    (any non-public qubit left at 1), a changed selection register, and a flipped phase. Measurement
    outcomes are seeded per (seed, k, chunk); every shot draws its own outcomes.

Usage:
    .venv/bin/python tools/chem_xor_check.py DFTHCSOS_DIR [DIR ...] [--json OUT] [--seed 7] [--random 16]
    exit code 0 = every family full-XOR correct on all probes, 1 = some probe failed, 2 = verifier rejected.

Passing is evidence, not a proof: 2^(J*brot) word inputs exist per address. Failing is a proof (a concrete
(k, a, z) counter-example is printed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERIFIERS = ROOT / "data" / "verifiers"
if str(VERIFIERS) not in sys.path:
    sys.path.insert(0, str(VERIFIERS))

import kickmix as km  # noqa: E402
from dfthcsos.scoreinfra.circuits import (  # noqa: E402  (official, unchanged)
    SHOTS_PER_ADDRESS,
    InvalidCircuits,
    initial_seed,
    read_circuit_family,
    recover_words_from_circuits,
    submission_sha256,
)

MAX_SHOTS_PER_RUN = 1 << 19  # chunk size of one simulator run


def _bits(values: np.ndarray, width: int) -> np.ndarray:
    """(width, shots) little-endian bool matrix of an int array (shots,)."""
    return ((values[None, :] >> np.arange(width, dtype=np.int64)[:, None]) & 1).astype(bool)


def _sub_seed(seed: int, *tags) -> int:
    h = hashlib.sha256(repr((seed,) + tags).encode()).digest()
    return int.from_bytes(h[:16], "little")


def family_inputs(family: Path):
    npz_path = family / "submission.npz"
    with np.load(npz_path, allow_pickle=False) as z:
        rank_r, bases_b = z["W"].shape[:2]  # w = params["W"] has shape (R, B, C) (verify.native_inputs)
        n_orb = int(z["U"].shape[-1])
        tree = np.array(z["tree_edges"]).astype(np.int64)
    return npz_path, n_orb, n_orb + int(rank_r) * int(bases_b), tree


def build_probes(k, batches, J, brot, n_vec, a_random, sweep_shots, rng):
    """List of (category, addresses[int64 S], z[int64 S,J], expected[int64 S,J])."""
    K = len(batches)
    delta = batches[0] if k == 0 else batches[k] ^ batches[k - 1]
    addr = np.arange(n_vec, dtype=np.int64)
    mask = (1 << brot) - 1
    probes = []

    def add(cat, a, z):
        probes.append((cat, a, z, z ^ delta[a]))

    prev = batches[k - 1] if k > 0 else np.zeros_like(batches[0])
    add("chain", addr, prev.copy())                     # forward: -> batch[k]
    add("chain", addr, batches[k].copy())               # reverse: -> batch[k-1]
    add("zero", addr, np.zeros((n_vec, J), np.int64))
    add("ones", addr, np.full((n_vec, J), mask, np.int64))
    for _ in range(a_random):
        add("random", addr, rng.integers(0, 1 << brot, size=(n_vec, J), dtype=np.int64))
    for j in range(J):
        for b in range(brot):
            z = np.zeros((n_vec, J), np.int64)
            z[:, j] = 1 << b
            add("onehot", addr, z)
    # sweep: every value of one word
    n_sweep = J * (1 << brot)
    if n_sweep * n_vec <= sweep_shots:
        sa = addr
    else:
        m = max(1, sweep_shots // n_sweep)
        sa = np.sort(rng.choice(n_vec, size=min(m, n_vec), replace=False)).astype(np.int64)
    vals = np.arange(1 << brot, dtype=np.int64)
    for j in range(J):
        a = np.repeat(sa, len(vals))
        z = np.zeros((len(a), J), np.int64)
        z[:, j] = np.tile(vals, len(sa))
        add("sweep", a, z)
    return probes, len(sa)


def run_shots(circuit, layout, work, addresses, z, sim_seed):
    """Simulate ``circuit`` on shots (address, z); return got words, dirty, sel_changed, phase."""
    S = len(addresses)
    J, brot = layout.batch_size, layout.brot
    sim = km.Simulator(batch_size=S, debug_print=False, seed=sim_seed)
    sim.use_same_registers_as(circuit)
    abits = _bits(addresses, len(layout.selection))
    sim.write_across_shots(layout.selection, abits)
    for j, reg in enumerate(layout.words):
        sim.write_across_shots(reg, _bits(z[:, j], brot))
    sim.do(circuit)
    place = np.int64(1) << np.arange(brot, dtype=np.int64)
    got = np.stack([place @ sim.read_across_shots(reg).astype(np.int64) for reg in layout.words], axis=1)
    sel_changed = np.any(sim.read_across_shots(layout.selection) != abits, axis=0)
    dirty = (np.any(sim.read_across_shots(km.array(work)), axis=0) if work else np.zeros(S, bool))
    phase = np.asarray(sim.read_phase_flipped_across_shots(), dtype=bool)
    return got, dirty, sel_changed, phase


def _popcount(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    c = np.zeros(x.shape, np.int64)
    while np.any(x):
        c += (x & np.uint64(1)).astype(np.int64)
        x >>= np.uint64(1)
    return c


def check_family(family: Path, seed: int = 7, a_random: int = 16, sweep_shots: int = 400_000,
                 verbose: bool = True) -> dict:
    t0 = time.time()
    family = Path(family)
    circuits = read_circuit_family(family)
    npz_path, n_orb, n_vec, tree = family_inputs(family)
    digest = submission_sha256(circuits, npz_path, tree)
    out = {"family": str(family), "num_circuits": len(circuits), "num_vectors": n_vec,
           "submission_sha256": digest, "seed": seed, "random_probes": a_random}
    try:
        words, layout, toffoli = recover_words_from_circuits(
            circuits, num_vectors=n_vec, num_angles=n_orb - 1,
            shots_per_address=SHOTS_PER_ADDRESS, seed=initial_seed(digest, ""))
    except InvalidCircuits as exc:
        out |= {"verdict": "VERIFIER_REJECT", "error": str(exc), "wall_s": round(time.time() - t0, 2)}
        return out
    J, brot, K = layout.batch_size, layout.brot, len(circuits)
    padded = np.zeros((n_vec, J * K), np.int64)
    padded[:, :n_orb - 1] = words
    batches = [padded[:, k * J:(k + 1) * J] for k in range(K)]
    public = layout.public_qubits
    out |= {"J": J, "brot": brot, "toffoli_per_pass": toffoli, "toffoli_fwd_rev_note": "official count, forward+reverse together"}
    rng = np.random.default_rng(seed)
    per_k, totals = [], {}
    for k, circ in enumerate(circuits):
        work = [km.q(i) for i in range(circ.num_qubits) if i not in public]
        probes, n_sweep_addr = build_probes(k, batches, J, brot, n_vec, a_random, sweep_shots, rng)
        cats = np.concatenate([[c] * len(a) for c, a, _, _ in probes])
        A = np.concatenate([p[1] for p in probes])
        Z = np.concatenate([p[2] for p in probes])
        E = np.concatenate([p[3] for p in probes])
        S = len(A)
        got = np.empty_like(Z)
        dirty = np.empty(S, bool); selc = np.empty(S, bool); phase = np.empty(S, bool)
        for c0 in range(0, S, MAX_SHOTS_PER_RUN):
            c1 = min(S, c0 + MAX_SHOTS_PER_RUN)
            g, d, s, p = run_shots(circ, layout, work, A[c0:c1], Z[c0:c1], _sub_seed(seed, k, c0))
            got[c0:c1], dirty[c0:c1], selc[c0:c1], phase[c0:c1] = g, d, s, p
        diff = got ^ E
        wrong = np.any(diff != 0, axis=1)
        wbits = _popcount(diff).sum(axis=1)
        bad = wrong | dirty | selc | phase
        row = {"k": k, "shots": int(S), "sweep_addresses": int(n_sweep_addr),
               "work_qubits": len(work), "bad_shots": int(bad.sum()),
               "wrong_word_shots": int(wrong.sum()), "wrong_bits": int(wbits.sum()),
               "dirty_shots": int(dirty.sum()), "selection_changed_shots": int(selc.sum()),
               "phase_shots": int(phase.sum()),
               "bad_addresses": int(len(np.unique(A[bad]))), "by_probe": {}}
        for c in dict.fromkeys(cats):
            m = cats == c
            row["by_probe"][c] = {"shots": int(m.sum()), "wrong": int(wrong[m].sum()),
                                  "wrong_bits": int(wbits[m].sum()), "dirty": int(dirty[m].sum()),
                                  "phase": int(phase[m].sum()), "sel": int(selc[m].sum())}
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            row["example"] = {"probe": str(cats[i]), "a": int(A[i]), "z": Z[i].tolist(),
                              "got": got[i].tolist(), "expected": E[i].tolist(),
                              "dirty": bool(dirty[i]), "phase": bool(phase[i])}
        for key in ("shots", "bad_shots", "wrong_word_shots", "wrong_bits", "dirty_shots",
                    "selection_changed_shots", "phase_shots"):
            totals[key] = totals.get(key, 0) + row[key]
        per_k.append(row)
        if verbose:
            bp = row["by_probe"]
            print(f"  ANGLE_{k:<2d} shots={S:8d} wrong={row['wrong_word_shots']:7d} bits={row['wrong_bits']:8d} "
                  f"dirty={row['dirty_shots']:6d} phase={row['phase_shots']:6d} sel={row['selection_changed_shots']} "
                  f"| chain={bp['chain']['wrong']} zero={bp['zero']['wrong']} ones={bp['ones']['wrong']} "
                  f"rand={bp['random']['wrong']} onehot={bp['onehot']['wrong']} sweep={bp['sweep']['wrong']}"
                  + (f"  e.g. {row['example']}" if bad.any() and row['wrong_word_shots'] else ""), flush=True)
    chain_bad = sum(r["by_probe"]["chain"]["wrong"] + r["by_probe"]["chain"]["dirty"]
                    + r["by_probe"]["chain"]["phase"] for r in per_k)
    out |= {"per_k": per_k, "totals": totals,
            "loaders_failing": [r["k"] for r in per_k if r["bad_shots"]],
            "chain_sanity_bad": int(chain_bad),
            "verdict": "FULL_XOR_OK" if totals["bad_shots"] == 0 else "FULL_XOR_FAIL",
            "wall_s": round(time.time() - t0, 2)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("families", nargs="+", type=Path, help="dfthcsos dirs (angle_k_*.kmb + submission.npz)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--random", type=int, default=16, help="random z probes per address")
    ap.add_argument("--sweep-shots", type=int, default=400_000, help="shot budget of the per-word sweep")
    ap.add_argument("--json", type=Path, default=None, help="write the full report here")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args()
    reports, rc = [], 0
    for fam in a.families:
        print(f"{fam}", flush=True)
        r = check_family(fam, seed=a.seed, a_random=a.random, sweep_shots=a.sweep_shots, verbose=not a.quiet)
        reports.append(r)
        if r["verdict"] == "VERIFIER_REJECT":
            rc = max(rc, 2)
            print(f"  VERIFIER_REJECT: {r['error']}")
            continue
        t = r["totals"]
        if r["verdict"] != "FULL_XOR_OK":
            rc = max(rc, 1)
        print(f"  {r['verdict']}: J={r['J']} brot={r['brot']} K={r['num_circuits']} T_fwd+rev={r['toffoli_per_pass']:.3f} "
              f"shots={t['shots']} bad={t['bad_shots']} wrong={t['wrong_word_shots']} bits={t['wrong_bits']} "
              f"dirty={t['dirty_shots']} phase={t['phase_shots']} loaders_failing={r['loaders_failing']} "
              f"chain_sanity_bad={r['chain_sanity_bad']} wall={r['wall_s']}s", flush=True)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(reports if len(reports) > 1 else reports[0], indent=1, default=str))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
