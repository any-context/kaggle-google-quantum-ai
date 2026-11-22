#!/usr/bin/env python3
"""Cheapest per-slot mix of dfthcsos loader families that still loads a target word table (dead-word DP).

    .venv/bin/python -I tools/chem/loader_mix_dp.py TARGET_NPZ OUT_DIR FAMILY_DIR [FAMILY_DIR ...]

For every family (a directory with angle_k_*.kmb / .kmx) the words are recovered with the official
`recover_words_from_circuits` and the static Toffoli-like count of each loader is read.  Loader k of family f
may be used at slot k when
  * its output batch equals the target table's batch k on every LIVE cell (`--dead` marks cells whose value
    the metric ignores; default: none, i.e. exact equality), and
  * the loaders are chain-dependent (public families read z = batch[k-1], see angle_xor_check.py), so its
    input batch k-1 (the batch family f itself loads at k-1) must equal the batch the chosen slot k-1
    loader writes, cell for cell (dead cells included).
A DP over slots (state = the exact batch written at slot k) minimises the summed static count.  The mix is
written to OUT_DIR (binary kmb copies + the target npz) and run once through the official word recovery; the
words it loads must equal the target words on live cells.  Then price it with tools/local_cv.py.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "verifiers"))
from dfthcsos.scoreinfra.circuits import read_circuit_family, recover_words_from_circuits  # noqa: E402

NUM_ANGLES = 75


def family_info(d: Path, nv: int):
    c = read_circuit_family(d)
    w, lay, tof = recover_words_from_circuits(c, num_vectors=nv, num_angles=NUM_ANGLES, shots_per_address=2, seed=7)
    J = lay.batch_size
    pad = np.zeros((nv, J * len(c)), np.int64)
    pad[:, :NUM_ANGLES] = w
    return dict(dir=d, circuits=c, J=J, batches=[pad[:, k * J:(k + 1) * J] for k in range(len(c))],
                ccx=[int(x.operation_statistics().num_toffoli_like) for x in c])


def main():
    target, out, fams = Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
    T = np.load(target)
    R, B = T["W"].shape[:2]
    nv = 76 + R * B
    tw = np.asarray(T["angle_words"], np.int64)
    infos = []
    for d in fams:
        try:
            infos.append(family_info(d, nv))
        except Exception as e:  # noqa: BLE001
            print("skip", d, str(e)[:120])
    J = infos[0]["J"]
    K = len(infos[0]["batches"])
    pad = np.zeros((nv, J * K), np.int64)
    pad[:, :NUM_ANGLES] = tw
    tb = [pad[:, k * J:(k + 1) * J] for k in range(K)]
    # DP: best[k] = {key(batch written at k): (cost, choice list)}
    best = {None: (0, [])}
    for k in range(K):
        nxt = {}
        for f, inf in enumerate(infos):
            if inf["J"] != J or not np.array_equal(inf["batches"][k], tb[k]):
                continue
            want_in = inf["batches"][k - 1].tobytes() if k else None
            if want_in not in best:
                continue
            c0, ch = best[want_in]
            key = inf["batches"][k].tobytes()
            cost = c0 + inf["ccx"][k]
            if key not in nxt or cost < nxt[key][0]:
                nxt[key] = (cost, ch + [f])
        if not nxt:
            print(f"slot {k}: no family loads the target batch with a compatible input")
            sys.exit(1)
        best = nxt
    cost, choice = min(best.values(), key=lambda t: t[0])
    print("per-slot choice:")
    for k, f in enumerate(choice):
        alts = sorted({inf["ccx"][k] for inf in infos if np.array_equal(inf["batches"][k], tb[k])})
        print(f"  k{k:<2d} {infos[f]['ccx'][k]:4d}  {infos[f]['dir']}  (counts that load this batch: {alts})")
    print(f"mixed static Toffoli per pass {cost}; single families:",
          sorted((sum(i["ccx"]), str(i["dir"])) for i in infos if all(np.array_equal(i["batches"][k], tb[k])
                                                                     for k in range(K)))[:3])
    out.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(choice):
        src = infos[f]["dir"] / f"angle_k_{k}.kmb"
        if src.exists():
            shutil.copyfile(src, out / f"angle_k_{k}.kmb")
        else:
            infos[f]["circuits"][k].to_file(str(out / f"angle_k_{k}.kmb"), format="kmb")
    shutil.copyfile(target, out / "submission.npz")
    w, _, tof = recover_words_from_circuits(read_circuit_family(out), num_vectors=nv, num_angles=NUM_ANGLES,
                                            shots_per_address=4, seed=11)
    assert np.array_equal(w, tw), "mixed family does not load the target words"
    print(f"mixed family OK: loads the target words, Toffoli/pass (verifier count, fwd+rev) {tof}")


if __name__ == "__main__":
    main()
