"""xor_build: end-to-end Eq. 72 compliant dfthcsos part from a word table (own compiler, address-only).

Own code (2026-11-23).

    flock -w 7200 /tmp/claude-1000/heavy1.lock bash -c "ulimit -v 8388608; cd src && ../.venv/bin/python -m \
        gen_chem.xor_build TABLE_NPZ OUT [--extra DIR ...] [--base-pf PF] [--workers 8] [--seeds 0 1 2 3] [--verify]"

1. own loaders: loader_compile in address-only mode (no word bit is ever a control) with the row-76 'span'
   completion (free_cells.complete_row76), every (option, seed) of a fixed grid, in a process pool; per k the
   fewest Toffolis (ties: grid order, then seed order -> deterministic). Written to OUT/own/.
2. family: xor_family.assemble(TABLE_NPZ, OUT/pf/dfthcsos, [OUT/own, *extra]) -- per slot the cheapest loader
   that is z-linear (static proof) and loads delta_k (simulated); `--extra` may hold public PROVEN loaders
   (e.g. P32's angle_k_0, the only already compliant public loader). TABLE_NPZ is copied as submission.npz.
3. OUT/pf/invsqrt.kmb, dqi.kmb: symlinks into --base-pf (default build/sub/P32/pf).
4. --verify: tools/local_cv.py OUT/pf --tasks dfthcsos --chem-xor and tools/chem/angle_xor_check.py, logs in OUT.
Report: OUT/report.json (per slot pick, every grid result).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# (block sizes, relations per block size): loader_compile.DEFAULT_OPTIONS plus the neighbours that won on the
# P32 words in address-only mode (work log: build/gen/xor-own/NOTES.md).
GRID = (
    ((1,) * 15, None),
    ((3,) * 5, None),
    ((4, 4, 4, 3), {4: 11, 3: 0}),
    ((4, 4, 4, 3), {4: 12, 3: 0}),
    ((4, 4, 4, 3), {4: 13, 3: 0}),
    ((4, 4, 4, 3), {4: 14, 3: 0}),
    ((4, 4, 4, 3), {4: 12, 3: None}),
    ((4, 4, 4, 3), {4: 13, 3: None}),
    ((4, 4, 4, 3), {4: 15}),
    ((5, 5, 5), {5: 10}),
)


def _job(args):
    words_path, k, oi, seed = args
    sys.path.insert(0, str(ROOT / "src"))
    from gen_chem.loader_compile import LoaderCompiler
    words = np.load(words_path)["angle_words"]
    sizes, rel = GRID[oi]
    t0 = time.time()
    try:
        txt, st = LoaderCompiler(words, k, seed=seed, address_only=True, row76="span").compile(
            block_sizes=sizes, rel=rel)
    except AssertionError:
        return k, oi, seed, None, None, time.time() - t0
    return k, oi, seed, st["toffoli"], txt, time.time() - t0


def compile_own(words_path, out: Path, ks=range(15), seeds=(0,), workers=8, log=print):
    import kickmix as km
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(words_path), k, oi, s) for k in ks for oi in range(len(GRID)) for s in seeds]
    best = {}
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, oi, s, tof, txt, dt in ex.map(_job, jobs):
            results.append(dict(k=k, option=oi, seed=s, toffoli=tof, seconds=round(dt, 1)))
            if tof is None:
                continue
            key = (tof, oi, s)
            if k not in best or key < best[k][0]:
                best[k] = (key, txt)
    for k in ks:
        (tof, oi, s), txt = best[k]
        km.Circuit(txt).to_file(str(out / f"angle_k_{k}.kmb"), format="kmb")
        log(f"own k{k}: {tof} (option {oi} {GRID[oi]}, seed {s})")
    return {k: dict(toffoli=best[k][0][0], option=best[k][0][1], seed=best[k][0][2]) for k in ks}, results


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("out", type=Path)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--base-pf", type=Path, default=ROOT / "build" / "sub" / "P32" / "pf")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--reuse-own", action="store_true", help="skip step 1 (OUT/own exists)")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from gen_chem import xor_family
    a.out.mkdir(parents=True, exist_ok=True)
    rep = {"table": str(a.table), "grid": [list(map(str, g)) for g in GRID], "seeds": a.seeds}
    if not a.reuse_own:
        t0 = time.time()
        rep["own"], rep["grid_results"] = compile_own(a.table, a.out / "own", seeds=tuple(a.seeds),
                                                      workers=a.workers)
        rep["own_seconds"] = round(time.time() - t0)
    pf = a.out / "pf"
    fam = xor_family.assemble(a.table, pf / "dfthcsos", [a.out / "own", *a.extra])
    rep["family"] = fam
    for name in ("invsqrt.kmb", "dqi.kmb"):
        dst = pf / name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(os.path.relpath((a.base_pf / name).resolve(), pf), dst)
    if a.verify:
        py = str(ROOT / ".venv" / "bin" / "python")
        r1 = subprocess.run([py, str(ROOT / "tools" / "local_cv.py"), str(pf), "--tasks", "dfthcsos", "--chem-xor",
                             "--tag", f"xor_build:{a.out.name}"], capture_output=True, text=True)
        (a.out / "cv.log").write_text(r1.stdout + r1.stderr)
        r2 = subprocess.run([py, "-I", str(ROOT / "tools" / "chem" / "angle_xor_check.py"), str(pf / "dfthcsos")],
                            capture_output=True, text=True)
        (a.out / "angle_xor_check.log").write_text(r2.stdout + r2.stderr)
        rep["verify"] = {"local_cv_tail": r1.stdout.strip().splitlines()[-4:],
                         "angle_xor_check": r2.stdout.strip().splitlines()[-1:]}
        print("\n".join(rep["verify"]["local_cv_tail"] + rep["verify"]["angle_xor_check"]))
    (a.out / "report.json").write_text(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
