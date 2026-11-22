#!/usr/bin/env python3
"""gen_chem: build the dfthcsos part (15 ANGLE_k loaders + submission.npz) from pinned public inputs.

    .venv/bin/python -m src.gen_chem.build --target p30 --out build/gen/gen-chem/out [--no-verify]
    (or .venv/bin/python src/gen_chem/build.py ...)

Steps (see README.md):
  1. inputs: check build/gen/vendor/gen_chem_inputs/MANIFEST.sha256 (ThemBones milestone set / generators
     and the almondlabs notebook, both Apache-2.0).
  2. loaders: angle_k_k.kmb written by kickmix's kmb writer from the ThemBones .kmx (12 loaders), and the
     3 almondlabs replaced loaders (k5, k6, k7) decoded from the notebook's base85 data (json + ast only,
     the notebook is never executed). [Compiling the loaders from the words is OPEN: see README.]
  3. words: recovered from the 15 loaders by the official verifier's simulator (recover_words_from_circuits).
  4. weights: OUR computation. Start = ThemBones set W/H2_I (published input); alternate
     augmented-Lagrangian L-BFGS-B refit (fit.refit) and the exact Givens L1 column gauge (fit.givens_sweep)
     under the gates error_1, error_2 <= 0.02 and E_gap > floor, until lambda_eff <= target or the schedule ends.
  5. submission.npz: U = decoded two-body vectors (computed), W / H2_I = step 4, H1_I / Hsym_lower = the
     verifier's packaged fixed shifts, tree_edges = ThemBones input, angle_words = step 3; deterministic zip.
  6. official verifier: tools/local_cv.py <portfolio> --tasks dfthcsos (invsqrt / dqi symlinked from P30).
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "verifiers"))
VENDOR = ROOT / "build" / "gen" / "vendor" / "gen_chem_inputs"
P30 = ROOT / "build" / "sub" / "P30" / "pf"
P31 = ROOT / "build" / "sub" / "P31" / "pf"

import numpy as np  # noqa: E402

TARGETS = {
    # lambda_eff to reach (P30 chem = almondlabs + our Givens sweep), P30 chem cost
    "p30": dict(lambda_target=46.928570150545, cost=255327556.618, base=P30),
    # P31 chem = goodpjw2008 table + maoxin123 3,375-T loaders (lambda_eff 46.918064099948)
    "p31": dict(lambda_target=46.918064099948, cost=251774061.476, base=P31),
    # P32 candidate chem = maoxin123 3,357-T loaders + prvsiyan table refit by goodpjw2008 (lambda_eff 46.917982145460)
    "p32": dict(lambda_target=46.917982145460, cost=251089557.508,
                base=ROOT / "build" / "gen" / "p32-chem" / "pf_pub"),
}
ALMOND_LOADERS = (5, 6, 7)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def check_inputs():
    bad = []
    for line in (VENDOR / "MANIFEST.sha256").read_text().splitlines():
        h, rel = line.split(None, 1)
        if sha(VENDOR / rel) != h:
            bad.append(rel)
    if bad:
        raise SystemExit(f"input manifest mismatch: {bad}")
    log("inputs OK", VENDOR)


def almond_loader_kmb():
    """The notebook's CHEM_REPLACED_LOADERS_B85 (circuits only; W / H2_I data of the notebook are NOT read)."""
    nb = json.loads((VENDOR / "almondlabs.ipynb").read_text())
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(c["source"]))
        except SyntaxError:
            continue
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "CHEM_REPLACED_LOADERS_B85"):
                d = ast.literal_eval(node.value)
                return {int(k): zlib.decompress(base64.b85decode(v)) for k, v in d.items()}
    raise SystemExit("CHEM_REPLACED_LOADERS_B85 not found")


def build_loaders(out: Path):
    import kickmix as km
    out.mkdir(parents=True, exist_ok=True)
    alm = almond_loader_kmb()
    assert sorted(alm) == list(ALMOND_LOADERS), sorted(alm)
    for k in range(15):
        dst = out / f"angle_k_{k}.kmb"
        if k in alm:
            dst.write_bytes(alm[k])
        else:
            km.Circuit.from_file(str(VENDOR / "tb_loaders_kmx" / f"angle_k_{k}.kmx")).to_file(str(dst), format="kmb")
    log("loaders written:", {k: sha(out / f"angle_k_{k}.kmb")[:8] for k in range(15)})


def recover_words(dirpath: Path, num_vectors: int, num_angles: int):
    from dfthcsos.scoreinfra.circuits import load_circuits, recover_words_from_circuits
    circ = load_circuits(dirpath)
    words, layout, toffoli = recover_words_from_circuits(circ, num_vectors=num_vectors, num_angles=num_angles,
                                                         shots_per_address=1, seed=0)
    return np.asarray(words, dtype=np.int64), int(layout.brot), float(toffoli)


def compute_weights(inputs, words, edges, brot, w, h, lambda_target, rounds, inner, sweeps, max_minutes=60.0,
                    min_gain=2e-6, logf=log):
    import torch
    torch.set_num_threads(int(os.environ.get("GEN_CHEM_THREADS", "4")))
    from gen_chem.model import FastModel, official, gates_ok
    from gen_chem.fit import refit, givens_sweep
    M = FastModel(inputs, words, edges, brot)
    o = official(inputs, words, edges, brot, w, h)
    logf(f"start (ThemBones weights, our words): lambda_eff {o['lambda_eff']:.12f} gates {gates_ok(o)}")
    best = (o["lambda_eff"] if gates_ok(o) else np.inf, w, h)
    st = {}
    t_start = time.time()
    for rnd in range(rounds):
        prev = best[0]
        w, h = givens_sweep(w, h, sweeps=sweeps, log=lambda *_: None)
        o = official(inputs, words, edges, brot, w, h)
        logf(f"round {rnd} gauge: lambda_eff {o['lambda_eff']:.12f} gates {gates_ok(o)}")
        if gates_ok(o) and o["lambda_eff"] < best[0]:
            best = (o["lambda_eff"], w, h)
        w, h, _ = refit(M, w, h, outer=8, inner=inner, state=st, e2_ref=o["error_2"], log=lambda *_: None)
        o = official(inputs, words, edges, brot, w, h)
        logf(f"round {rnd} refit: lambda_eff {o['lambda_eff']:.12f} err1 {o['error_1']:.15f} "
             f"err2 {o['error_2']:.15f} E_gap {o['E_gap']:.12f} gates {gates_ok(o)}")
        if gates_ok(o) and o["lambda_eff"] < best[0]:
            best = (o["lambda_eff"], w, h)
        if best[0] <= lambda_target - 1e-9:
            logf(f"target reached ({best[0]:.12f} <= {lambda_target:.12f})")
            if prev - best[0] < min_gain:
                logf("round gain below min_gain: stop")
                break
        if time.time() - t_start > 60 * max_minutes:
            logf("time budget reached: stop")
            break
    # final gauge polish
    w, h = givens_sweep(best[1], best[2], sweeps=4 * sweeps, log=lambda *_: None)
    o = official(inputs, words, edges, brot, w, h)
    if gates_ok(o) and o["lambda_eff"] < best[0]:
        best = (o["lambda_eff"], w, h)
    logf(f"weights done: lambda_eff {best[0]:.12f} (target {lambda_target:.12f})")
    return best


def npy(arr):
    b = io.BytesIO()
    np.save(b, arr, allow_pickle=False)
    return b.getvalue()


def write_npz(path: Path, arrays: dict):
    with zipfile.ZipFile(path, "w") as z:
        for k, v in arrays.items():
            zi = zipfile.ZipInfo(f"{k}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zi.external_attr = 0o600 << 16
            z.writestr(zi, npy(v))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", default="p30", choices=sorted(TARGETS))
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "gen" / "gen-chem" / "out")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--inner", type=int, default=300)
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--max-minutes", type=float, default=60.0)
    ap.add_argument("--min-gain", type=float, default=2e-6)
    ap.add_argument("--start", type=Path, default=None,
                    help="optional npz with W/H2_I to start from (must be an earlier output of THIS program)")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--family", type=Path, default=None,
                    help="with --loaders family: copy the 15 angle_k_*.kmb/.kmx of this directory (binary kmb) "
                         "and use the words they load (public circuits: not eligible, score use only)")
    ap.add_argument("--loaders", default="pinned", choices=("pinned", "compile", "hybrid", "dziy", "best", "family"),
                    help="pinned: public loader circuits (12 ThemBones + 3 almondlabs); compile: our own compiler "
                         "(loader_compile.py) for all 15; hybrid: per loader the cheaper of compiled and pinned; "
                         "dziy: the vendored ThemBones loader tools under dziyanavalenta's deterministic driver "
                         "(dziy_loaders.py) for all 15; best: per loader the cheaper of compile and dziy (both "
                         "compiled from the words)")
    ap.add_argument("--words", default="loaders", choices=("loaders", "tb", "p31"),
                    help="word table: 'loaders' = recovered from the pinned loaders (= P30 words, ThemBones + "
                         "almondlabs patches), 'tb' = angle_words of the ThemBones set npz, 'p31' = angle_words "
                         "of the P31 chem npz (goodpjw2008 table)")
    ap.add_argument("--dziy-run", type=Path, default=None,
                    help="reuse an earlier dziy_loaders run on the SAME words (its run/ folder with dfthcsos/)")
    ap.add_argument("--dziy-cores", default=" ".join(map(str, sorted(os.sched_getaffinity(0))[-12:])))
    ap.add_argument("--reuse-weights", type=Path, default=None,
                    help="submission.npz of an earlier gen_chem run with the SAME words: reuse its W / H2_I "
                         "instead of refitting")
    a = ap.parse_args()
    T = TARGETS[a.target]
    check_inputs()
    from dfthcsos.verify import load_inputs
    from dfthcsos.scoreinfra.reference import load_fixed_shifts
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

    out_pf = a.out / "pf"
    dd = out_pf / "dfthcsos"
    tb = dict(np.load(VENDOR / "tb_set_submission.npz", allow_pickle=False))
    edges = np.asarray(tb["tree_edges"], dtype=np.int64)
    R, B, C = tb["W"].shape
    N = edges.shape[0] + 1
    loader_report = {}
    if a.loaders == "pinned":
        build_loaders(dd)
    elif a.loaders == "family":
        import kickmix as km
        from dfthcsos.scoreinfra.circuits import read_circuit_family
        assert a.family is not None, "--loaders family needs --family DIR"
        dd.mkdir(parents=True, exist_ok=True)
        for k, c in enumerate(read_circuit_family(a.family)):
            src = a.family / f"angle_k_{k}.kmb"
            if src.exists():  # binary kmb: keep the bytes
                (dd / f"angle_k_{k}.kmb").write_bytes(src.read_bytes())
            else:
                c.to_file(str(dd / f"angle_k_{k}.kmb"), format="kmb")
        log("family loaders copied from", a.family, {k: sha(dd / f"angle_k_{k}.kmb")[:8] for k in range(15)})
    else:
        from gen_chem.loader_compile import compile_family
        if a.words == "tb":
            src_words = np.asarray(tb["angle_words"], dtype=np.int64)
        elif a.words == "p31":
            src_words = np.asarray(np.load(P31 / "dfthcsos" / "submission.npz")["angle_words"], dtype=np.int64)
        else:
            pin = a.out / "pinned_loaders"
            build_loaders(pin)
            src_words = recover_words(pin, N + R * B, N - 1)[0]
        if a.loaders in ("compile", "hybrid", "best"):
            log(f"compiling the 15 loaders from the words ({a.words}) with loader_compile.py")
            st = compile_family(src_words, dd, log=log)
        else:
            dd.mkdir(parents=True, exist_ok=True)
            st = {k: {} for k in range(15)}
        if a.loaders in ("dziy", "best"):
            import kickmix as km
            drun = a.dziy_run
            if drun is None:
                from gen_chem import dziy_loaders
                wnpz = a.out / "dziy_words.npz"
                np.savez(wnpz, angle_words=src_words, tree_edges=edges, U=np.asarray(tb["U"]))
                log(f"dziy loaders from the words ({a.words}), cores {a.dziy_cores}")
                drun = dziy_loaders.run(wnpz, VENDOR / "tb_set_submission.npz", a.out / "dziy", a.dziy_cores)
            for k in range(15):
                src = drun / "dfthcsos" / f"angle_k_{k}.kmb"
                n = int(km.Circuit.from_file(str(src)).operation_statistics().num_toffoli_like)
                st[k]["dziy_toffoli"] = n
                if a.loaders == "dziy" or n < st[k]["toffoli"]:
                    (dd / f"angle_k_{k}.kmb").write_bytes(src.read_bytes())
                    st[k]["used"] = "dziy"
                else:
                    st[k]["used"] = "compiled"
            log("loaders:", {k: (st[k]["used"], st[k].get("toffoli"), st[k]["dziy_toffoli"]) for k in range(15)})
        if a.loaders == "hybrid":
            import kickmix as km
            pin = a.out / "pinned_loaders"
            if not pin.exists():
                build_loaders(pin)
            for k in range(15):
                pk = km.Circuit.from_file(str(pin / f"angle_k_{k}.kmb")).operation_statistics().num_toffoli_like
                if a.words != "loaders" or pk >= st[k]["toffoli"]:
                    st[k]["used"] = "compiled"
                else:
                    (dd / f"angle_k_{k}.kmb").write_bytes((pin / f"angle_k_{k}.kmb").read_bytes())
                    st[k]["used"] = f"pinned ({pk} < {st[k]['toffoli']})"
        loader_report = {k: {kk: v for kk, v in d.items() if kk != "tried"} for k, d in st.items()}
    words, brot, tof = recover_words(dd, N + R * B, N - 1)
    log(f"words recovered from the loaders: {words.shape} brot {brot} toffoli/pass {tof}")
    if a.loaders in ("compile", "hybrid"):
        assert np.array_equal(words, src_words), "compiled loaders do not load the source words"
    elif a.loaders not in ("pinned", "family"):
        # the ThemBones tools may write any value on exact don't-care cells of the Givens tree (dead cells)
        log(f"words differ from the source words on {int(np.sum(words != src_words))} cells (dead cells)")
    shifts = load_fixed_shifts()
    u = reconstruct_u_vectors(words / (1 << (brot - 1)), edges)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    U = np.ascontiguousarray(u[N:].reshape(R, B, N), dtype=np.float64)
    start = tb if a.start is None else dict(np.load(a.start))
    params = dict(U=U, W=np.asarray(start["W"], np.float64), H2_I=np.asarray(start["H2_I"], np.float64),
                  H1_I=shifts["H1_I"], Hsym_lower=shifts["Hsym_lower"], tree_edges=edges)
    inputs = load_inputs(params)
    if a.reuse_weights is not None:
        prev = dict(np.load(a.reuse_weights, allow_pickle=False))
        nd = int(np.sum(np.asarray(prev["angle_words"]) != words))
        assert nd == 0 or a.loaders in ("dziy", "best"), "--reuse-weights: different words"
        if nd:
            log(f"--reuse-weights: {nd} word cells differ (dead cells written by the dziy loaders)")
        w, h = np.asarray(prev["W"], np.float64), np.asarray(prev["H2_I"], np.float64)
        from gen_chem.model import official
        lam = official(inputs, words, edges, brot, w, h)["lambda_eff"]
        log(f"weights reused from {a.reuse_weights}: lambda_eff {lam:.12f}")
    else:
        lam, w, h = compute_weights(inputs, words, edges, brot, params["W"], params["H2_I"], T["lambda_target"],
                                    a.rounds, a.inner, a.sweeps, a.max_minutes, a.min_gain)
    params.update(W=np.ascontiguousarray(w, np.float64), H2_I=np.ascontiguousarray(h, np.float64),
                  angle_words=words)
    write_npz(dd / "submission.npz", params)
    np.savez(a.out / "weights.npz", W=params["W"], H2_I=params["H2_I"])
    log("submission.npz", sha(dd / "submission.npz")[:16])
    for t in ("invsqrt.kmb", "dqi.kmb"):
        p = out_pf / t
        if not p.exists():
            p.symlink_to(os.path.relpath((T["base"] / t).resolve(), out_pf))
    rep = dict(target=a.target, lambda_eff_fast=lam, npz_sha256=sha(dd / "submission.npz"),
               loaders={k: sha(dd / f"angle_k_{k}.kmb") for k in range(15)}, loader_mode=a.loaders,
               words=a.words, toffoli_per_pass=tof / 2, compiled=loader_report)
    if not a.no_verify:
        r = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "tools" / "local_cv.py"), str(out_pf),
                            "--tasks", "dfthcsos", "--tag", "gen_chem"], capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-2000:])
        rep["verifier_stdout"] = r.stdout[-3000:]
    (a.out / "report.json").write_text(json.dumps(rep, indent=1))
    log("done", a.out)


if __name__ == "__main__":
    main()
