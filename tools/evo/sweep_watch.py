#!/usr/bin/env python3
"""sweep_watch.py: mechanical public-sweep watcher (no LLM, no adoption). Safe to run from cron every few hours.

    .venv/bin/python -I tools/evo/sweep_watch.py --init                 # first run: remember the current kernel list
    .venv/bin/python -I tools/evo/sweep_watch.py [--base build/sub/P37X/pf] [--nc-base DIR] [--max 8] [--no-dqi]
    .venv/bin/python -I tools/evo/sweep_watch.py --only OWNER/SLUG      # force one kernel (test / re-check)

What it does
 1. `kaggle kernels list` (sorted by last run): kernels that are new or re-run since the last call.
 2. downloads each one's OUTPUT into its own new directory build/sweep_watch/dl/<stamp>/k_<owner>_<slug>/out
    (never executed; zips are unpacked member by member, only *.kmb / *.npz, no path may leave the directory).
 3. hashes every part (invsqrt.kmb, dqi.kmb, dfthcsos/). A hash already in build/cv/ledger.jsonl is "known".
 4. unknown parts go through the official verifier (tools/local_cv.py; chem with --chem-xor; DQI under the DQI lock).
 5. compares with the base portfolio and appends a report to build/sweep_watch/report.md.
    invsqrt / chem: cost. DQI: draw-independent static price Toffoli x Q^2 (failed shots are a lottery).
 6. leaderboard snapshot: teams, top scores, medal lines (gold 10 + 0.2 %, silver 5 %, bronze 10 %), biggest ties.
Exit code 10 when a part beats the base (cron can mail / notify on it), 0 otherwise. It never stages or submits:
adoption stays with the public-sweep and verify-stage skills.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMP = "google-verifiable-quantum-circuit-compilation"
WATCH = ROOT / "build" / "sweep_watch"
LEDGER = ROOT / "build" / "cv" / "ledger.jsonl"
PY = str(ROOT / ".venv" / "bin" / "python")
DQI_LOCK = "/tmp/claude-1000/dqi_verify.lock"


def sha256(p: Path) -> str:
    s = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            s.update(c)
    return s.hexdigest()


def load_local_cv():
    """sha256_dir of tools/local_cv.py (the ledger key of a dfthcsos directory)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("local_cv", ROOT / "tools" / "local_cv.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run(cmd, timeout, **kw):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(cmd, 124, e.stdout or "", f"timeout {timeout}s")


def kernel_list(pages=1):
    rows = []
    for page in range(1, pages + 1):
        r = run(["kaggle", "kernels", "list", "--competition", COMP, "--sort-by", "dateRun", "--page-size", "100",
                 "--page", str(page), "--csv"], 180)
        if r.returncode:
            raise SystemExit(f"kaggle kernels list failed: {r.stderr[-300:]}")
        rows += list(csv.DictReader(io.StringIO(r.stdout)))
    return rows


def ledger_index():
    cost, xor = {}, {}
    if LEDGER.exists():
        for line in open(LEDGER):
            if not line.strip():
                continue
            d = json.loads(line)
            h = d.get("file_sha256")
            if d.get("kind") == "chem_xor":
                xor[h] = d.get("verdict")
            elif d.get("task") and d.get("status") == "PASS" and h:
                rep = d.get("report") or {}
                e = cost.setdefault(h, dict(task=d["task"], cost=d["cost"], Q=rep.get("num_qubits"),
                                            tof=rep.get("toffoli_count"), draws=[], tofs=[]))
                e["cost"] = min(e["cost"], d["cost"])
                if d["task"] == "dqi":
                    e["draws"].append(rep.get("value_errors"))
                    e["tofs"].append(rep.get("toffoli_count"))
                    e["tof"] = sum(e["tofs"]) / len(e["tofs"])      # mean executed Toffolis over the draws on record
    return cost, xor


def safe_unzip(z: Path, dest: Path):
    n = 0
    with zipfile.ZipFile(z) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or not name.endswith((".kmb", ".npz")):
                continue
            target = (dest / name).resolve()
            if not str(target).startswith(str(dest.resolve()) + os.sep) or info.file_size > 3 << 30:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                for c in iter(lambda: src.read(1 << 20), b""):
                    out.write(c)
            n += 1
    return n


def find_parts(root: Path, lcv):
    parts = []
    for d, dirs, files in os.walk(root):
        dp = Path(d)
        if any(f.startswith("angle_k_") and f.endswith(".kmb") for f in files) and "submission.npz" in files:
            parts.append(("dfthcsos", dp, lcv.sha256_dir(dp)))
        for f in files:
            if f in ("invsqrt.kmb", "dqi.kmb"):
                parts.append((f[:-4], dp / f, sha256(dp / f)))
    return parts


def verify(task: str, path: Path, tag: str, no_dqi: bool):
    if task == "dqi" and no_dqi:
        return "skipped (--no-dqi)"
    pf = WATCH / "tmp_pf" / f"{task}_{int(time.time() * 1000)}"
    pf.mkdir(parents=True)
    os.symlink(path.resolve(), pf / ("dfthcsos" if task == "dfthcsos" else f"{task}.kmb"))
    cmd = [PY, "-I", str(ROOT / "tools" / "local_cv.py"), str(pf), "--tasks", task, "--tag", tag]
    if task == "dfthcsos":
        cmd.append("--chem-xor")
    if task == "dqi":
        cmd = ["flock", "-w", "7200", DQI_LOCK, "bash", "-c", "ulimit -v 16777216; " + " ".join(cmd)]
    r = run(cmd, 3600 if task == "dqi" else 1800, cwd=ROOT)
    tail = [ln for ln in (r.stdout + r.stderr).splitlines() if task in ln or "chem-xor" in ln or "Error" in ln]
    return (tail[-1] if tail else f"exit {r.returncode}")[:240]


def leaderboard(stamp: str):
    d = WATCH / "lb" / stamp
    d.mkdir(parents=True, exist_ok=True)
    r = run(["kaggle", "competitions", "leaderboard", COMP, "--download", "-p", str(d)], 180)
    zs = list(d.glob("*.zip"))
    if r.returncode or not zs:
        return [f"leaderboard download failed: {r.stderr[-200:]}"]
    with zipfile.ZipFile(zs[0]) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        rows = list(csv.DictReader(io.TextIOWrapper(zf.open(name), encoding="utf-8-sig")))
    sc = [float(x["Score"]) for x in rows]
    n = len(sc)
    g, s, b = 10 + int(n * 0.002), int(n * 0.05), int(n * 0.10)
    blocks = [(v, k) for v, k in Counter(sc).most_common(6) if v > 2]
    return [f"leaderboard {n} teams; top {[round(x, 5) for x in sc[:5]]}",
            f"medal lines: gold rank {g} {sc[g - 1]}, silver rank {s} {sc[s - 1]}, bronze rank {b} {sc[b - 1]}",
            "largest ties: " + ", ".join(f"{v} x{k} (ranks {sc.index(v) + 1}-{sc.index(v) + k})" for v, k in blocks)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", action="store_true", help="remember the current list, download nothing")
    ap.add_argument("--base", default=None, help="base portfolio directory (default: the registry's last ready line)")
    ap.add_argument("--nc-base", default=None, help="second line with non-compliant chem (default: the registry's last "
                    "ready-nc line); a FULL_XOR_FAIL chem is compared with this one")
    ap.add_argument("--max", type=int, default=8, help="kernels downloaded per run")
    ap.add_argument("--only", nargs="*", default=None, help="force these kernel refs")
    ap.add_argument("--skip", nargs="*", default=["prvsiyan/verifier-guided-quantum-circuit-optimization"],
                    help="kernels never downloaded (multi-GB archives)")
    ap.add_argument("--no-dqi", action="store_true", help="do not verify unknown DQI files (1-2 min each)")
    ap.add_argument("--no-lb", action="store_true")
    ap.add_argument("--dl-timeout", type=int, default=900)
    a = ap.parse_args()
    WATCH.mkdir(parents=True, exist_ok=True)
    state_p = WATCH / "state.json"
    state = json.loads(state_p.read_text()) if state_p.exists() else {"kernels": {}}
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    rows = kernel_list()
    listed = {r["ref"]: r for r in rows}
    if a.init or not state["kernels"]:
        state["kernels"] = {ref: r["lastRunTime"] for ref, r in listed.items()}
        state_p.write_text(json.dumps(state, indent=1))
        print(f"init: {len(listed)} kernels remembered")
        return 0
    if a.only:
        todo = list(a.only)
    else:
        todo = [ref for ref, r in listed.items() if state["kernels"].get(ref) != r["lastRunTime"] and ref not in a.skip]
    skipped = todo[a.max:]
    todo = todo[:a.max]
    lcv = load_local_cv()
    base = Path(a.base) if a.base else None
    if base is None:
        for line in reversed((ROOT / "submissions" / "registry.jsonl").read_text().splitlines()):
            if line.strip() and json.loads(line).get("status") in ("ready", "submitted") and (ROOT / "build/sub" / json.loads(line)["id"] / "pf").exists():
                base = ROOT / "build/sub" / json.loads(line)["id"] / "pf"
                break
    nc = Path(a.nc_base) if a.nc_base else None
    if nc is None:
        for line in reversed((ROOT / "submissions" / "registry.jsonl").read_text().splitlines()):
            if line.strip() and json.loads(line).get("status") in ("ready-nc", "submitted-nc") and (ROOT / "build/sub" / json.loads(line)["id"] / "pf").exists():
                nc = ROOT / "build/sub" / json.loads(line)["id"] / "pf"
                break
    cost, xor = ledger_index()
    bh = {t: h for t, _, h in find_parts(base, lcv)} if base else {}
    nch = {t: h for t, _, h in find_parts(nc, lcv)}.get("dfthcsos") if nc else None
    out = [f"## {stamp}  base {base}", f"new or re-run kernels: {len(todo)}" + (f" (+{len(skipped)} postponed)" if skipped else "")]
    better = False
    for ref in todo:
        r = listed.get(ref, {})
        out.append(f"- {ref} | {r.get('title', '')[:70]} | run {r.get('lastRunTime', '')[:16]}")
        kd = WATCH / "dl" / stamp / ("k_" + ref.replace("/", "_")) / "out"
        kd.mkdir(parents=True)
        d = run(["kaggle", "kernels", "output", ref, "-p", str(kd), "-q"], a.dl_timeout)
        if d.returncode:
            out.append(f"    download failed: {(d.stderr or d.stdout)[-160:].strip()}")
            continue          # not remembered: retried next run
        for z in list(kd.rglob("*.zip")):
            try:
                safe_unzip(z, z.parent / ("x_" + z.stem))
            except Exception as e:
                out.append(f"    zip {z.name}: {e}")
        parts = find_parts(kd, lcv)
        if not parts:
            out.append("    no circuit parts")
        seen = set()
        for task, path, h in parts:
            if h in seen:
                continue
            seen.add(h)
            note = ""
            if h not in cost:
                note = " | verified now: " + verify(task, path, f"sweepwatch_{stamp}", a.no_dqi)
                cost, xor = ledger_index()
            e, b = cost.get(h), cost.get(bh.get(task, ""))
            if not e:
                out.append(f"    {task} {h[:8]} NOT PASS / not verified{note}")
                continue
            line = f"    {task} {h[:8]} cost {e['cost']:.6g} Q {e['Q']}"
            if task == "dfthcsos":
                line += f" {xor.get(h, 'xor ?')}"
            if b:
                if task == "dqi":
                    pe, pb = e["tof"] * e["Q"] ** 2, b["tof"] * b["Q"] ** 2
                    rel = pe / pb - 1
                    line += f" static {rel * 100:+.4f} % vs base, failed shots per draw {e['draws']}"
                else:
                    rel = e["cost"] / b["cost"] - 1
                    line += f" {rel * 100:+.4f} % vs base"
                if task == "dfthcsos" and xor.get(h) != "FULL_XOR_OK" and xor.get(bh.get(task)) == "FULL_XOR_OK":
                    b2 = cost.get(nch or "")
                    if b2 and h != nch:
                        rel2 = e["cost"] / b2["cost"] - 1
                        line += f"; {rel2 * 100:+.5f} % vs the non-compliant line"
                        if rel2 < -1e-9:
                            line += "  <== BETTER (non-compliant line)"
                            better = True
                elif rel < {"dqi": -5e-5, "invsqrt": -1e-7}.get(task, -1e-12) and h != bh.get(task):
                    # draw noise: DQI about 1e-5 (failed shots apart), invsqrt about 2e-8 between byte variants
                    # (HMR outcomes are seeded by the file hash); chem with HMR-free loaders is deterministic
                    line += "  <== BETTER"
                    better = True
                elif task == "invsqrt" and rel < 0 and h != bh.get(task):
                    line += f"  (lower by {-rel:.1e}: inside the draw noise of a byte variant)"
            out.append(line + note)
        state["kernels"][ref] = r.get("lastRunTime", state["kernels"].get(ref))
    for ref, r in listed.items():           # kernels that were skipped on purpose are remembered as seen
        if ref in a.skip:
            state["kernels"][ref] = r["lastRunTime"]
    if not a.no_lb:
        out += leaderboard(stamp)
    out.append("RESULT: " + ("BETTER PART FOUND: run the public-sweep and verify-stage skills" if better else "nothing beats the base"))
    state_p.write_text(json.dumps(state, indent=1))
    with open(WATCH / "report.md", "a") as f:
        f.write("\n".join(out) + "\n\n")
    print("\n".join(out))
    return 10 if better else 0


if __name__ == "__main__":
    raise SystemExit(main())
