"""dziy_loaders: compile the 15 ANGLE_k loaders from a word table with the vendored ThemBones loader tools, driven by
dziyanavalenta's deterministic 757/exact generator (all Apache-2.0; vendored unmodified in build/gen/vendor/dziy_chem).

    flock -w 7200 /tmp/claude-1000/heavy1b.lock bash -c "ulimit -v 8388608; \
      .venv/bin/python -m gen_chem.dziy_loaders WORDS.npz SUB.npz OUT --cores '12 13 ... 23' [--ks '8 13'] [--env K=V]"

WORDS.npz: angle_words (1219 x 75), tree_edges, U (the words the loaders must write; only angle_words / tree_edges / U's
shape are read). SUB.npz: the weights written into OUT/run/dfthcsos/submission.npz by the generator's assembly (its
angle_words are replaced by the words the 15 circuits write; they differ from WORDS only on exact don't-care cells).
Output: OUT/run/dfthcsos/angle_k_*.kmb + submission.npz, OUT/run/RESULT.txt, OUT/run/parts.txt; with --ks a test of
those loaders only (OUT/run/RESULT.txt: per loader count + sha + chosen file).

What this module does (no downloaded script is executed in place; nothing is installed):
  1. checks build/gen/vendor/dziy_chem/MANIFEST.sha256 and the tools against the ThemBones tools.sha256;
  2. copies the tools to OUT/work/x/tools and applies setup_exact.sh's textual patches P1-P5, P8 (PATCHES.md) with
     asserted counts (own re-implementation of the shell script), makes the fake HOME the tools expect and the P6
     interpreter wrapper (PYTHONHASHSEED=0, '-I' -> '-s -P', clean env) around GENPY (needs numpy, scipy, numba; the
     generation tools never import kickmix);
  3. copies generate_exact.sh / check_loader.py / assemble_exact.py with three textual changes (repository root,
     setup call removed, kickmix path / check interpreter = our .venv with the host kickmix.so);
  4. runs generate_exact.sh with VERIFY=0 and the given cores. Scan and seed counts are fixed by the generator, so the
     result does not depend on the core count (dziy's claim; checked here on 12 cores against their 16-core payload).
Extra environment for the ThemBones builders (e.g. C4_CUBIC=3, C4_DEAD=..., see tools/chem_c4_build.py) passes through
--env; the default run is the published route (C4_DROP=1 on wired loaders).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "build" / "gen" / "vendor" / "dziy_chem"
GENPY_DEFAULT = "/home/koki/tools/hy3d-venv/bin/python"     # python 3.11 + numpy + scipy + numba 0.67 (local)
VENV_PY = ROOT / ".venv" / "bin" / "python"                    # python 3.13 + host kickmix (check / assembly)
KICKMIX_DIR = ROOT / "data" / "kickmix"
GEN_SHA = {'generate_exact.sh': '72ef936509ab4f96fc1ff749fcb62d8dbc2325f8d83729eb6fba138fc7e35439',
           'assemble_exact.py': 'e280fe7ad8c1911b5cf481a3f4812d8f0afc734dc64e4569142c9e5ea9579257',
           'check_loader.py': '5c711974af5bf6691d0addb6acfb15f7875a1caa68b35ff63f94ad61ad0f2255'}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_vendor():
    bad = []
    for line in (VENDOR / "MANIFEST.sha256").read_text().splitlines():
        h, rel = line.split(None, 1)
        if sha(VENDOR / rel) != h:
            bad.append(rel)
    for line in (VENDOR / "meta" / "tools.sha256").read_text().splitlines():
        h, rel = line.split(None, 1)
        if sha(VENDOR / "tools" / rel) != h:
            bad.append("tools/" + rel)
    if bad:
        raise SystemExit(f"dziy_chem vendor mismatch: {bad[:5]}")


def _rep(s: str, a: str, b: str, n: int = 1) -> str:
    assert s.count(a) == n, (a, s.count(a), n)
    return s.replace(a, b)


def setup_tools(X: Path, genpy: str):
    """setup_exact.sh P1-P6, P8 on a fresh copy of the vendored tools (P7 is a route choice, no file change)."""
    tools = X / "tools"
    if tools.exists():
        shutil.rmtree(tools)
    shutil.copytree(VENDOR / "tools", tools)
    for p in sorted((tools / "sh").glob("*.sh")):         # P1 '<HOME>' -> '$HOME'; P2 CHEM_HB from the environment
        p.write_text(p.read_text().replace("<HOME>", "$HOME").replace("CHEM_HB=77", "CHEM_HB=${CHEM_HB:-77}"))
    NR = 'int(os.environ.get("CHEM_NREAL", "1219"))'       # P3 rows the verifier runs
    special = {
        "r58_chem_kept_vpad.py": [("words = words[:min(A, 1219)] if A > 1219 else words",
                                   f"words = words[:min(A, {NR})] if A > {NR} else words")],
        "chem_c3_o29probe.py": [("np.int64)[:1219]", f"np.int64)[:{NR}]")],
        "chem_c3_gencount.py": [("words = words[:1219] if words.shape[0] > 1219 else words",
                                 f"words = words[:{NR}] if words.shape[0] > {NR} else words")],
        "chem_c3_transplant.py": [("n = min(1219, wb.shape[0])", f"n = min({NR}, wb.shape[0])")],
    }
    for p in sorted(tools.glob("*.py")):
        s = p.read_text()
        t = s.replace("default=1219", f"default={NR}")
        t = re.sub(r"^NREAL = 1219(\s*)#", lambda m: f"NREAL = {NR}{m.group(1)}#", t, flags=re.M)
        for a, b in special.get(p.name, []):
            t = t.replace(a, b)
        if p.name == "chem_c3_relfit.py":
            t = re.sub(r"^    n = 1219$", f"    n = {NR}", t, flags=re.M)
        if t != s:
            p.write_text(t)
    p = tools / "chem_ld2_e19grp.py"                       # P4 anneal by a step budget
    s = p.read_text()
    s = _rep(s, "    while time.time() - t0 < a.secs:\n",
             "    while (step < a.steps) if a.steps else (time.time() - t0 < a.secs):\n", 2)
    s = _rep(s, "T = a.T0 * (1 - (time.time() - t0) / a.secs) + 0.05",
             "T = a.T0 * (1 - ((step / a.steps) if a.steps else ((time.time() - t0) / a.secs))) + 0.05", 2)
    s = _rep(s, '    p.add_argument("--secs", type=float, default=600)\n',
             '    p.add_argument("--secs", type=float, default=600)\n    p.add_argument("--steps", type=int, default=0)\n', 2)
    p.write_text(s)
    p = tools / "sh" / "chem_c4_loader2.sh"                # P5 scans / seeds / steps fixed
    s = p.read_text()
    s = _rep(s, "\nfor i in $(seq 1 $((N - 1))); do\n", "\nfor i in $(seq 1 ${NSCAN:-7}); do\n")
    s = _rep(s, "\n  for r in $(seq 0 $((N - 1))); do\n", "\n  for r in $(seq 0 $((${NAN:-4} - 1))); do\n", 2)
    s = _rep(s, "--P 42 --secs ${ASECS:-300} \\\n", "--P 42 --steps ${ASTEPS:-300000} \\\n")
    p.write_text(s)
    p = tools / "chem_c3_bsearch.py"                       # P8 numba cache off
    p.write_text(p.read_text().replace("@njit(cache=True)", "@njit(cache=False)"))
    nr = sum("CHEM_NREAL" in q.read_text() for q in tools.glob("*.py"))
    assert nr >= 20 and not any("<HOME>" in q.read_text() for q in (tools / "sh").glob("*.sh")), nr
    home = X / "home"                                      # fake HOME (~/Quantum/tools, ~/qcc/.venv_work)
    for d in (home / "Quantum", home / "qcc" / "data", home / "qcc" / "pyw" / "bin"):
        d.mkdir(parents=True, exist_ok=True)
    for link, target in ((home / "Quantum" / "tools", tools), (home / "qcc" / ".venv_work", home / "qcc" / "pyw"),
                         (home / "qcc" / ".venv", home / "qcc" / "pyw")):
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(target)
    w = home / "qcc" / "pyw" / "bin" / "python"           # P6 wrapper
    w.write_text("#!/bin/bash\n# P6: deterministic str hashing (python -I would ignore PYTHONHASHSEED)\n"
                 'if [ "${1:-}" = "-I" ]; then shift; set -- -s -P "$@"; fi\n'
                 "exec env -u PYTHONPATH -u PYTHONHOME -u PYTHONSTARTUP -u PYTHONUSERBASE PYTHONHASHSEED=0 "
                 f'NUMBA_CACHE_DIR={X}/numba_cache {genpy} "$@"\n')
    w.chmod(w.stat().st_mode | stat.S_IXUSR)


def make_snap(snap: Path, X: Path):
    snap.mkdir(parents=True, exist_ok=True)
    for f, h in GEN_SHA.items():
        b = (VENDOR / "generator" / f).read_bytes()
        assert hashlib.sha256(b).hexdigest() == h, f
        s = b.decode()
        if f == "generate_exact.sh":
            s = _rep(s, "R=/home/dziya/quantum_2026\n", "R=/nonexistent_dziya_root\n")
            s = _rep(s, "X=${XDIR:-$R/.cache/work_757/exact}", f"X=${{XDIR:-{X}}}")
            s = _rep(s, 'bash "$HERE/setup_exact.sh" "$X" > "$OUT.setup.log" 2>&1 || { cat "$OUT.setup.log"; '
                        'echo "setup failed"; exit 1; }', 'echo "setup by gen_chem.dziy_loaders" > "$OUT.setup.log"')
            s = _rep(s, "VP=$X/home/qcc/.venv_work/bin/python", f"VP={VENV_PY}")
        if f == "check_loader.py":
            s = _rep(s, 'sys.path[:0] = [os.path.join(R, "host_provided", "kickmix")]', f"sys.path[:0] = [{str(KICKMIX_DIR)!r}]")
        (snap / f).write_text(s)


def run(words: Path, sub: Path, out: Path, cores: str, ks: str | None = None, extra_env: dict | None = None,
        genpy: str = GENPY_DEFAULT) -> Path:
    """Run the generator; returns OUT/run (holds dfthcsos/ unless ks is given)."""
    check_vendor()
    out = out.resolve()
    X, snap, runo = out / "work" / "x", out / "work" / "snap", out / "run"
    if runo.exists():
        raise SystemExit(f"refusing: {runo} exists")
    setup_tools(X, genpy)
    make_snap(snap, X)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "KS")}
    env.update(EXACT_SNAP="1", XDIR=str(X), CORES=cores, VERIFY="0")
    if ks:
        env["KS"] = ks
    env.update(extra_env or {})
    (out / "work").mkdir(parents=True, exist_ok=True)
    with open(out / "generate.log", "w") as log:
        r = subprocess.run(["bash", str(snap / "generate_exact.sh"), str(Path(words).resolve()),
                            str(Path(sub).resolve()), str(runo)], cwd=out / "work", env=env, stdout=log,
                           stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"generator failed (exit {r.returncode}); see {out / 'generate.log'}")
    return runo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("words", type=Path)
    ap.add_argument("sub", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cores", default=" ".join(map(str, sorted(os.sched_getaffinity(0))[:12])))
    ap.add_argument("--ks", default=None, help="test only these loaders (no assembly)")
    ap.add_argument("--env", action="append", default=[], help="K=V passed to the builders (e.g. C4_CUBIC=3)")
    ap.add_argument("--genpy", default=GENPY_DEFAULT)
    a = ap.parse_args()
    env = dict(e.split("=", 1) for e in a.env)
    runo = run(a.words, a.sub, a.out, a.cores, a.ks, env, a.genpy)
    print((runo / "RESULT.txt").read_text())


if __name__ == "__main__":
    main()
