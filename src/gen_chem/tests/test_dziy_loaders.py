"""Tests for the dziy loader driver (fast: no generator run).
Run: .venv/bin/python src/gen_chem/tests/test_dziy_loaders.py [--run]   (--run: one wired loader k8, ~5 min, 4 cores)"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from gen_chem import dziy_loaders as dz  # noqa: E402


def test_vendor_manifest():
    dz.check_vendor()


def test_setup_and_snap():
    with tempfile.TemporaryDirectory() as d:
        X = Path(d) / "x"
        dz.setup_tools(X, dz.GENPY_DEFAULT)
        t = X / "tools"
        assert "--steps ${ASTEPS:-300000}" in (t / "sh" / "chem_c4_loader2.sh").read_text()
        assert (t / "sh" / "chem_c4_loader2.sh").read_text().count("${NAN:-4}") == 2
        assert "cache=True" not in (t / "chem_c3_bsearch.py").read_text()
        assert "a.steps" in (t / "chem_ld2_e19grp.py").read_text()
        assert sum("CHEM_NREAL" in q.read_text() for q in t.glob("*.py")) >= 20
        assert (X / "home" / "Quantum" / "tools").resolve() == t.resolve()
        dz.make_snap(Path(d) / "snap", X)
        g = (Path(d) / "snap" / "generate_exact.sh").read_text()
        assert "/home/dziya" not in g and "setup by gen_chem.dziy_loaders" in g
        c = (Path(d) / "snap" / "check_loader.py").read_text()
        assert str(dz.KICKMIX_DIR) in c


def test_run_k8():
    if os.environ.get('GEN_CHEM_HEAVY') != '1':
        print('skip: set GEN_CHEM_HEAVY=1 (5-min generator run; take heavy1b first)')
        return
    p31 = ROOT / "build" / "sub" / "P31" / "pf" / "dfthcsos" / "submission.npz"
    with tempfile.TemporaryDirectory() as d:
        runo = dz.run(p31, p31, Path(d) / "o", "0 1 2 3", ks="8")
        res = (runo / "RESULT.txt").read_text()
        print(res)
        assert res.startswith("k8: ") and int(res.split()[1]) <= 230


if __name__ == "__main__":
    test_vendor_manifest()
    test_setup_and_snap()
    if "--run" in sys.argv:
        test_run_k8()
    print("ok")
