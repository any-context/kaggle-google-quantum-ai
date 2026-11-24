#!/usr/bin/env python3
"""weight_graft.py BASE_FAMILY SRC_NPZ OUT_FAMILY [--fields W H2_I]: graft refit weights onto a base chem family.

The base family's loaders (angle_k_*.kmb / .kmx, copied byte for byte) and every npz field except the grafted
ones stay unchanged, so the Eq. 72 XOR proof of the base loaders still holds (the loaders read only angle_words).
Only the listed fields (default W, H2_I: the per-pool factor weights and their one-body offsets) come from SRC_NPZ.

Guards (exit 2 on failure): SRC has every grafted field with the base shape; U, tree_edges, Hsym_lower and H1_I
equal the base (else the weights belong to another factorisation); the angle_words differ from the base only in
cells that are dead (exact don't-care, src/gen_chem/free_cells.dead_cells) in both tables; `--max-word-diff N`
additionally caps the number of differing cells (default: no cap).
SRC_NPZ is read with allow_pickle=False (untrusted downloads). Price the result with tools/local_cv.py.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gen_chem.free_cells import dead_cells  # noqa: E402

KEEP_EQUAL = ("U", "tree_edges", "Hsym_lower", "H1_I")


def graft(base_dir: Path, src_npz: Path, out_dir: Path, fields=("W", "H2_I"), max_word_diff=None) -> dict:
    base = np.load(base_dir / "submission.npz", allow_pickle=False)
    src = np.load(src_npz, allow_pickle=False)
    info = {"fields": list(fields)}
    for k in KEEP_EQUAL:
        if k in base.files and (k not in src.files or base[k].shape != src[k].shape
                                or not np.array_equal(base[k], src[k])):
            raise ValueError(f"{k} differs from base: weights belong to another factorisation")
    for k in fields:
        if k not in src.files or src[k].shape != base[k].shape:
            raise ValueError(f"field {k} missing or shape differs")
    if "angle_words" in src.files:
        if src["angle_words"].shape != base["angle_words"].shape:
            raise ValueError("angle_words shape differs")
        d = src["angle_words"] != base["angle_words"]
        nd = int(d.sum())
        live = d & ~dead_cells(base["angle_words"], base["tree_edges"]) & ~dead_cells(src["angle_words"], src["tree_edges"])
        info["word_diff_cells"] = nd
        info["live_word_diff_cells"] = int(live.sum())
        if live.any():
            raise ValueError(f"angle_words differ in {int(live.sum())} live cells")
        if max_word_diff is not None and nd > max_word_diff:
            raise ValueError(f"angle_words differ in {nd} cells > {max_word_diff}")
    out = {k: base[k] for k in base.files}
    for k in fields:
        out[k] = src[k].astype(base[k].dtype)
        info[f"maxd_{k}"] = float(np.abs(out[k].astype(float) - base[k].astype(float)).max())
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(base_dir.iterdir()):
        if p.name.startswith("angle_k_"):
            shutil.copyfile(p, out_dir / p.name)
    np.savez(out_dir / "submission.npz", **out)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base", type=Path)
    ap.add_argument("src_npz", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--fields", nargs="+", default=["W", "H2_I"])
    ap.add_argument("--max-word-diff", type=int, default=None)
    a = ap.parse_args()
    try:
        info = graft(a.base, a.src_npz, a.out, tuple(a.fields), a.max_word_diff)
    except ValueError as e:
        print("GRAFT_REFUSED", e)
        return 2
    print("GRAFT_OK", info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
