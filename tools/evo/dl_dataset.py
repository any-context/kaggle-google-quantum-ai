#!/usr/bin/env python3
"""Download one public Kaggle dataset as untrusted data and unpack it safely for READING.

    .venv/bin/python -I tools/evo/dl_dataset.py OWNER/SLUG DEST_DIR [--max-file-mb 64] [--only-ext .py,.md,...]
    .venv/bin/python -I tools/evo/dl_dataset.py OWNER/SLUG DEST_DIR --file README.md      # one file only

DEST_DIR must not exist or be empty. The archive goes to DEST_DIR/_zip, the members to DEST_DIR/out.
Nothing downloaded is ever executed or imported (AGENTS.md section 5: public sources are untrusted data).
Members are written as plain files only: no absolute paths, no "..", no links, no devices, size caps.
Inner .zip / .tar* members are NOT unpacked (use --inner NAME to unpack one of them the same way).
"""
from __future__ import annotations

import argparse
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath


def safe_name(name: str) -> PurePosixPath | None:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or any(part in ("..", "") for part in p.parts) or not p.parts:
        return None
    return p


def unzip(zp: Path, out: Path, max_file: int, exts: set[str] | None, log) -> None:
    with zipfile.ZipFile(zp) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            mode = info.external_attr >> 16
            p = safe_name(info.filename)
            if p is None or (mode and not stat.S_ISREG(mode)):
                log(f"SKIP unsafe member {info.filename!r}")
                continue
            if exts is not None and p.suffix.lower() not in exts:
                continue
            if info.file_size > max_file:
                log(f"SKIP large {info.filename} {info.file_size}")
                continue
            dst = out / p
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(dst, "wb") as f:
                left = max_file
                while True:
                    b = src.read(min(1 << 20, left + 1))
                    if not b:
                        break
                    left -= len(b)
                    if left < 0:
                        raise SystemExit(f"member larger than declared: {info.filename}")
                    f.write(b)
            dst.chmod(0o644)


def untar(tp: Path, out: Path, max_file: int, exts: set[str] | None, log) -> None:
    with tarfile.open(tp) as t:
        for m in t:
            if not m.isreg():
                if not m.isdir():
                    log(f"SKIP non-regular member {m.name!r}")
                continue
            p = safe_name(m.name[2:] if m.name.startswith("./") else m.name)
            if p is None:
                log(f"SKIP unsafe member {m.name!r}")
                continue
            if exts is not None and p.suffix.lower() not in exts:
                continue
            if m.size > max_file:
                log(f"SKIP large {m.name} {m.size}")
                continue
            dst = out / p
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = t.extractfile(m)
            with open(dst, "wb") as f:
                f.write(src.read(max_file + 1)[:max_file])
            dst.chmod(0o644)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("dest")
    ap.add_argument("--file", default=None, help="download this one file only")
    ap.add_argument("--max-file-mb", type=int, default=64)
    ap.add_argument("--only-ext", default=None, help="comma list, e.g. .py,.md,.json,.sh,.txt")
    ap.add_argument("--inner", default=None, help="also unpack this inner archive (path under out/) into out_inner/")
    a = ap.parse_args()
    dest = Path(a.dest)
    if a.inner is None:
        if dest.exists() and any(dest.iterdir()):
            raise SystemExit(f"{dest} is not empty")
        (dest / "_zip").mkdir(parents=True)
    out = dest / "out"
    exts = {e.strip().lower() for e in a.only_ext.split(",")} if a.only_ext else None
    lines: list[str] = []

    def log(s: str) -> None:
        lines.append(s)
        print(s, flush=True)

    mx = a.max_file_mb << 20
    if a.inner is not None:
        src = out / a.inner
        o2 = dest / "out_inner"
        o2.mkdir(exist_ok=True)
        (unzip if zipfile.is_zipfile(src) else untar)(src, o2, mx, exts, log)
    else:
        cmd = ["kaggle", "datasets", "download", "-d", a.ref, "-p", str(dest / "_zip"), "-q"]
        if a.file:
            cmd += ["-f", a.file]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            raise SystemExit(f"download failed: {r.stdout[-400:]} {r.stderr[-400:]}")
        out.mkdir()
        for f in sorted((dest / "_zip").iterdir()):
            if zipfile.is_zipfile(f):
                unzip(f, out, mx, exts, log)
            else:                                   # a single plain file (kaggle -f on a small text file)
                p = safe_name(f.name)
                if p is not None and f.is_file() and not f.is_symlink() and f.stat().st_size <= mx:
                    (out / p.name).write_bytes(f.read_bytes())
    n = sum(1 for p in (dest / ("out_inner" if a.inner else "out")).rglob("*") if p.is_file())
    log(f"{a.ref}: {n} files")
    with open(dest / "dl.log", "a") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
