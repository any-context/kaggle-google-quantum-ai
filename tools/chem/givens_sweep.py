"""Exact pairwise Givens L1 sweep over the O(46) column gauge of (W, H2_I) per pool.
Objective = verifier two-body Lambda term 1/4 sum_c (sum_rows |packed[:,c]|)^2 (packed = [W; H2_I]).
Pair optimizer is the exact breakpoint + interior stationary point scan (idea: arsen123 rotate_chemistry.py,
Apache-2.0; reimplemented). usage: python -I givens_sweep.py IN_DFTHCSOS OUT_DFTHCSOS [sweeps]"""
import itertools, os, shutil, sys, zipfile, io
import numpy as np

def pair(x, y):
    ep = np.unique(np.r_[0., np.arctan2(y, x) % (np.pi / 2), np.arctan2(-x, y) % (np.pi / 2), np.pi / 2])
    mids = (ep[:-1] + ep[1:]) / 2
    c, s = np.cos(mids), np.sin(mids)
    s1 = np.sign(x[:, None] * c + y[:, None] * s); s2 = np.sign(y[:, None] * c - x[:, None] * s)
    a = x @ s1; b = y @ s1; d = y @ s2; e = -(x @ s2)
    B = (a * a + d * d - b * b - e * e) / 2; C = a * b + d * e
    st = (np.arctan2(C, B) + np.pi) / 2 % (np.pi / 2)
    st2 = (st + np.pi / 4) % (np.pi / 2)
    cand = np.r_[ep, st, st2]
    c, s = np.cos(cand), np.sin(cand)
    rx = x[:, None] * c + y[:, None] * s; ry = y[:, None] * c - x[:, None] * s
    cost = np.abs(rx).sum(0) ** 2 + np.abs(ry).sum(0) ** 2
    k = int(np.argmin(cost))
    return cost[k], rx[:, k], ry[:, k]

def lam2(p):
    return float((np.abs(p).sum(axis=1) ** 2).sum() / 4)

src, dst = sys.argv[1], sys.argv[2]
sweeps = int(sys.argv[3]) if len(sys.argv) > 3 else 30
z = dict(np.load(os.path.join(src, "submission.npz"), allow_pickle=False))
P = np.concatenate((z["W"], z["H2_I"][:, None, :]), axis=1)  # (9,128,46)
P0 = P.copy()
print("lambda_H2 before", lam2(P))
for sw in range(sweeps):
    ch = 0
    for blk in P:
        for i, j in itertools.combinations(range(blk.shape[1]), 2):
            x, y = blk[:, i].copy(), blk[:, j].copy()
            old = np.abs(x).sum() ** 2 + np.abs(y).sum() ** 2
            cst, rx, ry = pair(x, y)
            if cst < old - 1e-12:
                blk[:, i] = rx; blk[:, j] = ry; ch += 1
    print("sweep", sw + 1, "changed", ch, "lambda_H2", lam2(P), flush=True)
    if not ch:
        break
cov_err = float(np.max(np.abs(P @ P.swapaxes(1, 2) - P0 @ P0.swapaxes(1, 2))))
print("max covariance err", cov_err, "delta lambda_H2", lam2(P) - lam2(P0))
os.makedirs(dst, exist_ok=True)
for f in os.listdir(src):
    if f != "submission.npz":
        shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
# write npz: replace only W and H2_I raw data, keep the others byte-identical
with zipfile.ZipFile(os.path.join(src, "submission.npz")) as zin, zipfile.ZipFile(os.path.join(dst, "submission.npz"), "w") as zout:
    for info in zin.infolist():
        data = zin.read(info.filename)
        if info.filename in ("W.npy", "H2_I.npy"):
            arr = P[:, :-1, :] if info.filename == "W.npy" else P[:, -1, :]
            b = io.BytesIO(); np.save(b, np.ascontiguousarray(arr, dtype=np.float64)); data = b.getvalue()
        zi = zipfile.ZipInfo(info.filename, date_time=(1980, 1, 1, 0, 0, 0)); zi.compress_type = zipfile.ZIP_STORED
        zi.external_attr = 0o600 << 16
        zout.writestr(zi, data)
