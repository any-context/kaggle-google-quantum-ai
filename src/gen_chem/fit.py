"""Weight computation for fixed words: augmented-Lagrangian L-BFGS refit + exact Givens L1 gauge sweep.

Both steps are our own code. Ideas credited (all public, Apache-2.0, re-implemented here, no code copied):
almondlabs (augmented-Lagrangian refit that spends the error slack; per-pool O(C) gauge with Givens L1
breakpoint sweeps), arsen123 (exact pair breakpoint optimizer), manwithacat (refit alternated with the gauge).
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import torch
from scipy.optimize import minimize

from .model import FastModel, E_GAP_FLOOR, ERROR_1_THRESHOLD, ERROR_2_THRESHOLD


# ---------------------------------------------------------------- exact Givens L1 gauge (per pool, O(C))
def _pair(x, y):
    ep = np.unique(np.r_[0., np.arctan2(y, x) % (np.pi / 2), np.arctan2(-x, y) % (np.pi / 2), np.pi / 2])
    mids = (ep[:-1] + ep[1:]) / 2
    c, s = np.cos(mids), np.sin(mids)
    s1 = np.sign(x[:, None] * c + y[:, None] * s)
    s2 = np.sign(y[:, None] * c - x[:, None] * s)
    a = x @ s1; b = y @ s1; d = y @ s2; e = -(x @ s2)
    Bq = (a * a + d * d - b * b - e * e) / 2
    Cq = a * b + d * e
    st = (np.arctan2(Cq, Bq) + np.pi) / 2 % (np.pi / 2)
    cand = np.r_[ep, st, (st + np.pi / 4) % (np.pi / 2)]
    c, s = np.cos(cand), np.sin(cand)
    rx = x[:, None] * c + y[:, None] * s
    ry = y[:, None] * c - x[:, None] * s
    cost = np.abs(rx).sum(0) ** 2 + np.abs(ry).sum(0) ** 2
    k = int(np.argmin(cost))
    return cost[k], rx[:, k], ry[:, k]


def lam2(P):
    return float((np.abs(P).sum(axis=1) ** 2).sum() / 4)


def givens_sweep(w, h, sweeps=30, tol=1e-12, log=print):
    """Rotate column pairs of the packed pool matrix [w_rho; h_rho] (B+1, C) to lower 1/4 sum_c ||col||_1^2.
    Leaves every Gram-invariant (error_1, error_2, E_gap, sum lambda_j) unchanged."""
    P = np.concatenate((w, h[:, None, :]), axis=1).copy()
    C = P.shape[2]
    for sw in range(sweeps):
        ch = 0
        for blk in P:
            for i, j in itertools.combinations(range(C), 2):
                x, y = blk[:, i].copy(), blk[:, j].copy()
                old = np.abs(x).sum() ** 2 + np.abs(y).sum() ** 2
                cst, rx, ry = _pair(x, y)
                if cst < old - tol:
                    blk[:, i] = rx; blk[:, j] = ry; ch += 1
        log(f"  givens sweep {sw + 1}: changed {ch} lambda_H2 {lam2(P):.12f}")
        if not ch:
            break
    return P[:, :-1, :].copy(), P[:, -1, :].copy()


# ---------------------------------------------------------------- augmented-Lagrangian L-BFGS-B refit
def _targets(err_margin, gap_margin):
    return ERROR_1_THRESHOLD - err_margin, ERROR_2_THRESHOLD - err_margin, E_GAP_FLOOR + gap_margin


def project(model, w, h, err_margin=3e-11, gap_margin=2e-10, steps=6, log=print):
    """Gauss-Newton projection onto {error_1 <= t1, error_2 <= t2, E_gap >= tg} (active rows only)."""
    t1, t2, tg = _targets(err_margin, gap_margin)
    w = torch.tensor(w); h = torch.tensor(h)
    for _ in range(steps):
        w.requires_grad_(True); h.requires_grad_(True)
        m = model.metrics(w, h)
        c = torch.stack([m["error_1"] - t1, m["error_2"] - t2, tg - m["E_gap"]])
        act = [i for i in range(3) if float(c[i]) > -1e-13]
        if all(float(c[i]) <= 0 for i in range(3)):
            break
        J = []
        for i in act:
            gw, gh = torch.autograd.grad(c[i], (w, h), retain_graph=True)
            J.append(torch.cat([gw.reshape(-1), gh.reshape(-1)]))
        J = torch.stack(J)
        cv = torch.stack([c[i] for i in act]).detach() + 2e-13
        dx = -J.T @ torch.linalg.solve(J @ J.T, cv)
        with torch.no_grad():
            w = (w + dx[:w.numel()].reshape(w.shape)).detach()
            h = (h + dx[w.numel():].reshape(h.shape)).detach()
    with torch.no_grad():
        m = model.metrics(w, h)
    ok = float(m["error_1"]) <= t1 and float(m["error_2"]) <= t2 and float(m["E_gap"]) >= tg
    return w.detach().numpy().copy(), h.detach().numpy().copy(), float(m["lambda_eff"]), ok


def refit(model: FastModel, w0, h0, *, err_margin=3e-11, gap_margin=2e-10, outer=6, inner=300,
          rho0=1e6, rho_max=1e7, state=None, e2_ref=None, log=print):
    """min lambda_eff s.t. error_1, error_2 <= 0.02 - err_margin, E_gap >= floor + gap_margin.
    PHR augmented Lagrangian; |x| split as x = p - n (p, n >= 0) so that L-BFGS-B sees a smooth
    objective with bounds (the Givens gauge leaves many exact zeros, where |x| is not differentiable).
    After each outer step the iterate is projected (Gauss-Newton) onto the feasible set."""
    t1, t2, tg = _targets(err_margin, gap_margin)
    state = {} if state is None else state
    mu = state.get("mu", np.array([0.0, 40.0, 17.0]))
    rho = state.get("rho", rho0)
    nw, nh = w0.size, h0.size
    x = np.r_[np.maximum(w0.ravel(), 0), np.maximum(-w0.ravel(), 0),
              np.maximum(h0.ravel(), 0), np.maximum(-h0.ravel(), 0)].astype(np.float64)
    bounds = [(0, None)] * x.size

    def split(xv):
        xt = torch.tensor(xv, requires_grad=True)
        w = (xt[:nw] - xt[nw:2 * nw]).reshape(w0.shape)
        h = (xt[2 * nw:2 * nw + nh] - xt[2 * nw + nh:]).reshape(h0.shape)
        return xt, w, h

    def cons(m):
        return torch.stack([(m["error_1"] - t1) / 0.02, (m["error_2"] - t2) / 0.02, (tg - m["E_gap"]) / 4.0])

    if e2_ref is not None:
        model.set_ref(w0, e2_ref)
    with torch.no_grad():
        m0 = model.metrics(torch.tensor(w0), torch.tensor(h0), refresh_assign=True)
    best = (float(m0["lambda_eff"]), w0.copy(), h0.copy())
    for it in range(outer):
        mut = torch.tensor(mu)

        def fg(xv):
            xt, w, h = split(xv)
            m = model.metrics(w, h)
            c = cons(m)
            pen = (torch.clamp(mut + rho * c, min=0) ** 2 - mut ** 2).sum() / (2 * rho)
            lam_h2_split = 0.25 * (((xt[:nw] + xt[nw:2 * nw]).reshape(w0.shape).sum(dim=1)
                                    + (xt[2 * nw:2 * nw + nh] + xt[2 * nw + nh:]).reshape(h0.shape)) ** 2).sum()
            # replace the |.| Lambda_2 by the split form (equal when p*n = 0, an upper bound otherwise)
            lam = m["Lambda"] - 0.25 * ((w.abs().sum(dim=1) + h.abs()) ** 2).sum() + lam_h2_split
            lam_eff = torch.sqrt(m["E_gap"] * (2 * lam - m["E_gap"]))
            L = lam_eff + pen
            L.backward()
            return float(L.detach()), xt.grad.numpy().copy()

        t0 = time.time()
        r = minimize(fg, x, jac=True, method="L-BFGS-B", bounds=bounds,
                     options=dict(maxiter=inner, maxcor=30, ftol=1e-16, gtol=1e-14))
        x = r.x
        _, w, h = split(x)
        w = w.detach().numpy().copy(); h = h.detach().numpy().copy()
        with torch.no_grad():
            m = model.metrics(torch.tensor(w), torch.tensor(h), refresh_assign=True)
            c = cons(m).numpy()
        mu = np.maximum(0, mu + rho * c)
        viol = float(np.max(np.maximum(c, 0)))
        wp, hp, lp, ok = project(model, w, h, err_margin, gap_margin)
        if ok and lp < best[0]:
            best = (lp, wp, hp)
        log(f" AL outer {it}: lam_eff {float(m['lambda_eff']):.10f} err1 {float(m['error_1']):.13f} "
            f"err2 {float(m['error_2']):.13f} gap {float(m['E_gap']):.10f} viol {viol:.2e} proj {lp:.10f} {ok} "
            f"mu {np.round(mu, 3)} rho {rho:.1e} nit {r.nit} best {best[0]:.10f} {time.time() - t0:.0f}s")
        if viol > 1e-5:
            rho = min(rho * 4, rho_max)
    state["mu"], state["rho"] = mu, rho
    return best[1], best[2], best[0]
