"""Own starting point for the chem weight fit (no public W / H2_I): Gram least squares + PSD truncation.

For fixed words (U_rho), error_2^2 = sum_{rho,sig} tr(M_sr Q_r M_rs Q_s) - 2 sum_rho tr(K_rho Q_rho) + ||T||^2
with Q_rho = w_rho w_rho^T (B x B, PSD, rank <= C) and M_rs = (U_r U_s^T)**2, K as in model.py. Dropping the
PSD / rank constraint makes it a linear least-squares problem in the Q's, solved here by conjugate gradients;
each Q_rho is then cut to its C largest non-negative eigenpairs, w_rho = V sqrt(lambda). The native column
weights start at zero (H2_I = sum_b w). The augmented-Lagrangian refit (fit.refit) then takes over.
"""
from __future__ import annotations

import numpy as np
import torch


def gram_ls_init(M, C: int, iters: int = 400, tol: float = 1e-10, log=print):
    """M: model.FastModel. Returns (w (R,B,C), h (R,C)) as numpy float64."""
    Mrs = M.M          # (R, R, B, B)
    K = M.K            # (R, B, B)
    R, B = K.shape[0], K.shape[1]

    def op(Q):         # (R,B,B) -> sum_s M_rs Q_s M_sr
        return torch.einsum("rsab,sbc,rsdc->rad", Mrs, Q, Mrs)

    Q = torch.zeros_like(K)
    r = K - op(Q)
    p = r.clone()
    rr = (r * r).sum()
    b2 = (K * K).sum()
    for it in range(iters):
        Ap = op(p)
        alpha = rr / (p * Ap).sum()
        Q = Q + alpha * p
        r = r - alpha * Ap
        rr2 = (r * r).sum()
        if it % 50 == 0:
            log(f"  gram-ls cg {it}: rel residual {float(torch.sqrt(rr2 / b2)):.3e}")
        if rr2 < tol * tol * b2:
            break
        p = r + (rr2 / rr) * p
        rr = rr2
    Q = 0.5 * (Q + Q.transpose(1, 2))
    w = np.zeros((R, B, C))
    for i in range(R):
        ev, V = np.linalg.eigh(Q[i].numpy())
        idx = np.argsort(ev)[::-1][:C]
        lam = np.clip(ev[idx], 0.0, None)
        w[i] = V[:, idx] * np.sqrt(lam)[None, :]
    h = w.sum(axis=1)  # native weights 0
    return w, h
