"""Fast exact DF-THC metric model for fixed angle words (our own code, numpy + torch CPU).

Re-expresses the official verifier's closed form (data/verifiers/dfthcsos/scoreinfra/dfthc_math.py)
without the N^4 tensor:

  X^(rho c) = U_rho^T diag(w_rho[:, c]) U_rho          (U_rho: B x N unit rows decoded from the words)
  <X^(rho c), X^(sig d)> = (w_rho^T M_rs w_sig)[c, d],  M_rs = (U_rho U_sig^T)**2 (elementwise)
  <X (x) X, T> = w_rho[:, c]^T K_rho w_rho[:, c],       K_rho[b,b'] = (bb|b'b') + (s_b + s_b')/2, s_b = u_b^T S u_b
  error_2^2 = sum_{rho,sig} ||w_rho^T M_rs w_sig||_F^2 - 2 sum_rho tr(w_rho^T K_rho w_rho) + ||T||_F^2

Parameters are the stored arrays: w = npz `W` (R,B,C) and h = npz `H2_I` (R,C) (= native W + sum_b w).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data" / "verifiers"))
from dfthcsos.verify import (  # noqa: E402
    load_inputs, evaluate_words, E_GAP_FLOOR, LAMBDA_FLOOR, ERROR_1_THRESHOLD, ERROR_2_THRESHOLD)
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors  # noqa: E402

torch.set_default_dtype(torch.float64)


class FastModel:
    def __init__(self, inputs, words, edges, brot):
        ref = inputs.ref
        N = inputs.num_orbitals
        R, B, C = inputs.w.shape
        self.N, self.R, self.B, self.C = N, R, B, C
        self.eta = int(ref["electrons"])
        self.ecore, self.energy_upper = float(ref["ecore"]), float(inputs.energy_upper)
        self.beta_1 = float(inputs.beta_1)
        u_all = reconstruct_u_vectors(np.asarray(words) / (1 << (brot - 1)), edges)
        u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
        self.one_body = torch.tensor(u_all[:N])
        U = u_all[N:].reshape(R, B, N)
        self.U = torch.tensor(U)
        oei, tei = np.asarray(ref["oei"], float), np.asarray(ref["tei"], float)
        S = np.asarray(inputs.S, float)
        h1_thc = oei - 0.5 * np.einsum("prrq->pq", tei)
        self.h1_thc = torch.tensor(h1_thc)
        self.S = torch.tensor(S)
        self.base_h1p = torch.tensor(h1_thc - 0.5 * self.eta * S + self.beta_1 * np.eye(N))
        # ||T||^2, T = tei + S(x)I/2 + I(x)S/2 on the diagonal pairs
        d = np.arange(N)
        trS = np.trace(S)
        # exact: ||tei + A||^2 = ||tei||^2 + 2<tei,A> + ||A||^2, A = 0.5(S x I + I x S)
        tA = 0.5 * (np.einsum("pqrr,pq->", tei, S) + np.einsum("ppqr,qr->", tei, S))
        AA = 0.25 * (N * np.sum(S * S) * 1.0 + N * np.sum(S * S) + 2 * trS * trS)
        # ||S x I||^2 = sum_pq S_pq^2 * sum_rs I_rs^2 = N ||S||^2 ; <SxI, IxS> = tr(S)^2
        self.T2 = float(np.sum(tei * tei) + 2 * tA + AA)
        # K_rho and M_rs
        K = np.empty((R, B, B))
        for r in range(R):
            Ur = U[r]
            Pr = np.einsum("bp,bq->bpq", Ur, Ur).reshape(B, N * N)
            K[r] = Pr @ tei.reshape(N * N, N * N) @ Pr.T
            s = np.einsum("bp,pq,bq->b", Ur, S, Ur)
            K[r] += 0.5 * (s[:, None] + s[None, :])
        self.K = torch.tensor(K)
        G = np.einsum("rbp,scp->rsbc", U, U)
        self.M = torch.tensor(G * G)  # (R, R, B, B)
        self.assign = None
        self.ref = None

    def set_ref(self, w0, e2_official):
        """Evaluate error_2^2 as e2(ref)^2 + exact difference terms (no large cancellation): the direct
        form gg - 2 kt + ||T||^2 cancels ~1e4 down to 4e-4 and is noisy at 1e-12, which breaks line searches."""
        w0 = torch.as_tensor(np.asarray(w0, np.float64))
        A0 = torch.einsum("rbc,rsbe,sed->rcsd", w0, self.M, w0)
        self.ref = (w0, A0, float(e2_official) ** 2)

    def metrics(self, w, h, refresh_assign=False):
        U = self.U
        Wn = h - w.sum(dim=1)                                    # native W (R, C)
        v = torch.einsum("rbc,rc->rb", w, Wn)
        h1p = self.base_h1p - torch.einsum("rbp,rb,rbq->pq", U, v, U)
        eig, vec = torch.linalg.eigh(h1p)
        if self.assign is None or refresh_assign:
            ov = (self.one_body @ vec).abs().detach().numpy()
            qi, ii = linear_sum_assignment(-ov)
            self.assign = (torch.as_tensor(qi), torch.as_tensor(ii))
        qi, ii = self.assign
        matched = torch.empty_like(eig)
        matched[qi] = eig[ii]
        h1q = torch.einsum("j,jp,jq->pq", matched, self.one_body, self.one_body)
        error_1 = torch.linalg.norm(h1q - h1p)
        # error_2
        if self.ref is None:
            A = torch.einsum("rbc,rsbe,sed->rcsd", w, self.M, w)
            gg = (A * A).sum()
            kt = torch.einsum("rbc,rbe,rec->", w, self.K, w)
            e2sq = gg - 2 * kt + self.T2
        else:
            w0, A0, e0 = self.ref
            dw = w - w0
            dA = torch.einsum("rbc,rsbe,sed->rcsd", dw, self.M, w) + torch.einsum("rbc,rsbe,sed->rcsd", w0, self.M, dw)
            dgg = (dA * (2 * A0 + dA)).sum()
            dkt = torch.einsum("rbc,rbe,rec->", dw, self.K, w + w0)   # K symmetric
            e2sq = e0 + dgg - 2 * dkt
        error_2 = torch.sqrt(torch.clamp(e2sq, min=0.0))
        lam_h1 = eig.abs().sum()
        lam_h2 = 0.25 * ((w.abs().sum(dim=1) + h.abs()) ** 2).sum()
        Lambda = lam_h1 + lam_h2
        E_SOS = self.ecore - self.eta * self.beta_1 - (lam_h1 - eig.sum()) - 0.5 * (Wn ** 2).sum()
        E_gap = self.energy_upper - E_SOS
        lam_eff = torch.sqrt(torch.clamp(E_gap * (2 * Lambda - E_gap), min=1e-12))
        return dict(error_1=error_1, error_2=error_2, Lambda=Lambda, E_gap=E_gap, lambda_eff=lam_eff)


def official(inputs, words, edges, brot, w, h):
    params = {k: np.asarray(v) for k, v in inputs.params.items()}
    params["W"] = np.asarray(w, dtype=np.float64)
    params["H2_I"] = np.asarray(h, dtype=np.float64)
    m = evaluate_words(load_inputs(params), words, edges, brot)
    return m


def gates_ok(m):
    return bool(m["error_1"] <= ERROR_1_THRESHOLD and m["error_2"] <= ERROR_2_THRESHOLD and m["gap_in_domain"]
                and m["E_gap"] > E_GAP_FLOOR and m["Lambda"] > LAMBDA_FLOOR and np.isfinite(m["lambda_eff"]))
