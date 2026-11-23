"""inv_decode.wordfit KMX OP [A] -- least-squares fit of T = 2^A / sqrt(n) on the wire bits at op OP over 300k inputs
(own code). A clean binary register shows as power-of-two weights with a residual of a few units; prints the weights
as log2 and the residual."""
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from gen_invsqrt.tests.sim import Sim, parse, MAXX

def state(kmx, op):
    ops, _ = parse(Path(kmx).read_text().split('\n'))
    S = Sim(ops, seed=1, phase=False)
    for i in range(op):
        S.step(i)
    return np.unpackbits(S.q.view(np.uint8), axis=1, bitorder='little')[:, :MAXX].astype(bool)

def fit(P, T, nsamp=300000, seed=1):
    s = np.random.default_rng(seed).choice(P.shape[1], min(nsamp, P.shape[1]), replace=False)
    live = [w for w in range(P.shape[0]) if P[w].any() and not P[w].all()]
    F = np.vstack([P[w, s].astype(np.float64) for w in live] + [np.ones(len(s))]).T
    c, *_ = np.linalg.lstsq(F, T[s], rcond=None)
    r = T[s] - F @ c
    return {w: c[i] for i, w in enumerate(live)}, c[-1], float(np.sqrt((r ** 2).mean())), float(np.abs(r).max())

if __name__ == '__main__':
    kmx, op = sys.argv[1], int(sys.argv[2]); A = int(sys.argv[3]) if len(sys.argv) > 3 else 36
    x = np.arange(1, MAXX + 1, dtype=np.int64); n = x.copy()
    while (m := n < (1 << 20)).any():
        n[m] <<= 2
    W, c0, rms, mx = fit(state(kmx, op), 2.0 ** A / np.sqrt(n.astype(np.float64)))
    print(f'rms {rms:.3f} max {mx:.3f} const {c0:.6g}')
    print(' '.join(f'q{w}:{np.log2(abs(c)):+.2f}' for w, c in sorted(W.items(), key=lambda t: -abs(t[1])) if abs(c) > 0.5))
