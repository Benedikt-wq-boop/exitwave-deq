"""Data-only anchors psi0 (Definition 2.1 needs psi0 to be independent of Phi).

All functions take the NORMALISED intensities gt = g_tilde / max(g_tilde) (Remark 5.2), shape (B, K, N).
Gerchberg-Saxton assumes |w_j| = 1, so that A^H A = K I (Lemma 6.1).
"""
import math
import torch


@torch.no_grad()
def spectral_opt(m, gt, iters=500, tol=1e-12, seed=0):
    """Preprocessed spectral estimate (Definition 6.2): leading eigenvector of
    A^H diag(T(y)) A + K/(sqrt(K)-1) I with T(y) = (y-1)/(y+sqrt(K)-1), y = gt/mean(gt)."""
    op, K = m.op, m.op.K
    assert K >= 2
    y = gt / gt.mean(dim=(1, 2), keepdim=True)
    T = (y - 1) / (y + math.sqrt(K) - 1)
    shift = K / (math.sqrt(K) - 1)
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(gt.shape[0], op.N, generator=gen, dtype=torch.float64).to(op.w.dtype)
    v = v / v.norm(dim=1, keepdim=True)
    for _ in range(iters):
        vn = op.AH(T * op.A(v)) + shift * v
        vn = vn / vn.norm(dim=1, keepdim=True)
        done = (vn - v).norm(dim=1).max() < tol
        v = vn
        if done:
            break
    scale = torch.sqrt(op.N * gt.sum(dim=(1, 2)) / op.fro2)      # m0 of Section 4.1
    return m.phase_normalise(scale[:, None] * v)


@torch.no_grad()
def flat_start(m, gt):
    """Constant real-space wave with matched energy, in the Fourier coordinates used by A.
    Use for (weak) phase objects, where spectral estimates fail (docs/notes/distribution_robustness.md)."""
    op = m.op
    scale = torch.sqrt(gt.sum(dim=(1, 2)) / (op.K * op.N))
    psi = torch.zeros(gt.shape[0], op.N, dtype=op.w.dtype)
    psi[:, 0] = scale * math.sqrt(op.N)
    return psi


@torch.no_grad()
def gerchberg_saxton(m, gt, psi, iters):
    """psi <- (1/K) A^H( sqrt(gt) * sgn(A psi) ) (Definition 6.3). Monotone in the amplitude misfit (Prop. 6.5)."""
    op = m.op
    amp = gt.sqrt()
    for _ in range(iters):
        a = op.A(psi)
        sgn = torch.where(a.abs() > 0, a / a.abs().clamp_min(1e-300), torch.ones_like(a))
        psi = op.AH(amp * sgn) / op.K
    return psi


def make_anchor(m, gt, start="spectral_opt", gs_iters=50):
    """psi0 = Q(GS^T(start)). start in {'spectral', 'spectral_opt', 'flat'}; 'spectral' is Section 4.1."""
    if start == "spectral":
        d = m.hp.delta
        g = torch.sqrt(gt + d * d) - d
        p = m.spectral_init(g)
    elif start == "spectral_opt":
        p = spectral_opt(m, gt)
    elif start == "flat":
        p = flat_start(m, gt)
    else:
        raise ValueError(start)
    return m.phase_normalise(gerchberg_saxton(m, gt, p, gs_iters))
