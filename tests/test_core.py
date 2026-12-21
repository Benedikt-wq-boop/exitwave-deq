"""Correctness checks that every change must keep passing.  Run:  pytest -q   (about 20 s on a laptop CPU)."""
import math
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from exitwave import ExitWaveDEQ, ForwardOp, Hyper, make_anchor, gerchberg_saxton, spectral_opt, train, rel_err
from exitwave.problems import phase_factors, sample, random_unitary, CT

torch.set_default_dtype(torch.float64)
N, K, B = 64, 4, 4


def setup(smooth=True, nu=0.01, kind="gaussian", Phi=None):
    op = ForwardOp(phase_factors(N, K))
    psi = sample(kind, B, N, seed=3)
    m = ExitWaveDEQ(op, Hyper(nu=nu, smooth=smooth))
    g, _, t = m.prepare(op.A(psi).abs() ** 2, psi)
    gt = (g + m.hp.delta) ** 2 - m.hp.delta ** 2
    psi0 = make_anchor(m, gt)
    Phi = random_unitary(N, 5) if Phi is None else Phi
    return m, g, gt, psi0, t, Phi


def cos(a, b):
    return ((a.conj() * b).real.sum() / (a.norm() * b.norm())).item()


def test_gram_matrix():
    """Lemma 6.1: A^H A = K I for |w| = 1."""
    op = ForwardOp(phase_factors(N, K))
    x = torch.randn(3, N, dtype=CT)
    assert torch.allclose(op.AH(op.A(x)), K * x, atol=1e-12)
    assert abs(op.norm2 - K) < 1e-12


@pytest.mark.parametrize("smooth", [True, False])
def test_contraction_and_fixed_point(smooth):
    m, g, gt, psi0, t, Phi = setup(smooth)
    assert m.c < 1
    psi, it, err = m.solve(Phi, g, psi0)
    res = (m.layer(psi, Phi, g, psi0) - psi).norm(dim=1)
    assert (res <= 1e-9 * psi0.norm(dim=1)).all()
    assert (psi.norm(dim=1) <= m.rho / (m.rho - m.L_S) * psi0.norm(dim=1) + 1e-12).all()   # B_star


@pytest.mark.parametrize("smooth", [True, False])
def test_closed_form_vjp_equals_autograd(smooth):
    m, g, gt, psi0, t, Phi = setup(smooth)
    psi, _, _ = m.solve(Phi, g, psi0)
    lin = m.linearise(psi, Phi, g, psi0)
    r, s = psi - t, psi - t
    for _ in range(2):
        r = m.JpsiT(r, lin, Phi)
        s = s + r
    s_ag = m.neumann_autograd(psi, Phi, g, psi0, t, 2)
    assert ((s - s_ag).norm() / s.norm()).item() < 1e-10


def test_exact_gradient_equals_unrolled_backprop():
    m, g, gt, psi0, t, Phi = setup()
    psi_s, it, _ = m.solve(Phi, g, psi0)
    P = Phi.clone().requires_grad_(True)
    psi = psi0.clone()
    for _ in range(it + 40):
        psi = m.layer(psi, P, g, psi0)
    L = m.loss(psi, t)[0]
    (G,) = torch.autograd.grad(L, P)
    S_bp = 0.5 * (Phi.mH @ G - G.mH @ Phi)
    with torch.no_grad():
        lin = m.linearise(psi_s, Phi, g, psi0)
        r, s = psi_s - t, psi_s - t
        for _ in range(300):
            r = m.JpsiT(r, lin, Phi)
            s = s + r
        S_ex = m.tangent(s, lin, Phi)
    assert abs(abs(cos(S_bp, S_ex)) - 1) < 1e-8
    assert abs((S_bp.norm() / S_ex.norm()).item() - 1) < 1e-6


@pytest.mark.parametrize("smooth", [True, False])
def test_mbar_bounds_parameter_jacobian(smooth):
    """Lemma 3.17(iii) / Lemma 6.7: ||J_Phi^T y|| <= Mbar ||y|| per sample."""
    m, g, gt, psi0, t, Phi = setup(smooth)
    psi, _, _ = m.solve(Phi, g, psi0)
    lin = m.linearise(psi, Phi, g, psi0)
    for b in range(B):
        lb = {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B else v) for k, v in lin.items()}
        for s in range(20):
            y = torch.randn(1, N, dtype=CT, generator=torch.Generator().manual_seed(s))
            assert m.tangent(y, lb, Phi).norm().item() <= lb["Mbar"].item() * y.norm().item() * (1 + 1e-12)


def test_kernel_direction():
    """Lemma 3.10: J_Phi^T (i u) = 0 with u = u(psi*)."""
    m, g, gt, psi0, t, Phi = setup()
    psi, _, _ = m.solve(Phi, g, psi0)
    lin = m.linearise(psi, Phi, g, psi0)
    us = m.u_sig(psi, g, psi0)[0]
    n = 1j * us / us.norm(dim=1, keepdim=True)
    assert m.tangent(n, lin, Phi).norm().item() < 1e-12


def test_certificate_is_valid():
    """Theorem 3.4: eps_hat_n >= ||S_n - S_exact|| for every order n (batch average, Lemma 6.8)."""
    m, g, gt, psi0, t, Phi = setup()
    psi, _, _ = m.solve(Phi, g, psi0)
    lin = m.linearise(psi, Phi, g, psi0)
    r0 = psi - t
    rr, ss = r0.clone(), r0.clone()
    for _ in range(300):
        rr = m.JpsiT(rr, lin, Phi)
        ss = ss + rr
    S_ex = m.tangent(ss, lin, Phi)
    for n in range(6):
        S, eps, _ = m.direction(psi, Phi, g, psi0, t, n)
        assert (S - S_ex).norm().item() <= eps * (1 + 1e-9)


def test_gerchberg_saxton_monotone_and_bounded():
    """Proposition 6.5."""
    m, g, gt, psi0, t, Phi = setup()
    amp = gt.sqrt()
    psi = spectral_opt(m, gt)
    F_prev = None
    bound = (gt.sum(dim=(1, 2)) / K).sqrt()
    for _ in range(30):
        psi = gerchberg_saxton(m, gt, psi, 1)
        F = 0.5 * (m.op.A(psi).abs() - amp).pow(2).sum(dim=(1, 2))
        if F_prev is not None:
            assert (F <= F_prev * (1 + 1e-12) + 1e-15).all()
        F_prev = F
        assert (psi.norm(dim=1) <= bound * (1 + 1e-12)).all()


def test_anchor_quality_gaussian():
    """Regression guard for the Chapter 6 anchor (N = 64 here, so the bound is loose)."""
    op = ForwardOp(phase_factors(N, 8))
    psi = sample("gaussian", 8, N, seed=7)
    m = ExitWaveDEQ(op, Hyper(nu=0.01))
    g, _, t = m.prepare(op.A(psi).abs() ** 2, psi)
    gt = (g + m.hp.delta) ** 2 - m.hp.delta ** 2
    assert rel_err(make_anchor(m, gt), t) < 0.05


def test_training_decreases_loss_and_stays_unitary():
    m, g, gt, psi0, t, _ = setup()
    Phi, hist = train(m, g, psi0, t, iters=5)
    losses = [h["loss"] for h in hist]
    assert all(b <= a + 1e-15 for a, b in zip(losses, losses[1:]))
    assert all(h["status"] == "step" for h in hist)
    assert (Phi.mH @ Phi - torch.eye(N, dtype=CT)).norm().item() < 1e-10
