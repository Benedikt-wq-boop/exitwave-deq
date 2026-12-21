"""2D forward operator and full-size image generation (open task 1).  Run:  pytest -q tests"""
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from exitwave import ExitWaveDEQ, ForwardOp, Hyper, make_anchor, rel_err
from exitwave.problems import phase_factors, phase_factors_2d, full_size_images, to_real_space, sample, CT

torch.set_default_dtype(torch.float64)
n, K, B = 16, 8, 3          # n = 8 is too small: the 2D chirp has too little phase diversity (anchor err ~0.8)
N = n * n


def test_2d_operator_equals_dense_kronecker_dft():
    """A_j = F2^{-1} diag(vec w_j) with F2 = F (x) F (row-major flattening, unitary)."""
    w = phase_factors_2d(n, K)
    op = ForwardOp(w)
    F = torch.fft.fft(torch.eye(n, dtype=CT), norm="ortho")
    F2inv = torch.kron(F, F).mH
    x = torch.randn(B, N, dtype=CT)
    ref = torch.stack([(x * w[j].reshape(N)) @ F2inv.T for j in range(K)], 1)
    assert torch.allclose(op.A(x), ref, atol=1e-12)


def test_2d_adjoint_and_gram_matrix():
    """<A x, y> = <x, A^H y> and Lemma 6.1 (A^H A = K I) in 2D."""
    op = ForwardOp(phase_factors_2d(n, K))
    x = torch.randn(B, N, dtype=CT)
    y = torch.randn(B, K, N, dtype=CT)
    lhs = (op.A(x).conj() * y).sum()
    rhs = (x.conj() * op.AH(y)).sum()
    assert abs(lhs - rhs).item() < 1e-12 * abs(lhs).item()
    assert torch.allclose(op.AH(op.A(x)), K * x, atol=1e-12)
    assert abs(op.norm2 - K) < 1e-12 and abs(op.fro2 - K * N) < 1e-9


def test_phase_factors_2d_is_separable_1d_chirp():
    w1, w2 = phase_factors(n, K), phase_factors_2d(n, K)
    k = torch.fft.fftfreq(n, d=1.0 / n)
    dfs = torch.linspace(0, 1, K)
    direct = torch.exp(1j * math.pi * dfs[:, None, None] * (k[:, None] ** 2 + k[None, :] ** 2) / n)
    assert torch.allclose(w2, direct.to(CT), atol=1e-12)
    assert torch.allclose(w2[:, :, 0], w1, atol=1e-12)


def test_full_size_images_subsample_exactly_to_model():
    """images[j, ::s, ::s] == |A_j psi|^2 and the real-space wave on the coarse nodes is unchanged."""
    M = 4 * n
    psi = sample("gaussian", 2, N, seed=4)
    op = ForwardOp(phase_factors_2d(n, K))
    model = op.A(psi).abs() ** 2
    for b in range(2):
        img = full_size_images(psi[b], n, M, K)
        assert img.shape == (K, M, M)
        sub = img[:, :: M // n, :: M // n].reshape(K, N)
        assert torch.allclose(sub, model[b], rtol=1e-11, atol=1e-13)
    # defocus 0 gives the exit-wave modulus; compare on the coarse nodes
    img0 = full_size_images(psi[0], n, M, K)[0, :: M // n, :: M // n]
    assert torch.allclose(img0, to_real_space(psi[:1], n)[0].abs() ** 2, rtol=1e-11, atol=1e-13)


def test_2d_layer_contraction_vjp_and_certificate():
    """The dimension-agnostic machinery (Picard, closed-form VJP, Theorem 3.4 certificate) holds in 2D."""
    op = ForwardOp(phase_factors_2d(n, K))
    psi = sample("gaussian", B, N, seed=3)
    m = ExitWaveDEQ(op, Hyper(nu=0.01))
    g, _, t = m.prepare(op.A(psi).abs() ** 2, psi)
    gt = (g + m.hp.delta) ** 2 - m.hp.delta ** 2
    psi0 = make_anchor(m, gt)
    assert rel_err(psi0, t) < 0.05
    g_ = torch.Generator().manual_seed(5)
    X = torch.randn(N, N, generator=g_, dtype=torch.float64) + 1j * torch.randn(N, N, generator=g_, dtype=torch.float64)
    Phi, _ = torch.linalg.qr(X.to(CT))
    ps, _, _ = m.solve(Phi, g, psi0)
    assert ((m.layer(ps, Phi, g, psi0) - ps).norm(dim=1) <= 1e-9 * psi0.norm(dim=1)).all()
    lin = m.linearise(ps, Phi, g, psi0)
    r, s = ps - t, ps - t
    for _ in range(2):
        r = m.JpsiT(r, lin, Phi)
        s = s + r
    s_ag = m.neumann_autograd(ps, Phi, g, psi0, t, 2)
    assert ((s - s_ag).norm() / s.norm()).item() < 1e-10
    rr, ss = ps - t, ps - t
    for _ in range(300):
        rr = m.JpsiT(rr, lin, Phi)
        ss = ss + rr
    S_ex = m.tangent(ss, lin, Phi)
    for order in range(4):
        S, eps, _ = m.direction(ps, Phi, g, psi0, t, order)
        assert (S - S_ex).norm().item() <= eps * (1 + 1e-9)
