"""Synthetic test problems (1D, and 2D images via phase_factors_2d / full_size_images). Everything is complex128."""
import math
import torch

CT = torch.complex128


def phase_factors(N, K, dfmax=1.0):
    """w_{j,k} = exp(i pi Delta f_j N f_k^2), Delta f_j evenly spaced in [0, dfmax], |w| = 1 (assumption (I2))."""
    f = torch.fft.fftfreq(N)
    dfs = torch.linspace(0, dfmax, K)
    return torch.stack([torch.exp(1j * math.pi * float(df) * N * f ** 2) for df in dfs]).to(CT)


def phase_factors_2d(n, K, dfmax=1.0):
    """2D defocus factors on an n x n grid: the 1D chirp of phase_factors along both axes,
    w_{j,(kx,ky)} = exp(i pi Delta f_j (kx^2 + ky^2) / n)  (kx, ky integer frequency indices), |w| = 1.
    Shape (K, n, n); use with ForwardOp, which then acts on flattened (B, n*n) coefficients."""
    w = phase_factors(n, K, dfmax)
    return w[:, :, None] * w[:, None, :]


@torch.no_grad()
def full_size_images(psi, n, M, K, dfmax=1.0):
    """K defocus images of ONE exit wave on an M x M detector (M a multiple of n).  Returns (K, M, M) float64.

    psi (n*n,) are the Fourier coefficients of a wave whose spectrum lies in the n x n lowest frequencies
    (objective aperture).  The defocus chirp of the M-grid, exp(i pi Delta f_j |k|^2 / n), coincides with the
    n-grid chirp on that aperture, so psi * w_j is computed there, zero-padded to M x M and scaled by M/n (the
    real-space wave on the coarse nodes x = (M/n) m is then unchanged).  Consequently
        images[j, ::M//n, ::M//n] == |A_j psi|^2   (A = ForwardOp(phase_factors_2d(n, K)))   exactly,
    i.e. the n x n reconstruction model is exact for the stride-sampled detector pixels.  Memory O(K M^2)."""
    assert M % n == 0
    w = phase_factors_2d(n, K, dfmax)
    idx = (torch.fft.fftfreq(n, d=1.0 / n).round().long()) % M           # signed indices -> positions on M grid
    big = torch.zeros(M, M, dtype=CT)
    out = torch.empty(K, M, M, dtype=torch.float64)
    p = psi.reshape(n, n) * (M / n)
    for j in range(K):
        big[idx[:, None], idx[None, :]] = p * w[j]
        out[j] = torch.fft.ifft2(big, norm="ortho").abs() ** 2
    return out


KINDS_2D = ("gaussian", "uniform_phase", "uniform_box", "student_t3", "sparse_identity", "sparse_dict",
            "weak_phase_object")


def sample_2d(kind, B, n, seed=1, Phi0=None, sparsity=0.1, phase=0.5, corr=8.0):
    """Exit waves on the n x n grid as row-major Fourier coefficients (B, n*n), i.e. band-limited to the n x n
    aperture used by full_size_images.  Kinds (KINDS_2D):
      gaussian, uniform_phase, sparse_identity, sparse_dict : as `sample` with N = n^2 (same random numbers)
      uniform_box        : Re, Im ~ U[-1, 1]
      student_t3         : Re, Im ~ Student-t with 3 degrees of freedom (heavy tails)
      weak_phase_object  : real space exp(i * phase * phi), phi smooth Gaussian field (correlation ~ n/corr
                           frequencies kept), std 1.  Needs anchor 'flat' and a wide defocus range (findings §8).
    """
    N = n * n
    g = torch.Generator().manual_seed(seed)
    if kind == "uniform_box":
        return ((2 * torch.rand(B, N, generator=g) - 1) + 1j * (2 * torch.rand(B, N, generator=g) - 1)).to(CT)
    if kind == "student_t3":                       # t = Z / sqrt(chi2_3 / 3), seeded
        t = lambda: torch.randn(B, N, generator=g) / torch.sqrt((torch.randn(3, B, N, generator=g) ** 2).mean(0))
        return (t() + 1j * t()).to(CT)
    if kind == "weak_phase_object":
        x = torch.randn(B, n, n, generator=g)
        k = torch.fft.fftfreq(n, d=1.0 / n)
        filt = torch.exp(-(k[:, None] ** 2 + k[None, :] ** 2) / corr ** 2)
        phi = torch.fft.ifft2(torch.fft.fft2(x) * filt).real
        phi = phi / phi.std(dim=(1, 2), keepdim=True)
        return torch.fft.fft2(torch.exp(1j * phase * phi), norm="ortho").reshape(B, N).to(CT)
    return sample(kind, B, N, seed=seed, Phi0=Phi0, sparsity=sparsity)


def to_real_space(psi, n):
    """Fourier coefficients (B, n*n) -> exit wave on the n x n spatial nodes (B, n, n)."""
    return torch.fft.ifft2(psi.reshape(-1, n, n), norm="ortho")


def sample(kind, B, N, seed=1, Phi0=None, sparsity=0.1):
    """Exit waves psi (B, N) in the coordinates on which A acts (Fourier coefficients)."""
    g = torch.Generator().manual_seed(seed)
    cn = lambda: ((torch.randn(B, N, generator=g) + 1j * torch.randn(B, N, generator=g)) / math.sqrt(2)).to(CT)
    if kind == "gaussian":
        return cn()
    if kind == "uniform_phase":
        return torch.exp(2j * math.pi * torch.rand(B, N, generator=g)).to(CT)
    if kind == "sparse_identity":
        return cn() * (torch.rand(B, N, generator=g) < sparsity)
    if kind == "sparse_dict":
        assert Phi0 is not None
        return (cn() * (torch.rand(B, N, generator=g) < sparsity)) @ Phi0.T
    if kind == "weak_phase_object":
        x = torch.randn(B, N, generator=g)
        k = torch.fft.fftfreq(N)
        phi = torch.fft.ifft(torch.fft.fft(x) * torch.exp(-(k * N / 8.0) ** 2)).real
        phi = phi / phi.std(dim=1, keepdim=True)
        return torch.fft.fft(torch.exp(0.5j * phi), norm="ortho").to(CT)
    raise ValueError(kind)


def random_unitary(N, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = (torch.randn(N, N, generator=g) + 1j * torch.randn(N, N, generator=g)).to(CT)
    Q, R = torch.linalg.qr(X)
    return Q * (R.diagonal() / R.diagonal().abs())
