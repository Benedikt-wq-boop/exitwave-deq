"""Implicit exit-wave layer in signal coordinates (psi = Phi z).

forward : Picard iteration to the fixed point psi* of  K(psi, Phi) = Phi S_kappa(Phi^H u(psi))
backward: Neumann order n (n = 0 is JFB), fixed or chosen adaptively by a rigorous certificate
update  : Riemannian Armijo step  Phi <- Phi Cay(-alpha S)  on U(N)

Shapes: psi, psi0, target (B, N) complex;  g (B, K, N) real;  Phi (N, N) complex unitary.
"""
import math
from dataclasses import dataclass
import torch


class ForwardOp:
    """A_j psi = F^{-1}(psi * w_j), j = 1..K, with the unitary FFT.

    1D: w (K, N) complex.
    2D: w (K, Nx, Ny) complex.  psi is the row-major flattening of the (Nx, Ny) Fourier coefficients and A psi
        is returned flattened as (B, K, Nx*Ny), so the rest of the code (layer, Jacobians, certificates,
        anchors, training) is unchanged: it only uses A, A^H and unitarity of the DFT (A^H A = K I for |w| = 1).
    """

    def __init__(self, w):
        self.K, self.shape = w.shape[0], tuple(w.shape[1:])
        assert len(self.shape) in (1, 2), "w must be (K, N) or (K, Nx, Ny)"
        self.N = math.prod(self.shape)
        self.w = w.reshape(self.K, self.N)                # flattened (K, N) in both cases
        self.wg = w                                       # on the grid
        self.norm2 = (w.abs() ** 2).sum(0).max().item()   # ||A||_{2->2}^2, exact
        self.fro2 = (w.abs() ** 2).sum().item()           # ||A||_F^2,      exact

    def A(self, psi):                                     # (B, N) -> (B, K, N)
        if len(self.shape) == 1:
            return torch.fft.ifft(psi[:, None, :] * self.w, norm="ortho")
        B = psi.shape[0]
        a = torch.fft.ifft2(psi.reshape(B, 1, *self.shape) * self.wg, norm="ortho")
        return a.reshape(B, self.K, self.N)

    def AH(self, y):                                      # (B, K, N) -> (B, N)
        if len(self.shape) == 1:
            return (torch.fft.fft(y, norm="ortho") * self.w.conj()).sum(1)
        B = y.shape[0]
        f = torch.fft.fft2(y.reshape(B, self.K, *self.shape), norm="ortho")
        return (f * self.wg.conj()).sum(1).reshape(B, self.N)


@dataclass
class Hyper:
    delta: float = 0.7                     # smoothing of the modulus
    xi: float = 1.0                        # rho = (1 + xi) L_S          -> (A4)
    nu: float = 0.1                        # lambda = nu * rho, must be < ||Phi^H psi0||_inf
    smooth: bool = True                    # smooth shrinkage (recommended) or hard soft-threshold
    theta_bar: float = math.sqrt(2) - 1    # sandwich constant
    sigma: float = 0.1                     # Armijo, in (0, (1-theta_bar)/(1+theta_bar)^2)
    s0: float = 1.0                        # initial step
    beta_ls: float = 0.5                   # backtracking factor
    eps_f: float = 1e-11                   # forward tolerance relative to ||psi0||
    n_max: int = 30                        # cap on the Neumann order
    eps_tol: float = 1e-8                  # target stationarity
    max_picard: int = 5000
    max_backtrack: int = 40


def skew(X):
    return 0.5 * (X - X.mH)


def cayley(S):
    """Cay(S) = (I - S/2)^{-1} (I + S/2): unitary for skew-Hermitian S, D Cay(0)[S] = S."""
    eye = torch.eye(S.shape[0], dtype=S.dtype, device=S.device)
    return torch.linalg.solve(eye - 0.5 * S, eye + 0.5 * S)


def polar(Phi):
    """Nearest unitary matrix; removes round-off drift."""
    U, _, Vh = torch.linalg.svd(Phi)
    return U @ Vh


class ExitWaveDEQ:
    def __init__(self, op: ForwardOp, hp: Hyper):
        self.op, self.hp = op, hp
        K, N, d = op.K, op.N, hp.delta
        self.Lam_inv = op.norm2 / (K * N)                    # ||A||^2 / (KN)
        gmax = math.sqrt(1 + d * d) - d                      # ||g||_inf after normalisation
        self.L_S = self.Lam_inv * gmax / d
        self.rho = (1 + hp.xi) * self.L_S                    # (A4): rho > L_S
        self.tau = 2.0 / self.Lam_inv                        # tau* = 2KN/||A||^2, (A3)
        self.lam = hp.nu * self.rho
        self.mu = self.tau * self.rho / (1 + self.tau * self.rho)
        self.kappa = self.tau * self.lam / (1 + self.tau * self.rho)
        self.c = (1 + self.tau * self.L_S) / (1 + self.tau * self.rho)

    # ------------------------------------------------------------------ data
    def prepare(self, g_tilde, target=None):
        """Per-sample normalisation, spectral initialiser, phase normalisation."""
        d = self.hp.delta
        scale = g_tilde.amax(dim=(1, 2), keepdim=True)       # ||g~||_inf per sample
        g = torch.sqrt(g_tilde / scale + d * d) - d
        psi0 = self.phase_normalise(self.spectral_init(g))
        if target is not None:
            target = self.phase_normalise(target / scale[:, 0].sqrt())
        return g, psi0, target

    @torch.no_grad()
    def spectral_init(self, g, iters=500, tol=1e-12):
        d, op = self.hp.delta, self.op
        I = (g + d) ** 2 - d * d
        gen = torch.Generator().manual_seed(0)
        v = torch.randn(g.shape[0], op.N, generator=gen, dtype=torch.float64)
        v = (v / v.norm(dim=1, keepdim=True)).to(op.w.dtype)
        for _ in range(iters):                               # power iteration on A^H diag(I) A
            vn = op.AH(I * op.A(v))
            vn = vn / vn.norm(dim=1, keepdim=True)
            done = (vn - v).norm(dim=1).max() < tol
            v = vn
            if done:
                break
        lam = torch.sqrt(op.N * I.sum(dim=(1, 2)) / op.fro2)
        return lam[:, None] * v

    @staticmethod
    def phase_normalise(psi):
        s = psi.sum(dim=1, keepdim=True)                     # a^H psi with a = 1/sqrt(N)
        return psi * (s.conj() / s.abs())

    # ----------------------------------------------------------------- layer
    def u_sig(self, psi, g, psi0):
        """Phi-free part u(psi) = (psi - tau grad D(psi)) / (1 + tau rho) + mu psi0."""
        d, op = self.hp.delta, self.op
        a = op.A(psi)
        t = torch.sqrt(a.abs() ** 2 + d * d)
        grad = op.AH(a * (1 - (g + d) / t)) / (op.K * op.N)
        return (psi - self.tau * grad) / (1 + self.tau * self.rho) + self.mu * psi0, a, t

    def shrink(self, u):
        if self.hp.smooth:                                   # u (1 - kappa / sqrt(|u|^2 + kappa^2))
            return u * (1 - self.kappa / torch.sqrt(u.abs() ** 2 + self.kappa ** 2))
        return u * torch.relu(1 - self.kappa / u.abs().clamp_min(1e-300))

    def thresh(self, us, Phi):
        """Phi S_kappa(Phi^H us); also returns code-space u and z."""
        u = us @ Phi.conj()
        z = self.shrink(u)
        return z @ Phi.T, u, z

    def layer(self, psi, Phi, g, psi0):
        return self.thresh(self.u_sig(psi, g, psi0)[0], Phi)[0]

    @torch.no_grad()
    def solve(self, Phi, g, psi0, init=None):
        """Picard iteration.  Returns psi, iterations, a-posteriori bound on ||psi - psi*||."""
        psi = psi0.clone() if init is None else init.clone()
        tol = (1 - self.c) / self.c * self.hp.eps_f * psi0.norm(dim=1)
        for it in range(1, self.hp.max_picard + 1):
            new = self.layer(psi, Phi, g, psi0)
            step = (new - psi).norm(dim=1)
            psi = new
            if bool((step <= tol).all()):
                break
        return psi, it, self.c / (1 - self.c) * step

    @staticmethod
    def loss(psi, target):
        """Mean squared loss and per-sample values (the clip is inactive, see text)."""
        per = 0.5 * (psi - target).abs().pow(2).sum(1)
        return per.mean(), per

    # ------------------------------------------------------ linearisation at psi*
    @torch.no_grad()
    def linearise(self, psi, Phi, g, psi0):
        d, op, kap = self.hp.delta, self.op, self.kappa
        us, a, t = self.u_sig(psi, g, psi0)
        _, u, z = self.thresh(us, Phi)
        mod = u.abs()
        act = mod > kap
        m_tan = 1 - (g + d) / t                              # tangential Hessian eigenvalues
        h_minus = torch.relu(-m_tan).amax(dim=(1, 2))
        c_loc = (1 + self.tau * self.Lam_inv * h_minus) / (1 + self.tau * self.rho)
        lin = dict(a=a, t=t, u=u, z=z, mod=mod, act=act, m_tan=m_tan, c_loc=c_loc, g=g)
        # closed-form upper bound Mbar >= ||J_Omega||_op
        if self.hp.smooth:
            sq = torch.sqrt(mod ** 2 + kap ** 2)
            pt, pr = 1 - kap / sq, 1 - (kap / sq) ** 3       # tangential / radial eigenvalues of P
            A0 = (mod ** 2).sum(1, keepdim=True)
            A1 = (mod ** 2 * pt).sum(1, keepdim=True)
            A2 = (mod ** 2 * pt ** 2).sum(1, keepdim=True)
            om = lambda q: (A2 - 2 * q * A1 + q ** 2 * A0).amax(dim=1)
            lin.update(Mbar=torch.sqrt(torch.maximum(om(pr), om(pt)).clamp_min(0)), sq=sq,
                       margin=torch.full_like(c_loc, float("inf")))
        else:
            nA = act.sum(1)
            ua = torch.where(act, mod, torch.zeros_like(mod))
            S1, S2 = ua.sum(1, keepdim=True), (ua ** 2).sum(1, keepdim=True)
            om = (S2 - 2 * mod * S1 + nA[:, None] * mod ** 2) / mod.clamp_min(1e-300) ** 2
            om2 = torch.where(act, om, torch.zeros_like(om)).amax(dim=1)
            tail = 0.5 * (z.norm(dim=1) ** 2 + (mod ** 2 * (~act)).sum(1)) * (nA < op.N)
            lin.update(Mbar=torch.sqrt(kap ** 2 * torch.maximum(nA / 2, om2) + tail),
                       margin=(mod - kap).abs().amin(dim=1))
        return lin

    def P(self, y, lin):
        """Jacobian of the shrinkage at u*, applied to y (code coordinates)."""
        if self.hp.smooth:                                   # (1 - k/s) y + (k/s^3) u Re(conj(u) y)
            u, sq = lin["u"], lin["sq"]
            return (1 - self.kappa / sq) * y + self.kappa / sq ** 3 * u * (u.conj() * y).real
        uh = lin["u"] / lin["mod"].clamp_min(1e-300)
        tang = 1j * uh * (uh.conj() * y).imag
        return torch.where(lin["act"], y - self.kappa / lin["mod"].clamp_min(1e-300) * tang,
                           torch.zeros_like(y))

    def JpsiT(self, y, lin, Phi):
        """J_psi^T y, closed form (H.1).  One Picard-iteration's worth of work."""
        d, op = self.hp.delta, self.op
        w = self.P(y @ Phi.conj(), lin) @ Phi.T
        Aw = op.A(w)
        a, t, g = lin["a"], lin["t"], lin["g"]
        rad = (g + d) / t ** 3 * a * (a.conj() * Aw).real
        hess = op.AH(lin["m_tan"] * Aw + rad) / (op.K * op.N)
        return (w - self.tau * hess) / (1 + self.tau * self.rho)

    def tangent(self, s, lin, Phi):
        """S = skew(mean_b[s' z^H - (P s') u^H]),  s' = Phi^H s.  The gradient is Phi S Phi^H."""
        sp = s @ Phi.conj()
        X = sp.T @ lin["z"].conj() - self.P(sp, lin).T @ lin["u"].conj()
        return skew(X / s.shape[0])

    # ------------------------------------------------------------ directions
    @torch.no_grad()
    def direction(self, psi, Phi, g, psi0, target, order=0):
        """Fixed Neumann order (order = 0 is JFB).  Returns S and the certificate eps_hat."""
        lin = self.linearise(psi, Phi, g, psi0)
        r = psi - target                                     # v = grad of the loss at psi*
        s = r.clone()
        for _ in range(order):
            r = self.JpsiT(r, lin, Phi)
            s = s + r
        eps_hat = (lin["Mbar"] * lin["c_loc"] / (1 - lin["c_loc"]) * r.norm(dim=1)).mean()
        return self.tangent(s, lin, Phi), eps_hat.item(), lin

    def neumann_autograd(self, psi, Phi, g, psi0, target, order):
        """s_n by repeated vector-Jacobian products on ONE retained layer graph."""
        with torch.enable_grad():
            pb = psi.detach().clone().requires_grad_(True)
            out = self.layer(pb, Phi, g, psi0)
            r = (psi - target).detach()
            s = r.clone()
            for _ in range(order):
                (r,) = torch.autograd.grad(out, pb, grad_outputs=r, retain_graph=True)
                s = s + r
        return s.detach()
