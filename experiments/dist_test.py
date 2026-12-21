"""Same pipeline (new anchor + layer, nu = 0.01, smooth shrinkage) on other random exit-wave distributions.

python dist_test.py forward N   -> results/dist_forward_N{N}.json
python dist_test.py train N     -> results/dist_train_N{N}.json
"""
import json, math, sys
import torch

MODE, N_ARG = sys.argv[1], sys.argv[2]
sys.argv = ["x", "bias", N_ARG]
import chapter_runs as C
import run as R
from exitwave_deq import ForwardOp, Hyper, ExitWaveDEQ

N = int(N_ARG)
CT = torch.complex128
B = 32


def random_unitary(n, seed):
    g = torch.Generator().manual_seed(seed)
    X = (torch.randn(n, n, generator=g) + 1j * torch.randn(n, n, generator=g)).to(CT)
    Q, Rr = torch.linalg.qr(X)
    return Q * (Rr.diagonal() / Rr.diagonal().abs())


PHI0 = random_unitary(N, 11)


def sample(kind, seed=5):
    g = torch.Generator().manual_seed(seed)
    cn = lambda: ((torch.randn(B, N, generator=g) + 1j * torch.randn(B, N, generator=g)) / math.sqrt(2)).to(CT)
    if kind == "gaussian":
        return cn()
    if kind == "uniform_phase":                       # |psi_k| = 1, phase uniform
        return torch.exp(2j * math.pi * torch.rand(B, N, generator=g)).to(CT)
    if kind == "uniform_box":                         # Re, Im ~ U[-1, 1]
        return ((2 * torch.rand(B, N, generator=g) - 1) + 1j * (2 * torch.rand(B, N, generator=g) - 1)).to(CT)
    if kind == "student_t3":                          # heavy tails
        t = torch.distributions.StudentT(3.0)
        torch.manual_seed(seed)
        return (t.sample((B, N)) + 1j * t.sample((B, N))).to(CT)
    if kind == "sparse_identity":                     # 10 % non-zero, Phi = I sparsifies
        mask = (torch.rand(B, N, generator=g) < 0.1)
        return cn() * mask
    if kind == "sparse_hidden_dict":                  # psi = Phi0 z, z 10 % sparse (model of Section 1.3)
        mask = (torch.rand(B, N, generator=g) < 0.1)
        return (cn() * mask) @ PHI0.T
    if kind == "weak_phase_object":                   # real space exp(i 0.5 phi), phi smooth; psi = its DFT
        x = torch.randn(B, N, generator=g)
        k = torch.fft.fftfreq(N)
        filt = torch.exp(-(k * N / 8.0) ** 2)         # keep ~ 8 lowest frequencies
        phi = torch.fft.ifft(torch.fft.fft(x) * filt).real
        phi = phi / phi.std(dim=1, keepdim=True)
        return torch.fft.fft(torch.exp(0.5j * phi), norm="ortho").to(CT)
    raise ValueError(kind)


KINDS = ["gaussian", "uniform_phase", "uniform_box", "student_t3", "sparse_identity", "sparse_hidden_dict",
         "weak_phase_object"]


def setup(kind, K, nu=0.01):
    f = torch.fft.fftfreq(N)
    w = torch.stack([torch.exp(1j * math.pi * float(df) * N * f ** 2) for df in torch.linspace(0, 1, K)]).to(CT)
    op = ForwardOp(w)
    psi = sample(kind)
    gt_raw = op.A(psi).abs() ** 2
    m = ExitWaveDEQ(op, Hyper(nu=nu))
    g, _, t = m.prepare(gt_raw, psi)
    gt = gt_raw / gt_raw.amax(dim=(1, 2), keepdim=True)
    return m, g, C.new_start(m, gt), t


def per_sample_err(p, t):
    ip = (p.conj() * t).sum(1).abs()
    return (((p.abs() ** 2).sum(1) + (t.abs() ** 2).sum(1) - 2 * ip).clamp_min(0).sqrt() / t.norm(dim=1))


def forward():
    out = {}
    for kind in KINDS:
        for K in (4, 8):
            m, g, psi0, t = setup(kind, K)
            with torch.no_grad():
                ps, it, _ = m.solve(torch.eye(N, dtype=CT), g, psi0)
            e0, e1 = per_sample_err(psi0, t), per_sample_err(ps, t)
            frac_I = torch.clamp(t.abs() ** 2 / m.kappa ** 2, max=1).sum(1).sqrt() / math.sqrt(N)
            z0 = t @ PHI0.conj()
            frac_P = torch.clamp(z0.abs() ** 2 / m.kappa ** 2, max=1).sum(1).sqrt() / math.sqrt(N)
            r = (t.sum(1).abs() / math.sqrt(N)) / t.norm(dim=1)   # Lemma 5.2's r
            unal = ((ps - t).norm(dim=1) / t.norm(dim=1)).mean().item()
            out[f"{kind},K={K}"] = dict(anchor_mean=e0.mean().item(), anchor_max=e0.max().item(),
                                        anchor_fail=(e0 > 0.1).double().mean().item(),
                                        layer_mean=e1.mean().item(), layer_median=e1.median().item(), layer_max=e1.max().item(),
                                        layer_unaligned=unal, b_I=frac_I.mean().item(), b_Phi0=frac_P.mean().item(),
                                        r_mean=r.mean().item(), picard=it)
            print(f"{kind:20s} K={K}", " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                for k, v in out[f'{kind},K={K}'].items()), flush=True)
    json.dump(out, open(f"results/dist_forward_N{N}.json", "w"), indent=1)


def train():
    out = {}
    MTR = 16
    for kind in ("gaussian", "sparse_identity", "sparse_hidden_dict"):
        for K in (8,):
            m, g, psi0, t = setup(kind, K)
            I = torch.eye(N, dtype=CT)
            C.N = N
            Phi, psi, hist, final = C.train(m, g[:MTR], psi0[:MTR], t[:MTR])
            with torch.no_grad():
                pse, _, _ = m.solve(Phi, g[MTR:], psi0[MTR:])
                ps0, _, _ = m.solve(I, g[MTR:], psi0[MTR:])
                pst0, _, _ = m.solve(I, g[:MTR], psi0[:MTR])
                # oracle dictionary for the hidden-dictionary case
                pso, _, _ = m.solve(PHI0, g[MTR:], psi0[MTR:])
            res = dict(train_init=per_sample_err(pst0, t[:MTR]).mean().item(), train=per_sample_err(psi, t[:MTR]).mean().item(),
                       test_init=per_sample_err(ps0, t[MTR:]).mean().item(), test=per_sample_err(pse, t[MTR:]).mean().item(),
                       test_with_Phi0=per_sample_err(pso, t[MTR:]).mean().item(),
                       steps=final["steps"], status=final["status"],
                       orders=sorted(set(h["order"] for h in hist)),
                       valid=all(h["valid"] for h in hist))
            out[f"{kind},K={K}"] = res
            print(kind, K, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)
    json.dump(out, open(f"results/dist_train_N{N}.json", "w"), indent=1)


if __name__ == "__main__":
    forward() if MODE == "forward" else train()
