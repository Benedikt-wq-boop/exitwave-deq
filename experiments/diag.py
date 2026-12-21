"""Step 1: are the measurements enough, and how much error does the layer itself add?

python diag.py N  -> results/diag_N{N}.json
"""
import json, math, sys
import torch
from exitwave_deq import ForwardOp, Hyper, ExitWaveDEQ

torch.set_default_dtype(torch.float64)
CT = torch.complex128
N = int(sys.argv[1])
B = 32


def problem(K, seed=1):
    gen = torch.Generator().manual_seed(seed)
    f = torch.fft.fftfreq(N)
    dfs = torch.linspace(0, 1, K) if K > 1 else torch.zeros(1)
    w = torch.stack([torch.exp(1j * math.pi * float(df) * N * f ** 2) for df in dfs]).to(CT)
    op = ForwardOp(w)
    re, im = torch.randn(B, N, generator=gen), torch.randn(B, N, generator=gen)
    psi = ((re + 1j * im) / math.sqrt(2)).to(CT)
    return op, psi, op.A(psi).abs() ** 2


def rel_err(psi, t):
    ip = (psi.conj() * t).sum(1).abs()
    num = (psi.abs() ** 2).sum(1) + (t.abs() ** 2).sum(1) - 2 * ip
    e = num.clamp_min(0).sqrt() / t.norm(dim=1)
    return dict(mean=e.mean().item(), median=e.median().item(), frac_below_0p1=(e < 0.1).double().mean().item())


@torch.no_grad()
def gs(op, gt, psi, iters):
    """Gerchberg-Saxton / error reduction for a focal series: A^H A = K I since |w_j| = 1."""
    amp = gt.sqrt()
    for _ in range(iters):
        a = op.A(psi)
        psi = op.AH(amp * a / a.abs().clamp_min(1e-300)) / op.K
    res = ((op.A(psi).abs() - amp).norm(dim=(1, 2)) / amp.norm(dim=(1, 2))).mean().item()
    return psi, res


def main():
    out = dict(N=N, B=B, gs={}, oracle={})
    gen = torch.Generator().manual_seed(7)
    for K in (4, 8, 16):
        op, t_raw, gt_raw = problem(K)
        m = ExitWaveDEQ(op, Hyper())
        g, psi0, t = m.prepare(gt_raw, t_raw)
        scale = gt_raw.amax(dim=(1, 2), keepdim=True)
        gt = gt_raw / scale                                   # same normalisation as the layer
        rnd = ((torch.randn(B, N, generator=gen) + 1j * torch.randn(B, N, generator=gen)) * psi0.norm(dim=1, keepdim=True) / math.sqrt(2 * N)).to(CT)
        res = dict(spectral=rel_err(psi0, t))
        with torch.no_grad():
            ps, it, _ = m.solve(torch.eye(N, dtype=CT), g, psi0)
        res["layer_xi1_nu0.1"] = rel_err(ps, t)
        for name, start in (("gs_from_spectral", psi0), ("gs_from_random", rnd)):
            for iters in (200, 2000):
                p, r = gs(op, gt, start, iters)
                res[f"{name}_{iters}"] = dict(rel_err(p, t), amp_residual=r)
        out["gs"][K] = res
        print(K, json.dumps({k: round(v["mean"], 4) for k, v in res.items()}), flush=True)
    # oracle anchor: psi0 = truth + relative noise eps, K = 4
    op, t_raw, gt_raw = problem(4)
    for xi, nu in ((1.0, 0.1), (1.0, 0.01), (1.0, 0.0), (0.1, 0.01), (0.1, 0.0)):
        m = ExitWaveDEQ(op, Hyper(xi=xi, nu=nu))
        g, _, t = m.prepare(gt_raw, t_raw)
        row = {}
        for eps in (0.0, 0.1, 0.3, 0.5, 0.8):
            noise = (torch.randn(B, N, generator=gen) + 1j * torch.randn(B, N, generator=gen)).to(CT) / math.sqrt(2 * N)
            psi0 = t + eps * t.norm(dim=1, keepdim=True) * noise
            with torch.no_grad():
                ps, it, _ = m.solve(torch.eye(N, dtype=CT), g, psi0)
            row[eps] = dict(anchor=rel_err(psi0, t)["mean"], layer=rel_err(ps, t)["mean"], picard=it)
        out["oracle"][f"xi={xi},nu={nu}"] = row
        print(xi, nu, {e: (round(v["anchor"], 3), round(v["layer"], 3)) for e, v in row.items()}, flush=True)
    json.dump(out, open(f"results/diag_N{N}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
