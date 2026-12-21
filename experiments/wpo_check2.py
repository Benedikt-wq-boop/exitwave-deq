import sys, math, torch
sys.argv = ["x", "forward", "256"]
import dist_test as T
from exitwave_deq import ForwardOp, Hyper, ExitWaveDEQ
from start import gs
N, CT = T.N, T.CT
psi = T.sample("weak_phase_object")
for dfmax in (1, 4, 16):
    for K in (4, 8):
        f = torch.fft.fftfreq(N)
        w = torch.stack([torch.exp(1j * math.pi * float(df) * N * f ** 2) for df in torch.linspace(0, dfmax, K)]).to(CT)
        op = ForwardOp(w); m = ExitWaveDEQ(op, Hyper(nu=0.01))
        g, _, t = m.prepare(op.A(psi).abs() ** 2, psi)
        gt = (g + 0.7) ** 2 - 0.49
        scale = torch.sqrt(gt.sum(dim=(1, 2)) / (K * N))
        flat = torch.zeros(T.B, N, dtype=CT); flat[:, 0] = scale * math.sqrt(N)
        out = []
        for it in (50, 500):
            p = m.phase_normalise(gs(op, gt, flat, it))
            with torch.no_grad():
                ps, _, _ = m.solve(torch.eye(N, dtype=CT), g, p)
            out.append("GS%d: anchor %.4f layer %.4f" % (it, T.per_sample_err(p, t).mean(), T.per_sample_err(ps, t).mean()))
        print("dfmax", dfmax, "K", K, " | ".join(out))
