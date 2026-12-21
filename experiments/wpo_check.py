import sys, math, torch
sys.argv = ["x", "forward", "256"]
import dist_test as T
from start import gs, spectral_opt
N = T.N
for K in (4, 8):
    m, g, psi0_new, t = T.setup("weak_phase_object", K)
    op = m.op
    gt = (g + m.hp.delta) ** 2 - m.hp.delta ** 2
    scale = torch.sqrt(gt.sum(dim=(1, 2)) / (K * N))           # |Psi| in real space, energy-matched
    flat = torch.zeros(T.B, N, dtype=T.CT); flat[:, 0] = scale * math.sqrt(N)   # constant real-space wave
    res = {}
    for name, start in (("spectral_opt", spectral_opt(m, gt)), ("flat", flat)):
        for it in (50, 500, 5000):
            p = m.phase_normalise(gs(op, gt, start, it))
            with torch.no_grad():
                ps, _, _ = m.solve(torch.eye(N, dtype=T.CT), g, p)
            res[(name, it)] = (T.per_sample_err(p, t).mean().item(), T.per_sample_err(ps, t).mean().item(), (T.per_sample_err(p, t) > 0.1).double().mean().item())
    # contrast of the data
    contrast = (gt.amax(dim=2) - gt.amin(dim=2)).mean().item()
    print(K, "contrast(max-min of normalised intensity per plane) %.3f" % contrast)
    for k, v in res.items(): print("   ", k, "anchor %.4f layer %.4f fail %.2f" % v)
