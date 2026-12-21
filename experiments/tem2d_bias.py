"""Where does the 2D reconstruction error come from, and is it justified?  (Phi = I, no training)

For nu in NUS (lambda = nu rho; nu = 0 switches the shrinkage off) and Gaussian intensity noise of relative
level sigma (g~ + sigma * mean(g~) * xi, clipped at 0; sigma = 0 is the exact data of all other experiments):
  anchor / layer error      phase-aligned relative exit-wave error
  scale-free error          min over a complex scalar c of ||c psi - t|| / ||t||  (what a global rescale cannot fix)
  shrink factor             optimal real scale s* of the aligned reconstruction (1 - s* = uniform amplitude loss)
  image error               relative error of the re-simulated TEM images on the full detector (M = 4n; for a
                            wave band-limited to n x n the ratio is the same for every M >= 2n, e.g. 2048)
  bound / bias term         error budget of Theorem 6.1 (exact data only; with noise grad D(psi_t) != 0)
  |S| at Phi = I            certified training direction: how much the dictionary can still change the output
Run:  python experiments/tem2d_bias.py [n] [K]     -> results/tem2d_bias_n{n}_K{K}.json
"""
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exitwave import ExitWaveDEQ, ForwardOp, Hyper, make_anchor, certified_direction
from exitwave.metrics import rel_err_per_sample
from exitwave.problems import phase_factors_2d, sample_2d, CT
from exitwave.tem import anchor_settings, image_errors

torch.set_default_dtype(torch.float64)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
K = int(sys.argv[2]) if len(sys.argv) > 2 else 8
B, N, M = 8, n * n, 4 * n
NUS = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1)
SIGMAS = (0.0, 0.01, 0.05)
KINDS = ("gaussian", "sparse_identity")


def scale_stats(p, t):
    ip = (p.conj() * t).sum(1)
    pn, tn = p.norm(dim=1), t.norm(dim=1)
    free = torch.sqrt((1 - ip.abs() ** 2 / (pn * tn) ** 2).clamp_min(0))        # best complex scalar
    s = ip.abs() / pn ** 2                                                     # best real scale after alignment
    return free, s


op = ForwardOp(phase_factors_2d(n, K))
I = torch.eye(N, dtype=CT)
out = dict(config=dict(n=n, K=K, B=B, M_image=M, nus=NUS, sigmas=SIGMAS, kinds=KINDS, seed=1, noise_seed=7))
for kind in KINDS:
    psi = sample_2d(kind, B, n, seed=1)
    clean = op.A(psi).abs() ** 2
    for sigma in SIGMAS:
        xi = torch.randn(clean.shape, generator=torch.Generator().manual_seed(7))
        gt_raw = (clean + sigma * clean.mean(dim=(1, 2), keepdim=True) * xi).clamp_min(0)
        psi0 = None
        for nu in NUS:
            t0 = time.perf_counter()
            m = ExitWaveDEQ(op, Hyper(nu=nu))
            g, _, t = m.prepare(gt_raw, psi)
            scale = gt_raw.amax(dim=(1, 2))
            if psi0 is None:                                # Phi-free and nu-free: compute once per data set
                start, gs = anchor_settings(kind)
                psi0 = make_anchor(m, gt_raw / scale[:, None, None], start, gs)
            with torch.no_grad():
                ps, pic, _ = m.solve(I, g, psi0)
                free, s = scale_stats(ps, t)
                rec = dict(anchor=rel_err_per_sample(psi0, t).mean().item(),
                           layer=rel_err_per_sample(ps, t).mean().item(),
                           scale_free=free.mean().item(), shrink_factor=s.mean().item(), picard=pic)
                st = scale.sqrt()
                rec["image"] = sum(image_errors(t[b] * st[b], ps[b] * st[b], n, M, K, 1.0)[1] for b in range(B)) / B
                rec["image_anchor"] = sum(image_errors(t[b] * st[b], psi0[b] * st[b], n, M, K, 1.0)[1]
                                          for b in range(B)) / B
                tn = t.norm(dim=1)
                gradD = (m.u_sig(t, g, psi0)[0] - (t / (1 + m.tau * m.rho) + m.mu * psi0)) * (-(1 + m.tau * m.rho) / m.tau)
                frac = (torch.clamp(t.abs() ** 2 / m.kappa ** 2, max=1).sum(1).sqrt() if nu > 0
                        else torch.zeros(B))
                bias = m.lam / (m.rho - m.L_S) * frac
                bound = m.rho / (m.rho - m.L_S) * (psi0 - t).norm(dim=1) + gradD.norm(dim=1) / (m.rho - m.L_S) + bias
                rec.update(bound=(bound / tn).mean().item(), bias_term=(bias / tn).mean().item(),
                           gradD_term=(gradD.norm(dim=1) / (m.rho - m.L_S) / tn).mean().item(),
                           unaligned=((ps - t).norm(dim=1) / tn).mean().item(),
                           bound_holds=bool(((ps - t).norm(dim=1) <= bound * (1 + 1e-12)).all()))
                if nu > 0:
                    lin = m.linearise(ps, I, g, psi0)
                    _, info = certified_direction(m, lin, I, ps - t)
                    rec.update(gnorm=info["gnorm"], order=info["order"], status=info["status"])
            rec["seconds"] = time.perf_counter() - t0
            out[f"{kind},sigma={sigma},nu={nu}"] = rec
            print(f"{kind:15s} sigma={sigma:<5} nu={nu:<6} anchor {rec['anchor']:.4f} layer {rec['layer']:.4f} "
                  f"scale-free {rec['scale_free']:.4f} s* {rec['shrink_factor']:.4f} image {rec['image']:.4f} "
                  f"(anchor {rec['image_anchor']:.4f}) bound {rec['bound']:.4f} bias {rec['bias_term']:.4f} "
                  f"|S| {rec.get('gnorm', 0):.2e} ord {rec.get('order', '-')}", flush=True)
path = ROOT / "results" / f"tem2d_bias_n{n}_K{K}.json"
json.dump(out, open(path, "w"), indent=1)
print("wrote", path.relative_to(ROOT))
