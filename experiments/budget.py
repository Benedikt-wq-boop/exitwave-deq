"""Error budget: ||psi* - psi_t|| <= rho/(rho-L_S)||psi0-psi_t|| + ||grad D(psi_t)||/(rho-L_S) + lam/(rho-L_S)*sqrt(sum min(1,|z_i|^2/kappa^2))."""
import json, sys, torch
sys.argv = ["x", "bias", "256"]
import chapter_runs as C
from exitwave_deq import ExitWaveDEQ, Hyper
out = {}
for K in (4, 8):
    for nu in (0.1, 0.01, 0.001):
        m, g, psi0, t = C.setup(K, nu)
        I = torch.eye(C.N, dtype=C.CT)
        with torch.no_grad():
            ps, _, _ = m.solve(I, g, psi0)
            gradD = (m.u_sig(t, g, psi0)[0] - (t / (1 + m.tau * m.rho) + m.mu * psi0)) * (-(1 + m.tau * m.rho) / m.tau)
        z = t  # Phi = I
        frac = torch.clamp(z.abs() ** 2 / m.kappa ** 2, max=1).sum(1).sqrt()
        a = m.rho / (m.rho - m.L_S)
        bound = a * (psi0 - t).norm(dim=1) + gradD.norm(dim=1) / (m.rho - m.L_S) + m.lam / (m.rho - m.L_S) * frac
        actual = (ps - t).norm(dim=1)          # unaligned error (anchor and target are phase-normalised)
        tn = t.norm(dim=1)
        out[f"K={K},nu={nu}"] = dict(actual_rel=(actual / tn).mean().item(), bound_rel=(bound / tn).mean().item(),
                                     violations=int((actual > bound * (1 + 1e-12)).sum()), gradD_max=gradD.norm(dim=1).max().item(),
                                     bias_term_rel=(m.lam / (m.rho - m.L_S) * frac / tn).mean().item(),
                                     frac_over_sqrtN=(frac / C.N ** 0.5).mean().item(), t_over_sqrtN=(tn / C.N ** 0.5).mean().item())
        print(K, nu, {k: round(v, 5) if isinstance(v, float) else v for k, v in out[f"K={K},nu={nu}"].items()})
json.dump(out, open("results/chapter_budget_N256.json", "w"), indent=1)
