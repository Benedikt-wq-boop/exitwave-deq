"""Supporting checks for the implementation chapter (N = 256, K = 4, nu = 0.01, new start)."""
import json, math, sys, time
import torch
sys.argv = ["run.py", "256", "0"]
import run as R
import diag as D
from start import spectral_opt, gs
from exitwave_deq import ExitWaveDEQ, Hyper, cayley

torch.manual_seed(0)
N, CT = 256, torch.complex128
D.N = N
out = {}


def random_unitary(n, seed):
    g = torch.Generator().manual_seed(seed)
    X = (torch.randn(n, n, generator=g) + 1j * torch.randn(n, n, generator=g)).to(CT)
    Q, Rr = torch.linalg.qr(X)
    return Q * (Rr.diagonal() / Rr.diagonal().abs())


def single(lin, b):
    return {k: (v[b:b + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] > 1 else v) for k, v in lin.items()}


def Jphi(m, S, lin, Phi):
    """J_Phi in the right chart: S -> Phi (S z - P(S u)) (row convention)."""
    z, u = lin["z"], lin["u"]
    return (z @ S.T - m.P(u @ S.T, lin)) @ Phi.T


for K in (4, 8):
    op, t_raw, gt_raw = D.problem(K)
    m = ExitWaveDEQ(op, Hyper(nu=0.01))
    g, psi0_old, t = m.prepare(gt_raw, t_raw)
    gt = gt_raw / gt_raw.amax(dim=(1, 2), keepdim=True)
    # ---- start timing and GS monotonicity
    t0 = time.perf_counter(); _ = m.spectral_init(g); t_old = time.perf_counter() - t0
    t0 = time.perf_counter(); so = spectral_opt(m, gt); t_opt = time.perf_counter() - t0
    amp = gt.sqrt()
    psi = so.clone(); F = []; norms = []
    t0 = time.perf_counter()
    for it in range(50):
        a = op.A(psi)
        F.append((0.5 * (a.abs() - amp).pow(2).sum(dim=(1, 2))).clone())
        psi = op.AH(amp * a / a.abs().clamp_min(1e-300)) / op.K
        norms.append(psi.norm(dim=1).clone())
    t_gs = time.perf_counter() - t0
    F = torch.stack(F); norms = torch.stack(norms)
    bound = (gt.sum(dim=(1, 2)) / K).sqrt()
    out[f"K={K}"] = dict(t_old_spectral=t_old, t_opt_spectral=t_opt, t_gs50=t_gs,
                         gs_max_increase=(F[1:] - F[:-1]).max().item(),
                         gs_F_first=F[0].mean().item(), gs_F_last=F[-1].mean().item(),
                         gs_norm_over_bound_max=(norms / bound).max().item(),
                         truth_norm_over_bound=(t.norm(dim=1) / bound).mean().item())
    psi0 = m.phase_normalise(psi)
    # ---- nu condition: nu < ||psi0||_2 / sqrt(N)
    out[f"K={K}"]["min_psi0_over_sqrtN"] = (psi0.norm(dim=1) / math.sqrt(N)).min().item()
    # ---- fixed point, M-bar check, q and q-tilde, for Phi = I and a random unitary Phi
    for name, Phi in (("I", torch.eye(N, dtype=CT)), ("random", random_unitary(N, 3))):
        B = 8
        with torch.no_grad():
            ps, it, _ = m.solve(Phi, g[:B], psi0[:B])
            lin = m.linearise(ps, Phi, g[:B], psi0[:B])
            us = m.u_sig(ps, g[:B], psi0[:B])[0]
        rec = dict(picard=it)
        ratios, Mpow, Mbar, qn, qtn, kern = [], [], [], [], [], []
        for b in range(B):
            lb = single(lin, b)
            # power iteration on J_Phi^T J_Phi (S -> tangent(Jphi(S))) gives ||J_Phi||^2 = M^2 from below
            S = skew_ = None
            gen = torch.Generator().manual_seed(b)
            Y = (torch.randn(1, N, generator=gen) + 1j * torch.randn(1, N, generator=gen)).to(CT)
            for _ in range(300):
                T = m.tangent(Y, lb, Phi)
                Y = Jphi(m, T, lb, Phi)
                Y = Y / Y.norm()
            Mest = m.tangent(Y, lb, Phi).norm().item()
            Mpow.append(Mest); Mbar.append(lb["Mbar"].item())
            # random directions
            for s in range(20):
                gen = torch.Generator().manual_seed(100 + s)
                y = (torch.randn(1, N, generator=gen) + 1j * torch.randn(1, N, generator=gen)).to(CT)
                ratios.append(m.tangent(y, lb, Phi).norm().item() / y.norm().item() / lb["Mbar"].item())
            n = 1j * us[b:b + 1] / us[b:b + 1].norm()
            kern.append(m.tangent(n, lb, Phi).norm().item())
            qn.append(m.tangent(m.JpsiT(n, lb, Phi), lb, Phi).norm().item())
            r, s_ = m.JpsiT(n, lb, Phi), m.JpsiT(n, lb, Phi).clone()
            for _ in range(200):
                r = m.JpsiT(r, lb, Phi); s_ = s_ + r
            qtn.append(m.tangent(s_, lb, Phi).norm().item())
        rec.update(Mpow_over_Mbar_max=max(a / b_ for a, b_ in zip(Mpow, Mbar)),
                   Mpow_over_Mbar_min=min(a / b_ for a, b_ in zip(Mpow, Mbar)),
                   random_dir_ratio_max=max(ratios), kernel_norm_max=max(kern),
                   q_min=min(qn), qtilde_min=min(qtn), Mbar_mean=sum(Mbar) / B)
        out[f"K={K}"][f"Phi={name}"] = rec
    # ---- tau dependence: smooth vs hard shrinkage
    for smooth in (True, False):
        res = {}
        ref = None
        for f in (1.0, 0.5, 0.25):
            mm = ExitWaveDEQ(op, Hyper(nu=0.01, smooth=smooth))
            mm.tau = f * mm.tau
            mm.mu = mm.tau * mm.rho / (1 + mm.tau * mm.rho)
            mm.kappa = mm.tau * mm.lam / (1 + mm.tau * mm.rho)
            mm.c = (1 + mm.tau * mm.L_S) / (1 + mm.tau * mm.rho)
            with torch.no_grad():
                p, it, _ = mm.solve(random_unitary(N, 3), g[:8], psi0[:8])
            if ref is None:
                ref = p
            res[f] = dict(rel_change=((p - ref).norm() / ref.norm()).item(), picard=it, c=mm.c)
        out[f"K={K}"][f"tau_dep_smooth={smooth}"] = res
    print(K, json.dumps(out[f"K={K}"], indent=0)[:3000], flush=True)

# ---- certificate statistics of the certified runs with the new start
st = json.load(open("results/start_train_N256.json"))
for k, v in st.items():
    h = v["hist"]
    out[k] = dict(steps=v["final"]["steps"], status=v["final"]["status"],
                  orders=sorted(set(x["order"] for x in h)),
                  mean_order=sum(x["order"] for x in h) / len(h),
                  overest_median=sorted(x["overest"] for x in h)[len(h) // 2],
                  overest_min=min(x["overest"] for x in h), valid_all=all(x["valid"] for x in h),
                  cos_min=min(x["cos"] for x in h),
                  backtracks_mean=sum(x.get("backtracks", 0) for x in h) / len(h),
                  loss_first=h[0]["loss"], loss_last=v["final"]["loss"],
                  true_gnorm_first=h[0]["true_gnorm"], true_gnorm_last=v["final"]["true_gnorm"],
                  time_per_it=v["final"]["time"] / len(h))
    print(k, json.dumps(out[k]))
json.dump(out, open("results/checks.json", "w"), indent=1)
