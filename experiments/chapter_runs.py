"""All numbers for the implementation chapter in ONE configuration.

Data: D.problem(K) (Delta f_j evenly spaced in [0, 1], |w_j| = 1, psi_true ~ CN(0,1) i.i.d., seed 1),
16 training + 16 test samples.  Layer: smooth shrinkage, xi = 1, nu = 0.01, tau = tau*.
Anchor: optimal spectral + 50 GS iterations, phase normalised.  Training: Algorithm 3.2 with the
certificate of Theorem 3.4 (M-bar of the smooth shrinkage), 60 iterations, Phi^0 = I.

python chapter_runs.py train N     -> results/chapter_train_N{N}.json
python chapter_runs.py bias N      -> results/chapter_bias_N{N}.json
python chapter_runs.py memory N    -> results/chapter_memory_N{N}.json
"""
import json, math, sys, time
import torch

MODE, N_ARG = sys.argv[1], sys.argv[2]
sys.argv = ["run.py", N_ARG, "0"]
import run as R
import diag as D
from start import spectral_opt, gs
from exitwave_deq import ExitWaveDEQ, Hyper, cayley, polar

N = int(N_ARG)
D.N = N
D.B = 32
CT = R.CT
MTR = 16
ITERS = 60
N_MAX = 30


def new_start(m, gt):
    return m.phase_normalise(gs(m.op, gt, spectral_opt(m, gt), 50))


def setup(K, nu=0.01, smooth=True):
    op, t_raw, gt_raw = D.problem(K)
    m = ExitWaveDEQ(op, Hyper(nu=nu, smooth=smooth))
    g, _, t = m.prepare(gt_raw, t_raw)
    gt = gt_raw / gt_raw.amax(dim=(1, 2), keepdim=True)
    return m, g, new_start(m, gt), t


@torch.no_grad()
def certified_direction(m, lin, Phi, r0):
    hp = m.hp
    fac = (1 + hp.theta_bar) / hp.theta_bar
    cert = lin["Mbar"] * lin["c_loc"] / (1 - lin["c_loc"])
    r, s = r0.clone(), r0.clone()
    for n in range(N_MAX + 1):
        if n > 0:
            r = m.JpsiT(r, lin, Phi)
            s = s + r
        S = m.tangent(s, lin, Phi)
        gn, eps = S.norm().item(), (cert * r.norm(dim=1)).mean().item()
        if gn > fac * eps:
            return S, dict(status="step", order=n, gnorm=gn, eps_hat=eps)
        if gn + eps <= hp.eps_tol:
            return S, dict(status="stationary", order=n, gnorm=gn, eps_hat=eps)
    return S, dict(status="order_cap", order=n, gnorm=gn, eps_hat=eps)


@torch.no_grad()
def train(m, g, psi0, t):
    hp = m.hp
    Phi = torch.eye(N, dtype=CT)
    psi, pic, err = m.solve(Phi, g, psi0)
    L, per = m.loss(psi, t)
    hist, status, t_all = [], "iters", time.perf_counter()
    for k in range(ITERS):
        lin = m.linearise(psi, Phi, g, psi0)
        r0 = psi - t
        t1 = time.perf_counter()
        S, info = certified_direction(m, lin, Phi, r0)
        t_dir = time.perf_counter() - t1
        s_ex, n_ex = R.exact_s(m, lin, Phi, r0)                  # diagnostics only
        S_ex = m.tangent(s_ex, lin, Phi)
        rec = dict(k=k, loss=L.item(), picard=pic, t_dir=t_dir, true_gnorm=S_ex.norm().item(),
                   c_loc=lin["c_loc"].mean().item(), Mbar=lin["Mbar"].mean().item(), **info)
        de = (S - S_ex).norm().item()
        rec.update(dir_err=de, overest=info["eps_hat"] / de if de > 0 else None,
                   valid=info["eps_hat"] >= de, cos=R.cos(S, S_ex))
        for o in (0, 1, 2):
            So, eo, _ = m.direction(psi, Phi, g, psi0, t, o)
            rec[f"cos{o}"] = R.cos(So, S_ex)
            rec[f"rel{o}"] = ((So - S_ex).norm() / S_ex.norm()).item()
        hist.append(rec)
        if info["status"] != "step":
            status = info["status"]
            break
        gn = info["gnorm"]
        e_old = (err * (torch.sqrt(2 * per) + 0.5 * err)).mean()
        alpha, ok = hp.s0, False
        for nb in range(hp.max_backtrack):
            Phi_new = Phi @ cayley(-alpha * S)
            psi_new, pic_new, err_new = m.solve(Phi_new, g, psi0, init=psi)
            L_new, per_new = m.loss(psi_new, t)
            e_new = (err_new * (torch.sqrt(2 * per_new) + 0.5 * err_new)).mean()
            if L_new <= L - hp.sigma * alpha * gn ** 2 - (e_old + e_new):
                ok = True
                break
            alpha *= hp.beta_ls
        rec.update(alpha=alpha, backtracks=nb, err_bar=(e_old + e_new).item())
        if not ok:
            status = "linesearch_failed"
            break
        Phi, psi, err, L, per, pic = Phi_new, psi_new, err_new, L_new, per_new, pic_new
        if (k + 1) % 20 == 0:
            Phi = polar(Phi)
            psi, pic, err = m.solve(Phi, g, psi0, init=psi)
            L, per = m.loss(psi, t)
    lin = m.linearise(psi, Phi, g, psi0)
    s_ex, _ = R.exact_s(m, lin, Phi, psi - t)
    final = dict(loss=L.item(), true_gnorm=m.tangent(s_ex, lin, Phi).norm().item(), status=status,
                 steps=sum("alpha" in h for h in hist) - (status == "linesearch_failed"),
                 time=time.perf_counter() - t_all,
                 unitarity=(Phi.mH @ Phi - torch.eye(N, dtype=CT)).norm().item(),
                 max_err_bound=err.max().item())
    return Phi, psi, hist, final


def run_train():
    out = {}
    for K in (4, 8):
        m, g, psi0, t = setup(K)
        I = torch.eye(N, dtype=CT)
        Phi, psi, hist, final = train(m, g[:MTR], psi0[:MTR], t[:MTR])
        with torch.no_grad():
            pse, _, _ = m.solve(Phi, g[MTR:], psi0[MTR:])
            ps0, _, _ = m.solve(I, g[MTR:], psi0[MTR:])
            pst0, _, _ = m.solve(I, g[:MTR], psi0[:MTR])
        final.update(c=m.c, rho=m.rho, L_S=m.L_S, tau=m.tau, kappa=m.kappa, lam=m.lam,
                     start_train=R.rel_err(psi0[:MTR], t[:MTR]), start_test=R.rel_err(psi0[MTR:], t[MTR:]),
                     rel_train_init=R.rel_err(pst0, t[:MTR]), rel_train=R.rel_err(psi, t[:MTR]),
                     rel_test_init=R.rel_err(ps0, t[MTR:]), rel_test=R.rel_err(pse, t[MTR:]),
                     test_loss_init=m.loss(ps0, t[MTR:])[0].item(), test_loss=m.loss(pse, t[MTR:])[0].item())
        out[f"K={K}"] = dict(final=final, hist=hist)
        h = hist
        print(K, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in final.items()}))
        print("   orders", sorted(set(x["order"] for x in h)), "mean %.2f" % (sum(x["order"] for x in h) / len(h)),
              "overest med %.0f" % sorted(x["overest"] for x in h)[len(h) // 2], "valid", all(x["valid"] for x in h),
              "cos0 %.3f/%.3f cos2 %.4f/%.4f cos %.6f" % (sum(x["cos0"] for x in h) / len(h), min(x["cos0"] for x in h),
                                                     sum(x["cos2"] for x in h) / len(h), min(x["cos2"] for x in h),
                                                     min(x["cos"] for x in h)), flush=True)
    json.dump(out, open(f"results/chapter_train_N{N}.json", "w"), indent=1)


def run_bias():
    out = {}
    for K in (4, 8):
        for smooth in (True, False):
            for nu in (0.1, 0.03, 0.01, 0.003, 0.001):
                m, g, psi0, t = setup(K, nu, smooth)
                with torch.no_grad():
                    ps, it, _ = m.solve(torch.eye(N, dtype=CT), g, psi0)
                out[f"K={K},smooth={smooth},nu={nu}"] = dict(start=R.rel_err(psi0, t), layer=R.rel_err(ps, t), picard=it)
                print(K, smooth, nu, out[f"K={K},smooth={smooth},nu={nu}"], flush=True)
    json.dump(out, open(f"results/chapter_bias_N{N}.json", "w"), indent=1)


def run_memory():
    m, g, psi0, t = setup(4)
    with torch.no_grad():
        _, it, _ = m.solve(torch.eye(N, dtype=CT), g[:MTR], psi0[:MTR])
    mm = R.memory(m, torch.eye(N, dtype=CT), g[:MTR], psi0[:MTR], t[:MTR], it, check_grad=(N <= 512))
    print(json.dumps(mm))
    json.dump(mm, open(f"results/chapter_memory_N{N}.json", "w"), indent=1)


if __name__ == "__main__":
    dict(train=run_train, bias=run_bias, memory=run_memory)[MODE]()
