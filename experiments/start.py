"""Better starting points psi0 for the anchored layer.

python start.py forward N   -> results/start_forward_N{N}.json
python start.py train   N   -> results/start_train_N{N}.json  (certified Algorithm 3.2)
"""
import json, math, sys, time
import torch

MODE, N_ARG = sys.argv[1], sys.argv[2]
sys.argv = ["run.py", N_ARG, "0"]
import run as R
import diag as D
import run_adaptive as RA
from exitwave_deq import ExitWaveDEQ, Hyper

N = int(N_ARG)
D.N = N
CT = R.CT


@torch.no_grad()
def spectral_opt(m, gt, iters=500, tol=1e-12):
    """Leading eigenvector of A^H diag(T(y)) A with T(y) = (y-1)/(y+sqrt(K)-1), y = I/mean(I).
    T >= -1/(sqrt(K)-1), so A^H diag(T) A + K/(sqrt(K)-1) I is positive semidefinite (A^H A = K I)."""
    op, K = m.op, m.op.K
    y = gt / gt.mean(dim=(1, 2), keepdim=True)
    T = (y - 1) / (y + math.sqrt(K) - 1)
    shift = K / (math.sqrt(K) - 1)
    gen = torch.Generator().manual_seed(0)
    v = torch.randn(gt.shape[0], op.N, generator=gen, dtype=torch.float64).to(CT)
    v = v / v.norm(dim=1, keepdim=True)
    for _ in range(iters):
        vn = op.AH(T * op.A(v)) + shift * v
        vn = vn / vn.norm(dim=1, keepdim=True)
        done = (vn - v).norm(dim=1).max() < tol
        v = vn
        if done:
            break
    lam = torch.sqrt(op.N * gt.sum(dim=(1, 2)) / op.fro2)   # same scale estimate as the code
    return m.phase_normalise(lam[:, None] * v)


@torch.no_grad()
def gs(op, gt, psi, iters):
    amp = gt.sqrt()
    for _ in range(iters):
        a = op.A(psi)
        psi = op.AH(amp * a / a.abs().clamp_min(1e-300)) / op.K
    return psi


def starts(m, gt, psi0_spec, budgets=(50, 200, 1000)):
    """Returns {name: (psi0, seconds)}."""
    out = {"spectral": (psi0_spec, 0.0)}
    t0 = time.perf_counter(); so = spectral_opt(m, gt); out["spectral_opt"] = (so, time.perf_counter() - t0)
    for base_name, base in (("spectral", psi0_spec), ("spectral_opt", so)):
        for T in budgets:
            t0 = time.perf_counter()
            p = m.phase_normalise(gs(m.op, gt, base, T))
            out[f"gs{T}<{base_name}"] = (p, time.perf_counter() - t0)
    return out


def forward():
    res = {}
    for K in (4, 8):
        op, t_raw, gt_raw = D.problem(K)
        for nu in (0.1, 0.01):
            m = ExitWaveDEQ(op, Hyper(nu=nu))
            g, psi0, t = m.prepare(gt_raw, t_raw)
            gt = gt_raw / gt_raw.amax(dim=(1, 2), keepdim=True)
            I = torch.eye(N, dtype=CT)
            if nu == 0.1:
                st = starts(m, gt, psi0)
            for name, (p0, sec) in st.items():
                t0 = time.perf_counter()
                with torch.no_grad():
                    ps, it, _ = m.solve(I, g, p0)
                row = dict(start=D.rel_err(p0, t)["mean"], start_median=D.rel_err(p0, t)["median"],
                           layer=D.rel_err(ps, t)["mean"], layer_median=D.rel_err(ps, t)["median"],
                           frac_layer_below_0p1=D.rel_err(ps, t)["frac_below_0p1"],
                           t_start=sec, t_layer=time.perf_counter() - t0, picard=it,
                           norm_ratio=(p0.norm(dim=1) / t.norm(dim=1)).mean().item())
                res[f"K={K},nu={nu},{name}"] = row
                print(K, nu, f"{name:22s}", " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    json.dump(res, open(f"results/start_forward_N{N}.json", "w"), indent=1)


def train():
    out = {}
    for K in (4, 8):
        if K == 4:
            op, t_raw, gt_raw = R.make_problem()               # same data as the earlier training runs
        else:
            D.B = R.B_TR + R.B_TE
            op, t_raw, gt_raw = D.problem(8)
        for nu, start in ((0.1, "spectral"), (0.1, "gs50<spectral_opt"), (0.01, "gs50<spectral_opt")):
            m = ExitWaveDEQ(op, Hyper(nu=nu))
            g, psi0, t = m.prepare(gt_raw, t_raw)
            gt = gt_raw / gt_raw.amax(dim=(1, 2), keepdim=True)
            if start != "spectral":
                psi0 = m.phase_normalise(gs(op, gt, spectral_opt(m, gt), 50))
            B = R.B_TR
            I = torch.eye(N, dtype=CT)
            Phi, psi, hist, final = RA.train(m, I.clone(), g[:B], psi0[:B], t[:B], "orig", 60)
            with torch.no_grad():
                pse, _, _ = m.solve(Phi, g[B:], psi0[B:])
                ps0, _, _ = m.solve(I, g[B:], psi0[B:])
                pst0, _, _ = m.solve(I, g[:B], psi0[:B])
            final.update(start_train=R.rel_err(psi0[:B], t[:B]), start_test=R.rel_err(psi0[B:], t[B:]),
                         rel_train_init=R.rel_err(pst0, t[:B]), rel_train=R.rel_err(psi, t[:B]),
                         rel_test_init=R.rel_err(ps0, t[B:]), rel_test=R.rel_err(pse, t[B:]),
                         loss0=hist[0]["loss"], mean_order=sum(h["order"] for h in hist) / len(hist),
                         max_order=max(h["order"] for h in hist))
            key = f"K={K},nu={nu},{start}"
            out[key] = dict(final=final, hist=hist)
            print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in final.items()}), flush=True)
    json.dump(out, open(f"results/start_train_N{N}.json", "w"), indent=1)


if __name__ == "__main__":
    forward() if MODE == "forward" else train()
