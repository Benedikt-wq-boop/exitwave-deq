"""Does the whole algorithm also work with the SOFT THRESHOLD instead of the smooth shrinkage?

Same pipeline for both shrinkages (Hyper(smooth=True / False)): data -> Phi-free anchor (spectral_opt + 50 GS)
-> Picard -> certified training (training.train logic: adaptive Neumann order, Armijo with loss error bars,
Cayley) -> test on new samples.  At EVERY training iterate the conditions the theory needs are measured:

  margin      min_i | |u_i| - kappa | / kappa over all code coefficients u = Phi^H u(psi*)  (distance to the kink
              of the soft threshold; strict complementarity, Assumption 3.1, needs margin > 0)
  flips       number of code coefficients whose active status (|u_i| > kappa) changed since the last iterate
              (Chapter 3, (S2)-(S3), works on ONE smooth piece = one active set)
  cert_ok     ||S_cert - S_exact|| <= eps_hat   (Theorem 3.4 certificate is a true bound; S_exact = Neumann
              series to round-off, tol 1e-14)
  fd          one-sided finite-difference slopes of the loss along the unit direction -S_exact/||S_exact||
              (h = 1e-6, both sides) vs. the predicted slope -||S_exact||: equal on a smooth piece, different
              at a kink.
Run from the repo root:  python experiments/soft_check.py   -> results/soft_check.json
"""
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exitwave import ExitWaveDEQ, ForwardOp, Hyper, make_anchor, rel_err
from exitwave.core import cayley, polar
from exitwave.problems import phase_factors, phase_factors_2d, sample, sample_2d, CT
from exitwave.training import certified_direction, _loss_bar

torch.set_default_dtype(torch.float64)
H = 1e-6


def data(dim, kind, B, seed, n):
    if dim == 1:
        op = ForwardOp(phase_factors(n, 8))
        psi = sample(kind, B, n, seed=seed, sparsity=0.1)
    else:
        op = ForwardOp(phase_factors_2d(n, 8))
        psi = sample_2d(kind, B, n, seed=seed, sparsity=0.1)
    return op, psi


def prepared(m, psi):
    g, _, t = m.prepare(m.op.A(psi).abs() ** 2, psi)
    psi0 = make_anchor(m, (g + m.hp.delta) ** 2 - m.hp.delta ** 2)          # Phi-free anchor (default)
    return g, psi0, t


@torch.no_grad()
def exact_s(m, lin, Phi, r0, tol=1e-14, cap=400):
    r, s = r0.clone(), r0.clone()
    for n in range(1, cap + 1):
        r = m.JpsiT(r, lin, Phi)
        s = s + r
        if r.norm() <= tol * r0.norm():
            break
    return s, n


@torch.no_grad()
def loss_at(m, Phi, D, a, g, psi0, t, init):
    psi, _, _ = m.solve(Phi @ cayley(-a * D), g, psi0, init=init)
    return m.loss(psi, t)[0].item()


@torch.no_grad()
def diagnostics(m, Phi, psi, g, psi0, t, lin, S, info, prev_act):
    kap = m.kappa
    mod = lin["mod"]
    s_ex, n_ex = exact_s(m, lin, Phi, psi - t)
    S_ex = m.tangent(s_ex, lin, Phi)
    dir_err = (S - S_ex).norm().item()
    gn = S_ex.norm().item()
    D = S_ex / gn
    L0 = m.loss(psi, t)[0].item()
    Lp, Lm = loss_at(m, Phi, D, H, g, psi0, t, psi), loss_at(m, Phi, D, -H, g, psi0, t, psi)
    act = mod > kap
    return dict(
        margin=((mod - kap).abs().min() / kap).item(),
        near_kink=int(((mod - kap).abs() < 1e-3 * kap).sum()),
        active_frac=act.double().mean().item(),
        flips=None if prev_act is None else int((act != prev_act).sum()),
        exact_order=n_ex, dir_err=dir_err, eps_hat=info["eps_hat"], cert_ok=dir_err <= info["eps_hat"],
        cos=(S * S_ex.conj()).real.sum().item() / (S.norm() * gn).item(),
        slope_pred=-gn, slope_fwd=(Lp - L0) / H, slope_bwd=(L0 - Lm) / H,
    ), act


@torch.no_grad()
def run(cfg, smooth):
    dim, n, kind, B, iters = cfg["dim"], cfg["n"], cfg["kind"], cfg["B"], cfg["iters"]
    op, psi_tr = data(dim, kind, B, 1, n)
    _, psi_te = data(dim, kind, B, 101, n)
    m = ExitWaveDEQ(op, Hyper(nu=0.01, smooth=smooth))
    g, psi0, t = prepared(m, psi_tr)
    g_te, psi0_te, t_te = prepared(m, psi_te)
    N = op.N
    Phi = torch.eye(N, dtype=CT)
    t_all = time.perf_counter()
    psi, pic, err = m.solve(Phi, g, psi0)
    L, per = m.loss(psi, t)
    out = dict(train_err_I=rel_err(psi, t), anchor_err=rel_err(psi0, t), picard_I=pic,
               test_err_I=rel_err(m.solve(Phi, g_te, psi0_te)[0], t_te), steps=[])
    prev_act, hp = None, m.hp
    for k in range(iters):
        lin = m.linearise(psi, Phi, g, psi0)
        S, info = certified_direction(m, lin, Phi, psi - t, hp.n_max)
        rec, prev_act = diagnostics(m, Phi, psi, g, psi0, t, lin, S, info, prev_act)
        rec.update(k=k, loss=L.item(), picard=pic, **info)
        out["steps"].append(rec)
        print(f"  {'smooth' if smooth else 'soft  '} k={k:2d} loss={L.item():.6e} order={info['order']} "
              f"{info['status']} margin={rec['margin']:.2e} flips={rec['flips']} cert_ok={rec['cert_ok']} "
              f"slopes pred/fwd/bwd={rec['slope_pred']:.4e}/{rec['slope_fwd']:.4e}/{rec['slope_bwd']:.4e}",
              flush=True)
        if info["status"] != "step":
            break
        gn, e_old = info["gnorm"], _loss_bar(err, per)
        alpha, ok = hp.s0, False
        for nb in range(hp.max_backtrack):
            Phi_new = Phi @ cayley(-alpha * S)
            psi_new, pic_new, err_new = m.solve(Phi_new, g, psi0, init=psi)
            L_new, per_new = m.loss(psi_new, t)
            if L_new <= L - hp.sigma * alpha * gn ** 2 - (e_old + _loss_bar(err_new, per_new)):
                ok = True
                break
            alpha *= hp.beta_ls
        rec.update(alpha=alpha, backtracks=nb, accepted=ok)
        if not ok:
            rec["status"] = "linesearch_failed"
            break
        Phi, psi, err, L, per, pic = Phi_new, psi_new, err_new, L_new, per_new, pic_new
        if (k + 1) % 20 == 0:
            Phi = polar(Phi)
            psi, pic, err = m.solve(Phi, g, psi0, init=psi)
            L, per = m.loss(psi, t)
    st = out["steps"]
    out.update(seconds=time.perf_counter() - t_all, final_loss=L.item(), loss0=st[0]["loss"],
               train_err=rel_err(psi, t), test_err=rel_err(m.solve(Phi, g_te, psi0_te)[0], t_te),
               n_steps=sum(1 for s in st if s.get("accepted")), statuses=sorted({s["status"] for s in st}),
               orders=[s["order"] for s in st], all_cert_ok=all(s["cert_ok"] for s in st),
               min_margin=min(s["margin"] for s in st), max_near_kink=max(s["near_kink"] for s in st),
               total_flips=sum(s["flips"] or 0 for s in st),
               max_slope_mismatch=max(abs(s["slope_fwd"] - s["slope_bwd"]) / abs(s["slope_pred"]) for s in st),
               max_slope_vs_pred=max(abs(0.5 * (s["slope_fwd"] + s["slope_bwd"]) - s["slope_pred"]) /
                                     abs(s["slope_pred"]) for s in st),
               unitarity=(Phi.mH @ Phi - torch.eye(N, dtype=CT)).abs().max().item())
    return out


CONFIGS = [
    dict(name="1D N=256 K=8 gaussian (Chapter 6)", dim=1, n=256, kind="gaussian", B=16, iters=60),
    dict(name="1D N=256 K=8 sparse_identity", dim=1, n=256, kind="sparse_identity", B=16, iters=60),
    dict(name="2D n=32 K=8 gaussian", dim=2, n=32, kind="gaussian", B=8, iters=20),
    dict(name="2D n=32 K=8 sparse_identity", dim=2, n=32, kind="sparse_identity", B=8, iters=20),
]

if __name__ == "__main__":
    res = dict(nu=0.01, h_fd=H, configs={})
    for cfg in CONFIGS:
        print(cfg["name"], flush=True)
        res["configs"][cfg["name"]] = {"config": cfg, "smooth": run(cfg, True), "soft": run(cfg, False)}
        for sh in ("smooth", "soft"):
            r = res["configs"][cfg["name"]][sh]
            print(f"  == {sh}: steps {r['n_steps']}, orders {min(r['orders'])}-{max(r['orders'])}, cert_ok "
                  f"{r['all_cert_ok']}, train {r['train_err_I']:.4e}->{r['train_err']:.4e}, test "
                  f"{r['test_err_I']:.4e}->{r['test_err']:.4e}, min margin {r['min_margin']:.2e}, flips "
                  f"{r['total_flips']}, slope mismatch {r['max_slope_mismatch']:.2e}, {r['seconds']:.0f} s",
                  flush=True)
    out = ROOT / "results" / "soft_check.json"
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out.relative_to(ROOT))
