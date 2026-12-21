"""Adaptive Neumann order with four certificates.

python run_adaptive.py N [iters] [modes]   -> results/adaptive_N{N}.json
modes: comma list of orig, resid, look, rate
"""
import json, sys, time
import torch

N_ARG = sys.argv[1]
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 60
MODES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["orig", "resid", "look", "rate"]
sys.argv = ["run.py", N_ARG, "0"]
import run as R                                          # problem set-up and helpers
from exitwave_deq import ExitWaveDEQ, Hyper, cayley, polar

N_MAX = 30


def certified_direction(m, lin, Phi, r0, mode):
    """Raise n until ||S_n|| > (1+tb)/tb * eps_n.  Returns S, info."""
    hp = m.hp
    fac = (1 + hp.theta_bar) / hp.theta_bar
    Mb, cl = lin["Mbar"], lin["c_loc"]
    ahead = dict(orig=0, resid=1, rate=1, look=2)[mode]   # look-ahead terms the certificate needs
    rs = [r0]
    s = r0.clone()
    applications = 0
    for n in range(N_MAX + 1):
        while len(rs) < n + 1 + ahead:
            rs.append(m.JpsiT(rs[-1], lin, Phi)); applications += 1
        if n > 0:
            s = s + rs[n]
        S = m.tangent(s, lin, Phi)
        gn = S.norm().item()
        rn = rs[n].norm(dim=1)
        if mode == "orig":                               # Theorem H.4
            eps = (Mb * cl / (1 - cl) * rn).mean().item()
        elif mode == "resid":                            # ||tail|| <= ||r_{n+1}|| / (1 - c_loc)
            eps = (Mb * rs[n + 1].norm(dim=1) / (1 - cl)).mean().item()
        elif mode == "look":                             # exact first tail term + bound on the rest
            lead = m.tangent(rs[n + 1], lin, Phi).norm().item()
            rest = (Mb * rs[n + 2].norm(dim=1) / (1 - cl)).mean().item()
            eps = lead + rest
        elif mode == "rate":                             # heuristic, measured contraction rate
            q = (rs[n + 1].norm() / rs[n].norm()).item()
            eps = m.tangent(rs[n + 1], lin, Phi).norm().item() / (1 - q)
        if gn > fac * eps:
            return S, dict(status="step", order=n, gnorm=gn, eps_hat=eps, applications=applications)
        if gn + eps <= hp.eps_tol:
            return S, dict(status="stationary", order=n, gnorm=gn, eps_hat=eps, applications=applications)
    return S, dict(status="order_cap", order=n, gnorm=gn, eps_hat=eps, applications=applications)


@torch.no_grad()
def train(m, Phi, g, psi0, tgt, mode, iters):
    hp = m.hp
    psi, pic, err = m.solve(Phi, g, psi0)
    L, per = m.loss(psi, tgt)
    hist, t_dir, t_all, status = [], 0.0, time.perf_counter(), "iters"
    for k in range(iters):
        lin = m.linearise(psi, Phi, g, psi0)
        r0 = psi - tgt
        t1 = time.perf_counter()
        S, info = certified_direction(m, lin, Phi, r0, mode)
        t_dir += time.perf_counter() - t1
        s_ex, _ = R.exact_s(m, lin, Phi, r0)             # diagnostics only
        S_ex = m.tangent(s_ex, lin, Phi)
        de = (S - S_ex).norm().item()
        rec = dict(k=k, loss=L.item(), true_gnorm=S_ex.norm().item(), dir_err=de, cos=R.cos(S, S_ex),
                   overest=info["eps_hat"] / de if de > 0 else None,
                   valid=info["eps_hat"] >= de, **info)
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
            L_new, per_new = m.loss(psi_new, tgt)
            e_new = (err_new * (torch.sqrt(2 * per_new) + 0.5 * err_new)).mean()
            if L_new <= L - hp.sigma * alpha * gn ** 2 - (e_old + e_new):
                ok = True
                break
            alpha *= hp.beta_ls
        rec.update(alpha=alpha, backtracks=nb)
        if not ok:
            status = "linesearch_failed"
            break
        Phi, psi, err, L, per, pic = Phi_new, psi_new, err_new, L_new, per_new, pic_new
        if (k + 1) % 20 == 0:
            Phi = polar(Phi)
            psi, pic, err = m.solve(Phi, g, psi0, init=psi)
            L, per = m.loss(psi, tgt)
    lin = m.linearise(psi, Phi, g, psi0)
    s_ex, _ = R.exact_s(m, lin, Phi, psi - tgt)
    final = dict(loss=L.item(), true_gnorm=m.tangent(s_ex, lin, Phi).norm().item(), status=status,
                 steps=sum("alpha" in h for h in hist) - (status == "linesearch_failed"),
                 time=time.perf_counter() - t_all, time_dir=t_dir)
    return Phi, psi, hist, final


def main():
    op, psi_true, g_tilde = R.make_problem()
    m = ExitWaveDEQ(op, Hyper())
    g, psi0, tgt = m.prepare(g_tilde, psi_true)
    B = R.B_TR
    gtr, p0tr, ttr = g[:B], psi0[:B], tgt[:B]
    gte, p0te, tte = g[B:], psi0[B:], tgt[B:]
    Phi0 = torch.eye(R.N, dtype=R.CT)
    out = dict(N=R.N, runs={})
    for mode in MODES:
        Phi, psi, hist, final = train(m, Phi0.clone(), gtr, p0tr, ttr, mode, ITERS)
        with torch.no_grad():
            pse, _, _ = m.solve(Phi, gte, p0te)
        final.update(rel_train=R.rel_err(psi, ttr), rel_test=R.rel_err(pse, tte),
                     test_loss=m.loss(pse, tte)[0].item())
        out["runs"][mode] = dict(final=final, hist=hist)
        print(mode, json.dumps(final), flush=True)
    json.dump(out, open(f"results/adaptive_N{R.N}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
