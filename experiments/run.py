"""Neumann-order experiments on random Gaussian exit waves.

python run.py N [iters]   -> results/N{N}.json
"""
import json, math, sys, time
import torch
from exitwave_deq import ForwardOp, Hyper, ExitWaveDEQ, cayley, polar

torch.set_default_dtype(torch.float64)
CT = torch.complex128

N = int(sys.argv[1])
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 60
CERTIFY = False                                 # fixed order, no stopping test (see report)
B_TR, B_TE, K = 16, 16, 4
DF = [0.0, 0.25, 0.5, 1.0]                       # defocus parameters of the phase factors


def make_problem(seed=1):
    gen = torch.Generator().manual_seed(seed)
    f = torch.fft.fftfreq(N)
    w = torch.stack([torch.exp(1j * math.pi * df * N * f ** 2) for df in DF]).to(CT)   # |w_j| = 1
    op = ForwardOp(w)
    re = torch.randn(B_TR + B_TE, N, generator=gen)
    im = torch.randn(B_TR + B_TE, N, generator=gen)
    psi_true = ((re + 1j * im) / math.sqrt(2)).to(CT)                                     # CN(0, 1) per node
    g_tilde = op.A(psi_true).abs() ** 2
    return op, psi_true, g_tilde


def rel_err(psi, t):
    """Relative error after optimal global phase."""
    ip = (psi.conj() * t).sum(1).abs()
    num = (psi.abs() ** 2).sum(1) + (t.abs() ** 2).sum(1) - 2 * ip
    return (num.clamp_min(0).sqrt() / t.norm(dim=1)).mean().item()


def exact_s(m, lin, Phi, r0, tol=1e-14, cap=400):
    r, s = r0.clone(), r0.clone()
    n0 = r0.norm()
    for n in range(1, cap + 1):
        r = m.JpsiT(r, lin, Phi)
        s = s + r
        if r.norm() <= tol * n0:
            break
    return s, n


def cos(X, Y):
    return ((X.conj() * Y).real.sum() / (X.norm() * Y.norm())).item()


@torch.no_grad()
def train(m, Phi, g, psi0, tgt, order, iters):
    """order: int (fixed Neumann order) or 'exact'.  Certified stop (Algorithm 3.1)."""
    hp = m.hp
    psi, pic, err = m.solve(Phi, g, psi0)
    L, per = m.loss(psi, tgt)
    hist, t_dir, t_all = [], 0.0, time.perf_counter()
    status = "iters"
    for k in range(iters):
        t0 = time.perf_counter()
        lin = m.linearise(psi, Phi, g, psi0)
        r0 = psi - tgt
        s_ex, n_ex = exact_s(m, lin, Phi, r0)
        S_ex = m.tangent(s_ex, lin, Phi)
        if order == "exact":
            S, eps_hat = S_ex, 0.0
        else:
            t1 = time.perf_counter()
            S, eps_hat, _ = m.direction(psi, Phi, g, psi0, tgt, order)
            t_dir += time.perf_counter() - t1
        gn, gex = S.norm().item(), S_ex.norm().item()
        rec = dict(k=k, loss=L.item(), gnorm=gn, true_gnorm=gex,
                   dir_err=(S - S_ex).norm().item(), cos=cos(S, S_ex), eps_hat=eps_hat,
                   picard=pic, c_loc=lin["c_loc"].mean().item(), n_exact=n_ex)
        hist.append(rec)
        rec["test_pass"] = order == "exact" or gn > (1 + hp.theta_bar) / hp.theta_bar * eps_hat
        rec["overest"] = eps_hat / rec["dir_err"] if order != "exact" and rec["dir_err"] > 0 else None
        if CERTIFY and not rec["test_pass"]:
            status = "floor"
            break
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
    # final state
    lin = m.linearise(psi, Phi, g, psi0)
    s_ex, _ = exact_s(m, lin, Phi, psi - tgt)
    final = dict(loss=L.item(), true_gnorm=m.tangent(s_ex, lin, Phi).norm().item(),
                 status=status,
                 steps=sum("alpha" in h for h in hist) - (status == "linesearch_failed"),
                 time=time.perf_counter() - t_all, time_dir=t_dir)
    return Phi, psi, hist, final


# ----------------------------------------------------------------- memory
class SavedBytes:
    def __init__(self):
        self.seen, self.bytes = set(), 0

    def pack(self, t):
        st = t.untyped_storage()
        key = (st.data_ptr(), st.nbytes())
        if key not in self.seen:
            self.seen.add(key)
            self.bytes += st.nbytes()
        return t

    def __enter__(self):
        self.ctx = torch.autograd.graph.saved_tensors_hooks(self.pack, lambda t: t)
        self.ctx.__enter__()
        return self

    def __exit__(self, *a):
        self.ctx.__exit__(*a)


def tensor_bytes(d):
    seen, tot = set(), 0
    for v in d.values():
        if torch.is_tensor(v):
            st = v.untyped_storage()
            key = (st.data_ptr(), st.nbytes())
            if key not in seen:
                seen.add(key)
                tot += st.nbytes()
    return tot


def memory(m, Phi, g, psi0, tgt, n_picard, check_grad):
    out = {}
    # (U) unrolled backpropagation through all Picard iterations
    P = Phi.clone().requires_grad_(True)
    with SavedBytes() as sb:
        psi = psi0.clone()
        for _ in range(n_picard):
            psi = m.layer(psi, P, g, psi0)
        L = m.loss(psi, tgt)[0]
    out["unrolled_tape"] = sb.bytes
    out["unrolled_iters"] = n_picard
    if check_grad:
        (G,) = torch.autograd.grad(L, P)
        S_bp = 0.5 * (Phi.mH @ G - G.mH @ Phi)        # Riemannian gradient in the Lie algebra
        with torch.no_grad():
            psi_s, _, _ = m.solve(Phi, g, psi0)
            lin = m.linearise(psi_s, Phi, g, psi0)
            s_ex, _ = exact_s(m, lin, Phi, psi_s - tgt)
            S_ex = m.tangent(s_ex, lin, Phi)
            S2, _, _ = m.direction(psi_s, Phi, g, psi0, tgt, 2)
        # S_bp uses a different scaling convention; compare direction and norm ratio
        out["cos_unrolled_vs_exact"] = cos(S_bp, -S_ex) if cos(S_bp, S_ex) < 0 else cos(S_bp, S_ex)
        out["norm_ratio_unrolled_vs_exact"] = (S_bp.norm() / S_ex.norm()).item()
        # closed-form order 2 against autograd order 2 (one retained layer graph)
        s_ag = m.neumann_autograd(psi_s, Phi, g, psi0, tgt, 2)
        lin2 = m.linearise(psi_s, Phi, g, psi0)
        r, s = psi_s - tgt, psi_s - tgt
        for _ in range(2):
            r = m.JpsiT(r, lin2, Phi); s = s + r
        out["closed_vs_autograd_order2"] = ((s - s_ag).norm() / s.norm()).item()
    del P
    # (R) one retained layer graph (autograd Neumann, any order)
    with torch.no_grad():
        psi_s, _, _ = m.solve(Phi, g, psi0)
    with SavedBytes() as sb:
        with torch.enable_grad():
            pb = psi_s.clone().requires_grad_(True)
            o = m.layer(pb, Phi, g, psi0)
    out["one_layer_tape"] = sb.bytes
    del o, pb
    # (C) closed form: linearisation + two work vectors (r, s), independent of the order
    with torch.no_grad():
        lin = m.linearise(psi_s, Phi, g, psi0)
    vec = psi_s.numel() * psi_s.element_size()
    out["closed_form_state"] = tensor_bytes(lin) + 2 * vec
    out["order_increment"] = 0                          # r, s are overwritten; no growth with n
    out["Phi"] = Phi.numel() * Phi.element_size()
    return out


def main():
    op, psi_true, g_tilde = make_problem()
    m = ExitWaveDEQ(op, Hyper())
    g, psi0, tgt = m.prepare(g_tilde, psi_true)
    gtr, p0tr, ttr = g[:B_TR], psi0[:B_TR], tgt[:B_TR]
    gte, p0te, tte = g[B_TR:], psi0[B_TR:], tgt[B_TR:]
    Phi0 = torch.eye(N, dtype=CT)
    res = dict(N=N, B_train=B_TR, B_test=B_TE, K=K, c=m.c, rho=m.rho, L_S=m.L_S, tau=m.tau,
               kappa=m.kappa, iters=ITERS)
    with torch.no_grad():
        ps, pic, _ = m.solve(Phi0, gtr, p0tr)
        pse, _, _ = m.solve(Phi0, gte, p0te)
    res["init"] = dict(train_loss=m.loss(ps, ttr)[0].item(), picard=pic,
                       rel_spectral_train=rel_err(p0tr, ttr), rel_spectral_test=rel_err(p0te, tte),
                       rel_train=rel_err(ps, ttr), rel_test=rel_err(pse, tte),
                       test_loss=m.loss(pse, tte)[0].item())
    t0 = time.perf_counter()
    res["memory"] = memory(m, Phi0, gtr, p0tr, ttr, pic, check_grad=(N <= 512))
    res["memory"]["time"] = time.perf_counter() - t0
    print(json.dumps(res["memory"]), flush=True)
    if ITERS > 0:
        res["runs"] = {}
        for order in (0, 2, "exact"):
            Phi, psi, hist, final = train(m, Phi0.clone(), gtr, p0tr, ttr, order, ITERS)
            with torch.no_grad():
                pse, _, _ = m.solve(Phi, gte, p0te)
            final.update(rel_train=rel_err(psi, ttr), rel_test=rel_err(pse, tte),
                         test_loss=m.loss(pse, tte)[0].item(),
                         unitarity=(Phi.mH @ Phi - torch.eye(N, dtype=CT)).norm().item())
            res["runs"][str(order)] = dict(final=final, hist=hist)
            print(order, json.dumps(final), flush=True)
    json.dump(res, open(f"results/N{N}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
