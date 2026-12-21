"""Algorithm 6.1 of the thesis: certified dictionary training.

Per iteration: forward Picard solves -> linearise -> adaptive Neumann order with the certificate of
Theorem 3.4 -> Armijo line search on the computed loss with error bars (Prop. 6.6) -> Cayley update
Phi <- Phi Cay(-alpha S) in the right chart (Remark 3.11) -> polar retraction every 20 iterations.
"""
import time
import torch
from .core import cayley, polar


@torch.no_grad()
def certified_direction(m, lin, Phi, r0, n_max=30):
    """Raise the Neumann order n until ||S_n|| > (1+theta)/theta * eps_n  (step) or
    ||S_n|| + eps_n <= eps_tol (stationary).  eps_n = mean_j Mbar_j c_loc_j/(1-c_loc_j) ||r_n,j||.
    Returns (S, info).  S is the direction in the right chart: the gradient is Phi S Phi^H."""
    hp = m.hp
    fac = (1 + hp.theta_bar) / hp.theta_bar
    cert = lin["Mbar"] * lin["c_loc"] / (1 - lin["c_loc"])
    r, s = r0.clone(), r0.clone()
    for n in range(n_max + 1):
        if n > 0:
            r = m.JpsiT(r, lin, Phi)
            s = s + r
        S = m.tangent(s, lin, Phi)                      # forms the N x N matrix; see Lemma 6.8 for O(m^2 N)
        gn, eps = S.norm().item(), (cert * r.norm(dim=1)).mean().item()
        if gn > fac * eps:
            return S, dict(status="step", order=n, gnorm=gn, eps_hat=eps)
        if gn + eps <= hp.eps_tol:
            return S, dict(status="stationary", order=n, gnorm=gn, eps_hat=eps)
    return S, dict(status="order_cap", order=n, gnorm=gn, eps_hat=eps)


def _loss_bar(err, per):
    """Lemma 6.9: |l(psi_hat) - l(psi*)| <= e (||psi_hat - target|| + e/2), averaged over samples."""
    return (err * (torch.sqrt(2 * per) + 0.5 * err)).mean()


@torch.no_grad()
def train(m, g, psi0, target, Phi0=None, iters=60, n_max=30, polar_every=20, log=None, stop=None):
    """Full-batch certified training.  g (B,K,N) transformed data, psi0 (B,N) anchors, target (B,N)
    normalised and phase-normalised targets.  stop: optional callable, checked before every iteration;
    returning True ends training after the last accepted step.  Returns (Phi, history).
    Soft threshold only (diagnostics, the algorithm is unchanged): every record also holds
    kink_margin = min_i ||u_i| - kappa| / kappa (strict complementarity, Assumption 3.1, needs > 0) and
    active_changes = number of code coefficients whose active status |u_i| > kappa changed since the previous
    iterate (Chapter 3 analyses one smooth piece, i.e. a fixed active set)."""
    hp = m.hp
    N = psi0.shape[1]
    Phi = torch.eye(N, dtype=psi0.dtype) if Phi0 is None else Phi0.clone()
    psi, pic, err = m.solve(Phi, g, psi0)
    L, per = m.loss(psi, target)
    hist, prev_act = [], None
    for k in range(iters):
        if stop is not None and stop():
            break
        t0 = time.perf_counter()
        lin = m.linearise(psi, Phi, g, psi0)
        S, info = certified_direction(m, lin, Phi, psi - target, n_max)
        rec = dict(k=k, loss=L.item(), picard=pic, **info)
        extra = ""
        if not hp.smooth:
            act = lin["act"]
            rec.update(kink_margin=(lin["margin"].min() / m.kappa).item(),
                       active_changes=None if prev_act is None else int((act != prev_act).sum()))
            prev_act = act
            extra = (f" kink={rec['kink_margin']:.2e}kappa"
                     + ("" if rec["active_changes"] is None else f" active_changes={rec['active_changes']}"))
        hist.append(rec)
        if log:
            log(f"k={k:3d} loss={L.item():.6e} |S|={info['gnorm']:.3e} eps={info['eps_hat']:.3e} "
                f"order={info['order']} {info['status']}{extra}")
        if info["status"] != "step":
            break
        gn = info["gnorm"]
        e_old = _loss_bar(err, per)
        alpha, accepted = hp.s0, False
        for nb in range(hp.max_backtrack):
            Phi_new = Phi @ cayley(-alpha * S)
            psi_new, pic_new, err_new = m.solve(Phi_new, g, psi0, init=psi)      # warm start
            L_new, per_new = m.loss(psi_new, target)
            if L_new <= L - hp.sigma * alpha * gn ** 2 - (e_old + _loss_bar(err_new, per_new)):
                accepted = True
                break
            alpha *= hp.beta_ls
        rec.update(alpha=alpha, backtracks=nb, seconds=time.perf_counter() - t0)
        if not accepted:
            rec["status"] = "linesearch_failed"
            break
        Phi, psi, err, L, per, pic = Phi_new, psi_new, err_new, L_new, per_new, pic_new
        if polar_every and (k + 1) % polar_every == 0:                         # round-off only
            Phi = polar(Phi)
            psi, pic, err = m.solve(Phi, g, psi0, init=psi)
            L, per = m.loss(psi, target)
    return Phi, hist
