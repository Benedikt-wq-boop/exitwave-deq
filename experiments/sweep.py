"""Step 4: xi sweep.  rho = (1 + xi) L_S.

python sweep.py forward N   -> reconstruction error, Picard iterations, memory (Phi = I)
python sweep.py train  N    -> certified adaptive training (Algorithm 3.2, original certificate)
"""
import json, math, sys, time
import torch

MODE, N_ARG = sys.argv[1], sys.argv[2]
sys.argv = ["run.py", N_ARG, "0"]
import run as R
import diag as D
import run_adaptive as RA
from exitwave_deq import ExitWaveDEQ, Hyper

XIS = (1.0, 0.5, 0.2, 0.1)
N = int(N_ARG)
D.N = N


def forward():
    out = {}
    for K in (4, 8):
        op, t_raw, gt_raw = D.problem(K)
        for nu in (0.1, 0.01):
            for xi in XIS:
                m = ExitWaveDEQ(op, Hyper(xi=xi, nu=nu))
                g, psi0, t = m.prepare(gt_raw, t_raw)
                I = torch.eye(N, dtype=R.CT)
                t0 = time.perf_counter()
                with torch.no_grad():
                    ps, it, _ = m.solve(I, g, psi0)
                    lin = m.linearise(ps, I, g, psi0)
                row = dict(c=m.c, c_loc=lin["c_loc"].mean().item(), picard=it,
                           t_solve=time.perf_counter() - t0, spectral=D.rel_err(psi0, t)["mean"],
                           layer=D.rel_err(ps, t)["mean"])
                if K == 4 and nu == 0.1:                  # memory: unrolled vs closed form
                    mm = R.memory(m, I, g[:16], psi0[:16], t[:16], it, check_grad=False)
                    row.update(unrolled_MB=(mm["unrolled_tape"] - mm["Phi"]) / 2 ** 20,
                               closed_MB=mm["closed_form_state"] / 2 ** 20)
                out[f"K={K},nu={nu},xi={xi}"] = row
                print(K, nu, xi, json.dumps({k: round(v, 4) for k, v in row.items()}), flush=True)
    json.dump(out, open(f"results/sweep_forward_N{N}.json", "w"), indent=1)


def train():
    out = {}
    op, t_raw, gt_raw = R.make_problem()                  # same data as the earlier training runs
    for xi in XIS:
        m = ExitWaveDEQ(op, Hyper(xi=xi))
        g, psi0, t = m.prepare(gt_raw, t_raw)
        B = R.B_TR
        I = torch.eye(N, dtype=R.CT)
        Phi, psi, hist, final = RA.train(m, I.clone(), g[:B], psi0[:B], t[:B], "orig", 60)
        with torch.no_grad():
            pse, pic_te, _ = m.solve(Phi, g[B:], psi0[B:])
            ps0, _, _ = m.solve(I, g[B:], psi0[B:])
        final.update(c=m.c, rel_train=R.rel_err(psi, t[:B]), rel_test=R.rel_err(pse, t[B:]),
                     rel_test_init=R.rel_err(ps0, t[B:]),
                     mean_order=sum(h["order"] for h in hist) / len(hist),
                     max_order=max(h["order"] for h in hist),
                     picard_test=pic_te,
                     loss0=hist[0]["loss"],
                     overest=sorted(h["overest"] for h in hist)[len(hist) // 2])
        out[str(xi)] = dict(final=final, hist=hist)
        print(xi, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in final.items()}), flush=True)
    json.dump(out, open(f"results/sweep_train_N{N}.json", "w"), indent=1)


if __name__ == "__main__":
    forward() if MODE == "forward" else train()
