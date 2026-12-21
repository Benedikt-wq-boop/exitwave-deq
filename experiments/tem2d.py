"""2D exit-wave reconstruction from full-size (default 2048 x 2048) synthetic TEM defocus images.

Data.  Exit waves with i.i.d. complex-normal Fourier coefficients CN(0,1) inside an n x n objective aperture
(sample_2d("gaussian"), seed 1; other distributions with --dist, see problems.KINDS_2D).
For every wave, K defocus images of size M x M are formed with the 2D chirp w_j =
exp(i pi Delta f_j |k|^2 / n), Delta f_j evenly spaced in [0, dfmax] (problems.full_size_images).
Because the wave is band-limited to the aperture, the detector pixels at stride M/n are EXACTLY |A_j psi|^2 of
the n x n model (checked below and in tests/test_2d.py), so reconstruction runs on N = n^2 spatial nodes.
Interactive version (option window, new test images for the trained model): experiments/tem2d_gui.py.

Why n x n and not M x M nodes: the dense dictionary Phi in U(N) needs 16 N^2 bytes (and Cayley/tangent
work matrices of the same size): N = 2048^2 would be ~2.8e14 bytes.  --n 0 (default) picks the largest
n dividing M whose estimated peak memory fits --mem-gb; with 8 GB that is n = 64 (N = 4096, Phi = 268 MB).

Pipeline (Chapter 6 defaults): normalisation (Remark 5.2) -> anchor make_anchor(spectral_opt, gs_iters=50)
-> Picard solve with Phi = I -> optional certified training (Algorithm 6.1) on the first --train samples,
evaluated on the remaining --test samples.

Run from the repo root:
    python experiments/tem2d.py                       # n auto (64), M 2048, K 8, 16+16 samples, 20 iterations
    python experiments/tem2d.py --iters 0             # reconstruction only
    python experiments/tem2d.py --n 32 --K 4 --save   # also writes data/tem2d_*.pt (images + waves)
    python experiments/tem2d.py --dist weak_phase_object --iters 0
Writes results/tem2d_[dist_]n{n}_M{M}_K{K}.json (no dist tag for gaussian).
"""
import argparse
import json
import math
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exitwave import ExitWaveDEQ, ForwardOp, Hyper, make_anchor, train, rel_err
from exitwave.problems import phase_factors_2d, full_size_images, to_real_space, sample_2d, random_unitary, KINDS_2D, CT
from exitwave.tem import GB, mem_estimate, choose_n, peak_memory_gb, anchor_settings

torch.set_default_dtype(torch.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--M", type=int, default=2048, help="detector size (M x M pixels)")
    ap.add_argument("--n", type=int, default=0, help="reconstruction grid n x n (must divide M); 0 = auto")
    ap.add_argument("--K", type=int, default=8, help="number of defocus images")
    ap.add_argument("--dfmax", type=float, default=1.0, help="Delta f_j evenly spaced in [0, dfmax]")
    ap.add_argument("--train", type=int, default=16, help="training samples")
    ap.add_argument("--test", type=int, default=16, help="test samples")
    ap.add_argument("--iters", type=int, default=20, help="certified training iterations (0 = reconstruction only)")
    ap.add_argument("--nu", type=float, default=0.01)
    ap.add_argument("--mem-gb", type=float, default=8.0, help="memory budget for choosing n")
    ap.add_argument("--dist", default="gaussian", choices=KINDS_2D, help="exit-wave distribution")
    ap.add_argument("--anchor", default="auto", choices=("auto", "spectral_opt", "spectral", "flat"))
    ap.add_argument("--save", action="store_true", help="write data/tem2d_*.pt (first full image stack, waves)")
    a = ap.parse_args()

    B, M, K = a.train + a.test, a.M, a.K
    training = a.iters > 0 and a.train > 0
    try:
        n = a.n or choose_n(M, K, B, training, a.mem_gb * GB)
    except ValueError as e:
        raise SystemExit(str(e))
    assert M % n == 0, "n must divide M"
    N, stride = n * n, M // n
    est = mem_estimate(n, M, K, B, training)
    print(f"M={M}  n={n}  N={N}  stride={stride}  K={K}  B={a.train}+{a.test}  "
          f"Phi={16 * N * N / GB:.3f} GB  est. peak={est / GB:.2f} GB", flush=True)
    if est > a.mem_gb * GB:
        print(f"WARNING: estimated peak {est / GB:.1f} GB exceeds --mem-gb {a.mem_gb}", flush=True)
    timing = {}

    # ---------------------------------------------------------------- data: full-size images
    t0 = time.perf_counter()
    psi_true = sample_2d(a.dist, B, n, seed=1, Phi0=random_unitary(N, 0) if a.dist == "sparse_dict" else None)
    gt_raw = torch.empty(B, K, N)
    img_stats, first = None, None
    for b in range(B):
        img = full_size_images(psi_true[b], n, M, K, a.dfmax)
        gt_raw[b] = img[:, ::stride, ::stride].reshape(K, N)
        if b == 0:
            img_stats = dict(min=img.min().item(), max=img.max().item(), mean=img.mean().item())
            if a.save:
                first = img.float().clone()
        del img
    timing["images"] = time.perf_counter() - t0
    print(f"generated {B}x{K} images of {M}x{M} in {timing['images']:.1f} s", flush=True)

    op = ForwardOp(phase_factors_2d(n, K, a.dfmax))
    model = op.A(psi_true).abs() ** 2
    consistency = ((model - gt_raw).abs().amax() / gt_raw.abs().amax()).item()
    print(f"max |subsampled image - |A psi|^2| / max = {consistency:.2e}", flush=True)

    # ---------------------------------------------------------------- anchor and reconstruction
    m = ExitWaveDEQ(op, Hyper(nu=a.nu))
    g, _, t = m.prepare(gt_raw, psi_true)
    scale = gt_raw.amax(dim=(1, 2))                                   # ||g~||_inf, undoes Remark 5.2
    gt = gt_raw / scale[:, None, None]
    t0 = time.perf_counter()
    start, gs_iters = anchor_settings(a.dist, a.anchor)                # gaussian: spectral_opt + GS50
    psi0 = make_anchor(m, gt, start, gs_iters=gs_iters)
    timing["anchor"] = time.perf_counter() - t0
    I = torch.eye(N, dtype=CT)
    t0 = time.perf_counter()
    ps_I, pic_I, bound_I = m.solve(I, g, psi0)
    timing["solve_identity"] = time.perf_counter() - t0
    tr, te = slice(0, a.train), slice(a.train, B)
    res = dict(anchor_train=rel_err(psi0[tr], t[tr]) if a.train else None,
               anchor_test=rel_err(psi0[te], t[te]) if a.test else None,
               layer_train_I=rel_err(ps_I[tr], t[tr]) if a.train else None,
               layer_test_I=rel_err(ps_I[te], t[te]) if a.test else None,
               picard_I=pic_I, max_picard_bound_I=bound_I.max().item())
    print(f"anchor  train {res['anchor_train']}  test {res['anchor_test']}", flush=True)
    print(f"layer (Phi=I)  train {res['layer_train_I']}  test {res['layer_test_I']}  picard {pic_I}  "
          f"({timing['anchor']:.1f} s anchor, {timing['solve_identity']:.1f} s solve)", flush=True)

    # ---------------------------------------------------------------- certified training (Algorithm 6.1)
    hist, Phi, ps_test = [], I, ps_I[te]
    if training:
        t0 = time.perf_counter()
        Phi, hist = train(m, g[tr], psi0[tr], t[tr], iters=a.iters, log=print)
        timing["train"] = time.perf_counter() - t0
        ps_tr, _, _ = m.solve(Phi, g[tr], psi0[tr])
        res.update(layer_train_Phi=rel_err(ps_tr, t[tr]),
                   unitarity=(Phi.mH @ Phi - I).norm().item(),
                   steps=sum(h["status"] == "step" for h in hist),
                   orders=[h["order"] for h in hist], final_status=hist[-1]["status"] if hist else None)
        if a.test:
            ps_test, _, _ = m.solve(Phi, g[te], psi0[te])
            res["layer_test_Phi"] = rel_err(ps_test, t[te])
        print(f"trained {len(hist)} it in {timing['train']:.0f} s: layer train {res['layer_train_Phi']}  "
              f"test {res.get('layer_test_Phi')}  |Phi^H Phi - I| = {res['unitarity']:.1e}", flush=True)

    peak = peak_memory_gb()
    print(f"peak memory {peak:.2f} GB (estimate {est / GB:.2f} GB)", flush=True)
    out = dict(config=dict(M=M, n=n, N=N, stride=stride, K=K, dfmax=a.dfmax, train=a.train, test=a.test,
                           iters=a.iters, nu=a.nu, seed=1, kind=f"{a.dist} (in n x n aperture)",
                           anchor=f"{start} + GS{gs_iters}", hyper=vars(m.hp)),
               constants=dict(c=m.c, rho=m.rho, L_S=m.L_S, tau=m.tau, kappa=m.kappa, lam=m.lam, mu=m.mu),
               image_stats_sample0=img_stats, consistency_max_rel=consistency, results=res, timing_s=timing,
               memory=dict(peak_gb=peak, estimate_gb=est / GB, Phi_gb=16 * N * N / GB), hist=hist)
    (ROOT / "results").mkdir(exist_ok=True)
    tag = "" if a.dist == "gaussian" else f"{a.dist}_"
    path = ROOT / "results" / f"tem2d_{tag}n{n}_M{M}_K{K}.json"
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path.relative_to(ROOT), flush=True)

    if a.save:                                                        # physical units (undo Remark 5.2)
        (ROOT / "data").mkdir(exist_ok=True)
        s_te = scale[te].sqrt()[:, None]
        torch.save(dict(images_sample0=first, stride=stride, n=n, M=M, K=K, dfmax=a.dfmax,
                        wave_true=to_real_space(t[te] * s_te, n).to(torch.complex64),
                        wave_anchor=to_real_space(psi0[te] * s_te, n).to(torch.complex64),
                        wave_recon=to_real_space(ps_test * s_te, n).to(torch.complex64)),
                   ROOT / "data" / f"tem2d_{tag}n{n}_M{M}_K{K}.pt")
        print(f"wrote data/tem2d_{tag}n{n}_M{M}_K{K}.pt (all waves in the same phase gauge Q)", flush=True)


if __name__ == "__main__":
    main()
