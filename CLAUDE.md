# CLAUDE.md — exit-wave DEQ (master thesis of Benedikt Lenz)

This repository holds the code for a master thesis on **exit-wave reconstruction in TEM with an implicit
(deep-equilibrium) layer** whose dictionary Φ ∈ U(N) is trained with **Jacobian-free backpropagation (JFB)**
and a **certified adaptive Neumann order**. The mathematics is in `docs/thesis_current.pdf` (Chapters 1–5)
and `docs/chapter6_implementation.tex` (Chapter 6: implementation, new anchor, error budget, results).
Experimental findings so far: `docs/notes/findings.md`. Read those before changing any mathematics.

## Layout
```
exitwave/core.py       ForwardOp (A), Hyper (parameters), ExitWaveDEQ (layer, Picard, Jacobians, certificate)
exitwave/anchor.py     data-only anchors psi0: spectral_opt, flat_start, gerchberg_saxton, make_anchor
exitwave/training.py   Algorithm 6.1: certified_direction (adaptive Neumann order) + train (Armijo, Cayley)
exitwave/problems.py   synthetic data: phase_factors(_2d), sample(kind), sample_2d(kind, KINDS_2D), random_unitary,
                       full_size_images, to_real_space
exitwave/tem.py        2D workflow: TEMConfig, TEMExperiment (generate_training, fit + per-sample evaluation,
                       test on a NEW image incl. full-detector image errors, optional test
                       defocus range via model_for(dfmax) — same layer constants since |w_j| = 1 — report)
exitwave/figures.py    dependency-free evaluation figures (scene -> SVG / Tk canvas): per-training-image errors,
                       test comparison (generated vs reconstructed TEM image and exit wave); no matplotlib/numpy needed
exitwave/metrics.py    phase-aligned relative error
tests/test_core.py     correctness checks — must stay green (pytest -q, ~5 s)
experiments/           research scripts that produced docs/notes/findings.md and Chapter 6 (run from repo root)
results/               JSON outputs of those scripts (inputs of the Chapter 6 tables)
docs/                  thesis PDF, Chapter 6 LaTeX, bib additions, notes
```

## Model in one paragraph (thesis notation → code)
Data: K defocus images, normalised per sample (g̃ ← g̃/max g̃, target ← target/√max g̃, Remark 5.2), transformed
g = √(g̃+δ²) − δ. Forward operator A_jψ = F⁻¹(ψ ⊙ w_j) with the **unitary** FFT; ψ ∈ ℂᴺ are the Fourier
coefficients of the exit wave. Layer in **signal coordinates** (Def. 3.3, Lemma 3.5):
K(ψ, Φ) = Φ S(Φᴴ u(ψ)), u(ψ) = (ψ − τ∇D(ψ))/(1+τρ) + μψ⁰, with S the smooth shrinkage
S̃_κ(w) = w(1 − κ/√(|w|²+κ²)) (default) or the soft threshold. It is a c-contraction for ρ > L_S, so the
fixed point ψ⋆ is unique (Picard, a-posteriori stop). Training minimises the mean of ½‖ψ⋆ − ψ_target‖².

| thesis | code |
|---|---|
| A, A*, ‖A‖², ‖A‖_F² | `ForwardOp.A`, `.AH`, `.norm2`, `.fro2` |
| τ = τ⋆ = 2KN/‖A‖², L_S, ρ = (1+ξ)L_S, λ = νρ, μ, κ, c | `ExitWaveDEQ.__init__` (`tau, L_S, rho, lam, mu, kappa, c`) |
| u(ψ), K(ψ,Φ), Picard + a-posteriori bound (Thm 2.1) | `u_sig`, `layer`, `solve` (returns ψ̂, iterations, bound e) |
| spectral estimate §4.1, phase normalisation Q §5.3 | `spectral_init`, `phase_normalise` |
| P = DS(u⋆) (Lemma 3.6 / Lemma 6.3) | `P` |
| J_zᵀ y (3.14), matrix-free | `JpsiT` |
| J_Φᵀ y = Φ skew(X) Φᴴ (Lemma 3.17(i)); S in right chart | `tangent` (returns S, gradient is Φ S Φᴴ) |
| c_loc (Lemma 3.15), M̄_Φ (Lemma 3.17(iii) hard / Lemma 6.7 smooth) | `linearise` → `lin["c_loc"]`, `lin["Mbar"]` |
| ε̂_n = M̄ c_loc/(1−c_loc) ‖r_n‖ (Thm 3.4), batch mean (Lemma 6.8) | `direction`, `training.certified_direction` |
| Algorithm 3.2 / 6.1 | `training.train` |
| loss error bar ε_L (Lemma 6.9), Armijo test (Prop. 6.6) | `training._loss_bar`, line search in `train` |
| Cayley update Φ ← Φ Cay(−αS) (Rem. 3.11) | `cayley`, `train` |
| recursive Neumann variant (§3.7) | `neumann_autograd`, `surrogate` |

## Conventions (do not change silently)
- **Row vectors**: ψ, ψ⁰, targets are `(B, N)`, data g are `(B, K, N)`. Hence Φᴴx is `x @ Phi.conj()` and Φz is `z @ Phi.T`.
- `torch.complex128` / `float64` everywhere; CPU is fine for N ≤ 2048.
- Unitary FFT (`norm="ortho"`). With |w_j| = 1 we have AᴴA = K·I (Lemma 6.1) — Gerchberg–Saxton relies on it.
- All quantities live in the **normalised units** of Remark 5.2; undo with √(max g̃) for physical output.
- Global phase is fixed by `phase_normalise` (a = 1/√N); metrics are phase-aligned.

## Invariants — every change must respect these
1. **ψ⁰ must not depend on Φ** (Definition 2.1). Anchors are computed once from the data, never from the dictionary.
2. Keep ρ > L_S (ξ > 0) and τ = τ⋆; the contraction factor c < 1 is what makes everything well posed.
3. A **certificate must be a proven upper bound**. Never use a heuristic (e.g. a measured contraction rate)
   as the stopping certificate — it was tested and underestimates the error in every iteration.
4. The Armijo test must subtract the loss error bars of both points (Prop. 6.6).
5. The theory needs Φ unitary: update only by Cayley steps; the polar retraction is a round-off cleanup.
6. `pytest -q` must pass. New mathematics needs a new test in `tests/` (compare closed forms against autograd
   or finite differences, bounds against power iteration / random directions).
7. Experiments that feed the thesis must write their raw numbers to `results/*.json`; never type numbers by hand.

## Default configuration (Chapter 6)
δ = 0.7, ξ = 1 (c = 0.626), ν = 0.01, smooth shrinkage, τ = τ⋆, ε_f = 1e-11 (relative to ‖ψ⁰‖),
θ̄ = √2 − 1, σ = 0.1, s = 1, β = 0.5, n_max = 30, ε_tol = 1e-8, Φ⁰ = I,
anchor = `make_anchor(m, gt, "spectral_opt", gs_iters=50)`, K ∈ {4, 8}, Δf_j evenly spaced in [0, 1].

Minimal use:
```python
from exitwave import ExitWaveDEQ, ForwardOp, Hyper, make_anchor, train, rel_err
from exitwave.problems import phase_factors, sample
op = ForwardOp(phase_factors(N=256, K=8)); psi_true = sample("gaussian", 16, 256)
m = ExitWaveDEQ(op, Hyper(nu=0.01))
g, _, target = m.prepare(op.A(psi_true).abs() ** 2, psi_true)
gt = (g + m.hp.delta) ** 2 - m.hp.delta ** 2          # normalised intensities
psi0 = make_anchor(m, gt)                              # Phi-free anchor
Phi, hist = train(m, g, psi0, target, iters=60, log=print)
```

## Key results to reproduce (details and numbers: docs/notes/findings.md)
- Anchor error ≈ 0.006 (K=4) / 2e-4 (K=8); layer error ≈ 0.024 at ν = 0.01; error ≈ 2.6·ν (shrinkage bias).
- All training steps certified at Neumann order 4–5; order-2 direction has cos ≥ 0.9997 to the exact gradient.
- Memory of the backward pass is independent of the order; 15.3× less than unrolled backprop (16 Picard iterations).
- Error budget (Thm 6.1) holds, 2.4–2.9× above the measured error.

## Known limitations / open tasks (in priority order)
1. **2D**: done for the operator — `ForwardOp(w)` with w (K, Nx, Ny) uses `fft2` on row-major flattened
   (B, Nx*Ny) coefficients; everything else is dimension-agnostic (`tests/test_2d.py`). Full-size images:
   `experiments/tem2d.py` forms M×M (2048²) images of waves band-limited to an n×n aperture; the stride-M/n
   pixels equal the n×n model exactly. The dense Φ limits n (n = 64 ⇒ N = 4096, Φ = 268 MB; n = 128 ⇒ 4.3 GB
   per matrix). Full-resolution nodes need a structured Φ (open task 2). n = 8 is too small (anchor fails).
2. **Dictionary learning does not yet find structure**: with waves sparse in a hidden Φ₀, the oracle Φ₀ gives
   test error 0.008 vs 0.024 for Φ = I, but 60 certified steps from Φ = I with 16 samples do not move the
   test error. Ideas: structured/patch dictionaries (fewer parameters, also fixes the N² memory),
   more samples, longer runs, better initial Φ. Any minibatch scheme is outside the Armijo theory.
3. **Noise**: chapter 1–6 experiments use exact data. 2D workflow has `tem.add_noise` (Poisson = shot noise with dose
   e⁻/pixel, the physical model; additive Gaussian for comparison) on the full M×M detector and `tem.bandlimit`
   (ideal low-pass to the intensity band |k| ≤ n−1: exact on noise-free images, cuts model-data noise by M/(2n−1)).
   Findings §11–12. Not yet in the 1D experiments; the ‖∇D(ψ_true)‖/(ρ−L_S) budget term is then non-zero.
4. **Weak phase objects** (the realistic TEM case): the spectral start fails (intensities ~ constant).
   Use `make_anchor(..., start="flat", gs_iters=500)` and a wide defocus range (Δf up to 16 worked; up to 1 did not).
5. **Phase normalisation**: Lemma 5.2 needs r = |aᴴψ|/‖ψ‖ not small; here r ≈ 0.05–0.07. In Fourier
   coordinates a = 1/√N picks the real-space value at x = 0; choosing a = e₀ (the DC coefficient) is the
   natural fix for phase objects — not yet implemented.
6. Certificate is 260–390× above the true error (costs 3–4 extra orders); it omits the O(ε_f) term of Thm 3.9
   (Remark 6.3). A sharper rigorous certificate (look-ahead, see findings) is cheaper only if one steps with S_{n+2}.
7. `certified_direction` forms the N×N matrix S at every order; Lemma 6.8 gives an O(m²N) norm instead.
8. Thesis Theorem 3.1 promises a numerical confirmation that has not been run yet.

## Commands
```
pip install -r requirements.txt
pytest -q                                       # must pass
python experiments/chapter_runs.py train 256    # Chapter 6 training table (≈ 30 s); writes results/
python experiments/dist_test.py forward 256     # other exit-wave distributions
python experiments/tem2d.py                     # 2048² images -> n×n reconstruction (n auto from --mem-gb; --dist)
python experiments/tem2d_gui.py                 # option window: distributions, noise, train, test on new images
                                                # ("?" buttons / Help menu: texts in experiments/tem2d_help.py —
                                                #  keep them in sync when a formula in tem.py/metrics.py changes)
```
Note: run `pytest -q tests` — a bare `pytest -q` also collects `experiments/dist_test.py`, which parses argv at import.
