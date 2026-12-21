# Findings so far (December 2026)

All runs: 1D, phase factors w_{j,k} = exp(iπΔf_j N f_k²) (|w| = 1), exact data, complex128, CPU,
16 training + 16 test samples unless stated. Error = mean phase-aligned relative error (ψ = 0 gives 1).
Raw numbers: `results/*.json`. Scripts: `experiments/`.

## 1. Gradients (JFB vs Neumann order) — `experiments/run.py`
- Closed-form order-2 direction = autograd version (rel. diff ~1e-17). Exact implicit gradient = unrolled backprop (cos = 1 to 1e-15).
- Old configuration (spectral start of §4.1, ν = 0.1), N = 256…2048: JFB direction rel. error 0.71–0.76 (cos 0.58–0.70, min 0.22);
  order 2: 0.11–0.12 (cos ≈ 0.99). Independent of N.
- Chapter 6 configuration (new anchor, ν = 0.01): JFB cos 0.93–0.97 (min 0.77), order 1 cos ≥ 0.994, order 2 cos ≥ 0.9997.

## 2. Certificate — `experiments/run_adaptive.py`, `diag_cert` analysis
- With fixed order 2 the certified test (Alg. 3.1) never passes at B = 16: ε̂ overestimates the error 45–64×.
  Decomposition: tail bound ×2.5–3.4 (c_loc ≈ 0.50 vs measured ratio 0.22–0.30), M̄ ×6, batch averaging ×√B = 4.
- Adaptive order (Alg. 3.2) with the original certificate works: every step certified, order 3–6, trajectory = exact gradient.
- Variants tested: residual tail M̄‖r_{n+1}‖/(1−c_loc) (rigorous, 23×, no saving); look-ahead ‖T(r_{n+1})‖ + rest (rigorous, 7.5×,
  one order fewer but two look-ahead terms → no saving); measured-rate extrapolation (≈ 1×) **underestimates in every
  iteration → not a certificate**.
- Chapter 6 config: overestimate 263–392×, costs 3–4 orders (true error would allow order 0–1).

## 3. Memory — `experiments/chapter_runs.py memory N`
Backward-pass storage (MB, 16 samples, K = 4, excluding Φ which all variants hold):
N = 256/1024/2048/4096/8192: unrolled 16.4/65.4/130.9/261.8/523.5, matrix-free 1.1/4.3/8.5/17.1/34.1 → 15.3× (16 Picard iterations).
Order adds nothing. Φ itself (16 N² bytes) dominates from N ≈ 2048 (1 GB at N = 8192).

## 4. Why reconstructions were poor at first — `experiments/diag.py`, `sweep.py`
- Measurements suffice: Gerchberg–Saxton from the spectral start recovers exactly at K = 8 (K = 4 borderline at N = 1024).
- Oracle anchor: ν = 0.1 adds ≈ 0.22 shrinkage bias even with a perfect anchor; one solve removes only 5–14 % of anchor error.
- ξ sweep 1 → 0.1: error 0.951 → 0.934 only; Picard 20 → 36; Neumann order 4.6 → 7.4; matrix-free memory constant, unrolled ×1.7.
  Reason: (A4) ρ > L_S and L_S ≈ 0.74‖A‖²/(KN) is as large as the data curvature — the anchor always dominates.

## 5. Better anchor — `experiments/start.py`
ψ⁰ = Q(GS⁵⁰(preprocessed spectral)) with 𝒯(y) = (y−1)/(y+√K−1) [Luo–Alghamdi–Lu 2019, heuristic here].
| | N=256 K=4 | N=256 K=8 | N=1024 K=4 | N=1024 K=8 |
|---|---|---|---|---|
| old spectral ψ⁰ / layer | 1.09 / 1.01 | 0.77 / 0.70 | 1.25 / 1.16 | 0.84 / 0.77 |
| preprocessed ψ⁰ | 0.65 | 0.51 | 0.64 | 0.44 |
| GS50 ← preprocessed: ψ⁰ / layer | 0.007 / 0.025 | 0.0002 / 0.024 | 0.006 / 0.026 | 0.0001 / 0.027 |
GS from the old start stagnates (N = 1024, K = 4: 0.49 after 1000 iterations). Cost (32 samples, N = 256): 0.55 s power method + 0.10 s GS.

## 6. Shrinkage bias and error budget (Theorem 6.1)
Layer error ≈ 2.6·ν (ν = 0.1 → 0.22–0.25, 0.01 → 0.025, 0.001 → 0.0025–0.0075), smooth ≈ soft threshold.
Bound ‖ψ⋆−ψ_t‖ ≤ ρ/(ρ−L_S)‖ψ⁰−ψ_t‖ + ‖∇D(ψ_t)‖/(ρ−L_S) + λ/(ρ−L_S)·b_κ(Φᴴψ_t) never violated, 2.4–2.9× above measured.
For Gaussian waves b_κ/√N ≈ 0.99 (no compressibility) — the dictionary term is at its maximum.

## 7. Certified training, Chapter 6 config — `experiments/chapter_runs.py train N`
All 60 steps certified at order 4–5 (N = 256, 1024; K = 4, 8); line search α = 1 at N = 256, ≤ 1 backtrack at N = 1024;
training loss −0.85 … −2.7 %; test error unchanged (≈ 0.025); ‖ΦᴴΦ − I‖ ≤ 7e-14.

## 8. Other distributions — `experiments/dist_test.py`, `wpo_check*.py` (N = 256, Φ = I, ν = 0.01)
| distribution | K=4 anchor / layer | K=8 anchor / layer |
|---|---|---|
| Gaussian / uniform phase / uniform box | ≈0.007 / 0.024 | ≈0.0002 / 0.024 |
| Student-t(3) | 0.037 / 0.053 (1/32 fails) | 0.0003 / 0.025 |
| 10 % sparse in identity | 0.031 / 0.028 (2/32 fail) | 0.0005 / **0.0074** |
| 10 % sparse in hidden Φ₀ | 0.009 / 0.025 | 0.0003 / 0.025 (**0.0078 with Φ = Φ₀**) |
| smooth weak phase object | 1.37 / 1.36 | 1.36 / 1.35 |
Weak phase object: flat start + GS — Δf ≤ 1: 0.28 (500 it); Δf ≤ 4: 0.11; Δf ≤ 16: anchor 1e-4, layer 0.006.
Training (K = 8, sparse in Φ₀): test 0.0237 → 0.0237 after 60 certified steps, oracle Φ₀ would give 0.0078.

## 9. Smooth shrinkage facts (proved in Chapter 6)
S̃_κ = prox of a convex φ_κ; layer energy D + ((1+τρ)/τ)Σφ_κ + ρ/2‖z−z⁰‖²; C^∞ everywhere (no active sets);
never collapses to 0 unless ψ⁰ = 0; **τ is not inert** (fixed point moves ~4e-5 when τ is halved; soft threshold: 5e-13).

## 10. 2D, full-size 2048² images — `experiments/tem2d.py`, `results/tem2d_n64_M2048_K8.json`
Gaussian waves (CN(0,1) in a 64×64 aperture), 8 defocus images of 2048², reconstruction on 64×64 = 4096 nodes
(stride-32 pixels = model to 4e-16). K = 8: anchor 9e-5 / 7e-5 (train/test), layer (Φ = I) 0.030 / 0.030, 16 Picard.
20 certified steps, all order 4: loss −1.1 %, test error unchanged (as §7–8: Gaussian waves are not compressible).
661 s training on 8 CPU threads, peak 2.9 GB. Small-scale scan: n = 8 fails (anchor 0.5–0.8), n ≥ 16 matches 1D.

## 11. Is the error justified? ν sweep + intensity noise — `experiments/tem2d_bias.py`, `results/tem2d_bias_n64_K8.json`
n = 64, K = 8, 8 waves, Φ = I, noise g̃ + σ·mean(g̃)·ξ. Exact data, Gaussian: layer error = 2.85·ν (ν = 0 → 1e-4 = anchor),
i.e. the whole error is shrinkage bias; ~3/4 of the squared error is a global amplitude loss (optimal rescale s* = 1.025
at ν = 0.01; scale-free error 0.015); TEM-image error ≈ 1.8× wave error (intensity quadratic); Thm 6.1 holds (2.3×).
Gaussian waves + noise: ν = 0 is best at σ = 1 % and 5 % (no compressibility → regulariser is pure bias).
Sparse waves + noise: shrinkage helps — σ = 1 %: 0.0089 (ν = 0) → 0.0051 (ν = 0.003); σ = 5 %: 0.0372 → 0.0222 (ν = 0.01);
best ν grows with σ. |S| at Φ = I grows with ν (6e-4 at ν = 0.001, 4e-2 at 0.01): small ν leaves Φ little leverage.

## 12. Poisson noise on the 2048² detector — `experiments/tem2d_noise.py`, `results/tem2d_noise_n64_M2048_K8.json`
n = 64, K = 8, 4 waves, Φ = I, dose D e⁻/pixel. The stride model alone uses 1/1024 of the pixels: data noise = image
noise (D = 10: 22 %). The band-limit filter (exact on noise-free images) cuts it 16× = M/(2n−1) (22 % → 1.4 %).
Layer error, Gaussian waves, ν = 0: D = 10: 0.127 → 0.011 with filter; D = 100: 0.038 → 0.0039; D = 1000: 0.012 → 0.0013.
With the filter ν > 0 only pays at low dose for sparse waves (D = 10: 0.0114 → 0.0065 at ν = 0.003); Gaussian: ν = 0 best.

## 13. Soft threshold instead of smooth shrinkage — `experiments/soft_check.py`, `results/soft_check.json`
Same pipeline (anchor, Picard, certified training, Armijo, Cayley), ν = 0.01, exact data; 1D N = 256 K = 8 (60 steps, 16
samples) and 2D n = 32 K = 8 (20 steps, 8 samples), Gaussian and sparse_identity waves. Soft threshold works throughout:
every step certified (order 3–5) and accepted, certificate a true bound at every iterate (≥ 39× above ‖S_cert − S_exact‖),
S_exact = derivative of the loss (central FD slope within 3.3e-4 relative). Strict complementarity holds at every iterate:
min ||u_i| − κ|/κ = 0.15 (1D Gaussian), 0.034 (2D Gaussian), 0.72–0.89 (sparse). Active set constant except 2D Gaussian:
1 coefficient switched at 2 of 20 steps (outside (S2)–(S3) for those steps; the Armijo test still certified the decrease).
Errors equal to smooth within ~0.5 % (1D Gaussian train 0.02560 soft vs 0.02546 smooth); training gain smaller for
Gaussian waves (loss −0.15 to −0.2 % soft vs −0.9 to −1.0 % smooth); Φ = I → trained does not change the test error with either shrinkage.
