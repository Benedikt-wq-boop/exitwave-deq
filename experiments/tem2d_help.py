"""In-depth explanations for the option window (experiments/tem2d_gui.py).

TOPICS maps a key to (title, text).  Text markup, one rule per line:
    "# "  heading        "## " sub-heading        4 leading spaces: formula / code (monospace)
    "- "  bullet         anything else: paragraph text (blank line = paragraph break)
Every formula here is the one the code evaluates; file and function names are given so it can be checked.
"""

TOPICS = {}


def topic(key, title, text):
    TOPICS[key] = (title, text.strip("\n"))


# Getting started: (short step for the hover tooltip, details for the help page).  One source for both.
STEPS = [
    ("Set the instrument (top box). For a first try use detector M = 512 and grid n = 32 (runs in seconds); "
     "the defaults M = 2048, n = 64 take about 10 minutes.",
     """- M: size of the simulated TEM images; n x n: reconstruction grid. The label below shows the memory
  estimate and turns red above 80 % of your RAM (n = 128 needs ~50 GB: keep n <= 64 on 32 GB).
- K: number of defocus images per exit wave; dfmax: their defocus range; nu: shrinkage strength. The defaults
  (K = 8, dfmax = 1, nu = 0.01, smooth shrinkage) are the Chapter 6 configuration; "shrinkage" switches to the
  soft threshold of the original model, and the matching regulariser (shown below the choice) is used
  automatically (its "?" explains both).
- The instrument is fixed when you train; changing it afterwards needs a new training run."""),
    ("Choose the training data: distribution, number of samples, seed, training iterations and, optionally, noise "
     "(Poisson with a dose in e-/pixel, filter on).",
     """- The text under the distribution describes it; "Distribution parameters" applies to sparse and weak-phase
  waves.
- Noise: "poisson" is the physical detector model; the level is the dose (electrons per pixel, e.g. 100).
  Keep "filter" ticked: it removes noise outside the band of the images without changing exact data.
- Anchor: leave on "auto" (it picks the right start for weak phase objects)."""),
    ("Click \"Generate data & train\". Progress appears in the Log; \"Stop\" ends training after the current step.",
     """- First the M x M images are generated, then the anchors, then the certified training steps (one log line
  each: loss, |S|, error bar eps, Neumann order).
- The buttons are disabled while the job runs; the window stays responsive."""),
    ("Check the \"Training evaluation\" tab: the error of every training image, trained model (blue dot) vs. "
     "untrained Phi = I (grey ring). Hover a dot for its values.",
     """- Switch between the exit-wave error and the TEM-image error with the radio buttons.
- With few iterations the blue dots sit on the grey rings: Phi has hardly changed (see "Why the error is not
  zero")."""),
    ("Test: choose the test distribution, a seed, optionally a defocus range and noise, then click "
     "\"New test image & reconstruct\". Repeat with other settings as often as you like.",
     """- The test wave is new (different seed), so this measures generalisation to unseen data.
- Defocus range empty = the training range (the normal test).
- Every test uses the trained Phi; nothing is retrained."""),
    ("Read the \"Test image comparison\" tab: errors at the top, then generated vs. reconstructed TEM image, "
     "exit-wave amplitude and phase, and their differences. The slider picks the defocus image.",
     """- "How to read this figure", "Errors" and "Noise" above the figure explain every number and colour.
- Image size: - / + / "Fit width" or Ctrl + mouse wheel (50-600 %); the panels are re-rendered from the data,
  not blurred. Mouse wheel scrolls, Shift + wheel scrolls sideways.
- The grey divider between the figures and the Log can be dragged; window and panes keep their size
  otherwise. The Log is read-only and scrollable (it stops following new lines while you scroll up)."""),
    ("Results are saved automatically: results/tem2d_gui_<session>.json (all numbers) and SVG figures in "
     "results/figures/; \"Save SVG\" saves the current view.",
     """- The JSON holds the configuration, the layer constants, the training history and every test."""),
    ("Stuck? Every \"?\" button and the Help menu open an in-depth explanation.", ""),
]
GETTING_STARTED_TIP = [s for s, _ in STEPS]


topic("start", "Getting started", "# Getting started\n\n" + "\n".join(
    f"## Step {i}\n{s}\n{d}\n" for i, (s, d) in enumerate(STEPS, 1)))

topic("overview", "How the reconstruction works", """
# How the reconstruction works

## 1. Exit wave
An exit wave psi is drawn from the chosen distribution as n x n Fourier coefficients (problems.sample_2d). Only
the n x n lowest spatial frequencies are non-zero: this models the objective aperture and makes the wave
band-limited.

## 2. TEM images on the full detector
For each of the K defocus values Delta f_j (evenly spaced in [0, dfmax]) the image on the M x M detector is

    I_j = | F^-1( psi * w_j ) |^2,      w_j(k) = exp(i pi Delta f_j |k|^2 / n)

(problems.full_size_images; F = unitary 2D FFT, the spectrum zero-padded from n x n to M x M).
Optionally detector noise is added (see "Noise models").

## 3. Data used by the model
The model works on the n x n spatial nodes, i.e. every (M/n)-th detector pixel. For a band-limited wave these
pixels are EXACTLY the images of the n x n model |A_j psi|^2 (checked to ~1e-16 in every run). With noise, the
band-limit filter first moves the information of all detector pixels into these samples.

## 4. Anchor and implicit layer
A data-only first estimate psi0 (anchor) is computed. The implicit layer then finds the unique fixed point

    psi* = Phi S( Phi^H u(psi*) ),    u(psi) = (psi - tau grad D(psi)) / (1 + tau rho) + mu psi0

by Picard iteration (a contraction, factor c < 1). D measures the misfit to the data, S is the shrinkage with
threshold kappa (set by nu): smooth shrinkage by default or the soft threshold, each with its own regulariser
(topic "Shrinkage: smooth shrinkage or soft threshold"), Phi is the unitary dictionary.

## 5. Training
Phi is trained (Algorithm 6.1) to minimise the mean of 1/2 ||psi* - psi_true||^2 over the training images,
by certified Riemannian gradient steps that keep Phi exactly unitary.
""")

topic("errors", "Error measures", """
# Error measures

Both errors are RELATIVE (0 = perfect, 1 = as far off as the zero wave) and are always taken against the
NOISE-FREE truth, also when the data were noisy.

## Exit-wave error
    e_wave = min over alpha of || e^{i alpha} psi_rec - psi_true || / || psi_true ||
           = sqrt( ||psi_rec||^2 + ||psi_true||^2 - 2 |<psi_rec, psi_true>| ) / ||psi_true||
(exitwave/metrics.py, rel_err_per_sample)

- Why the minimum over alpha: intensities |A psi|^2 do not change when psi is multiplied by e^{i alpha}, so
  no method can recover the global phase. The best global phase is removed before comparing.
- psi are Fourier coefficients; the FFT is unitary (Parseval), so the same number is the relative error of
  the wave on the n x n spatial nodes.
- Units do not matter (relative error); internally both waves are in the normalised units of Remark 5.2.

## TEM-image error
The reconstructed wave is pushed through the same forward model on the FULL M x M detector and compared with
the noise-free images of the true wave:

    e_img = sqrt( sum_j || I_rec,j - I_j ||^2 ) / sqrt( sum_j || I_j ||^2 ),    I_j = |A_j psi|^2
(exitwave/tem.py, image_errors; norms over all M^2 pixels and all K defocus values)

- The per-defocus error in the test figure is the same with a single j.
- The global phase drops out automatically (|e^{i alpha} z|^2 = |z|^2).
- Intensity is quadratic in the wave, so a small relative amplitude error eps gives an image error of about
  2 eps: e_img is typically ~1.8-2x e_wave.

## Values shown
- trained Phi: the model after training.   Phi = I: the same layer with the untrained dictionary (reference).
- anchor: the data-only first estimate psi0, before the layer.
- Chart mean = arithmetic mean over the training images.
- All raw values are in results/tem2d_gui_<session>.json.
""")

topic("noise", "Noise models and noise numbers", """
# Noise models

The noise is added to the full M x M detector images of each exit wave (exitwave/tem.py, add_noise), before
the band-limit filter and before the model's pixels are taken. Let I be the noise-free intensity of one pixel
and I_mean the mean intensity over all K x M x M pixels of that wave.

## Poisson (recommended, physical)
Electron counting: each pixel receives an independent Poisson number of electrons.

    counts ~ Poisson( D * I / I_mean ),      I_meas = counts * I_mean / D

- D = dose = mean number of electrons per pixel (the level field).
- Unbiased: E[I_meas] = I.   Variance: Var[I_meas] = I * I_mean / D.
- Relative noise of a pixel: 1 / sqrt(expected counts) - bright pixels are relatively less noisy,
  counts are never negative.
- Overall relative noise ||I_meas - I|| / ||I|| = sqrt( I_mean^2 / (D * mean(I^2)) ):
  1/sqrt(D) for a flat image, 1/sqrt(2D) for the speckle images of Gaussian waves (dose 10 -> 22 %).

## Gaussian (comparison only)
    I_meas = I + sigma * I_mean * xi,       xi ~ N(0, 1) independent per pixel
- level = sigma, relative to the mean intensity. Signal-independent and can go negative - not a detector model.

## Afterwards
- Optional band-limit filter (see its own topic).
- Negative values in the data passed to the model are set to 0 (its data transform needs I >= 0); only the
  Gaussian model or the filter can produce them.
- Random seeds: training noise 10^6 + training seed, test noise 2*10^6 + test seed - the same settings
  reproduce the same noise, and training and test noise are independent.

# Noise numbers in the log and the figure
    detector:    ||I_meas - I|| / ||I||   over all M x M pixels and K defocus values (before the filter)
    model data:  the same on the (M/n)-strided pixels the model actually uses (after filter and clipping)
These are relative RMS deviations over all pixels, not the noise of a single pixel. The model-data number is
the noise level the reconstruction effectively sees; compare it with the reconstruction errors.
""")

topic("filter", "Band-limit filter", """
# Band-limit filter (the "filter" check box)

## Why
The model reads only every (M/n)-th detector pixel: 1 of (M/n)^2 pixels (1 of 1024 for 2048 -> 64). Without a
filter, 99.9 % of the recorded electrons would be thrown away, and the data seen by the model are as noisy as
single pixels.

## What it does
The wave has frequencies only in [-n/2, n/2 - 1]^2. The intensity is the squared modulus of the wave, so its
spectrum is the autocorrelation of the wave's spectrum and lies in [-(n-1), n-1]^2. Everything outside this band
in a measured image is noise. The filter is the ideal low-pass

    I_filtered = F^-1( 1{|k_x| <= n-1, |k_y| <= n-1} * F(I_meas) )
(exitwave/tem.py, bandlimit)

- On noise-free images it changes nothing (tested to 1e-12): the model stays exact.
- White noise power is reduced to the fraction ((2n-1)/M)^2 of the frequencies, i.e. the noise standard
  deviation by (2n-1)/M (16x for M = 2048, n = 64; measured 22 % -> 1.4 %).
- It uses only the measured data, never the dictionary, so the theory (Phi-free data) is untouched.

## Caveats
- After filtering the noise is no longer Poisson and is correlated between neighbouring model pixels; the
  layer does not assume a noise distribution, so this is allowed.
- Costs two FFTs per detector image (roughly doubles the data-generation time).
""")

topic("bias", "Why the error is not zero: nu and the shrinkage bias", """
# Why the error is not zero

## Exact data
Without noise the data determine the wave almost perfectly: the anchor error is ~1e-4 (K = 8). The remaining
~3 % of the layer comes from the shrinkage S, whose threshold kappa is proportional to lambda = nu * rho. It
pulls every code coefficient towards 0; measured: layer error = 2.85 nu for Gaussian waves (nu = 0 gives 1e-4).
About 3/4 of the squared error is a uniform loss of amplitude (the reconstruction is ~2.5 % too weak at
nu = 0.01) - visible as the mostly blue TEM-image difference.

## Error budget (Theorem 6.1)
    ||psi* - psi_t|| <= rho/(rho-L_S) ||psi0 - psi_t|| + ||grad D(psi_t)||/(rho-L_S)
                         + lambda/(rho-L_S) * b_kappa(Phi^H psi_t)
anchor error + data/noise term + shrinkage term. Always satisfied in the experiments (2.3x above the error).

## When nu > 0 pays off
- With noise AND structure (waves sparse in Phi): ~40 % lower error than nu = 0 (findings section 11-12).
- Gaussian waves are not sparse in any basis: nu = 0 is then best, and no dictionary can help.
- nu also sets how much Phi can change the output (gradient grows with nu): nu -> 0 leaves nothing to learn.

## Allowed values
- nu > 0 is required (assumption (I4): lambda = nu rho, nu > 0); the window refuses nu <= 0. nu = 0 would make
  S the identity: Phi drops out of the layer and there is nothing to train. The nu = 0 numbers in the findings
  are a reference ("layer without shrinkage") computed outside the theory, not a model the theory covers.
- Upper end: with the SMOOTH shrinkage used here the layer output is non-zero for every nu > 0 (as long as
  psi0 is not 0). Only the soft threshold collapses to 0, for nu >= ||Phi^H psi0||_inf; it is guaranteed
  non-zero for nu < ||psi0||_2 / sqrt(N) (Chapter 6, Lemma "Non-triviality"). In practice the limit is the
  bias: measured exit-wave error on exact data at nu = 0.1 is 0.27 (Gaussian waves) and 0.09 (sparse waves)
  (results/tem2d_bias_n64_K8.json). Values above 0.1 are untested; the window asks before training with them.
""")

topic("shrinkage", "Shrinkage: smooth shrinkage or soft threshold", """
# Shrinkage: smooth shrinkage or soft threshold

You choose the shrinkage; the corresponding regulariser of the thesis is then used automatically (it is shown
under the choice). The reason: the layer is a proximal-gradient step of an energy E = D + R, where D measures
the misfit to the data and R is the regulariser, and the shrinkage S in the layer is the proximal map of R. Each
shrinkage therefore belongs to exactly one regulariser. Both act on the code z = Phi^H psi and both keep the anchor term (rho/2) ||z - z0||^2 with
z0 = Phi^H psi0; the anchor psi0 itself (spectral start + Gerchberg-Saxton) uses only the data and is identical
for both choices. The threshold is the same for both:

    kappa = tau lambda / (1 + tau rho) = nu mu,      lambda = nu rho

## Soft threshold (the original regulariser, Chapters 1-5)
    regulariser:  R(z) = lambda ||z||_1 + (rho/2) ||z - z0||^2,      ||z||_1 = sum_i |z_i|
    shrinkage:    S_kappa(w) = w * max(0, 1 - kappa / |w|)
- Coefficients with |w| <= kappa become exactly 0, larger ones lose exactly kappa in modulus: sparse codes.
- Not differentiable on the circles |w| = kappa (the "kink"). The gradient theory of Chapter 3 therefore needs
  strict complementarity (Assumption 3.1: no code coefficient exactly at |u| = kappa) and works on one smooth
  piece, i.e. with a fixed set of active coefficients ((S2)-(S3)).
- The training log shows both conditions for every step: "kink" = distance of the closest coefficient to the
  kink in units of kappa (must be > 0), "active_changes" = coefficients that switched between zero and non-zero
  since the previous step. A summary follows after training. The Armijo test certifies every accepted decrease
  of the loss regardless.
- The output is guaranteed non-zero for every dictionary only if nu < ||psi0||_2 / sqrt(N).

## Smooth shrinkage (Chapter 6, the default)
    regulariser:  R_tau(z) = ((1 + tau rho) / tau) sum_i phi_kappa(z_i) + (rho/2) ||z - z0||^2
    shrinkage:    S~_kappa(w) = w (1 - kappa / sqrt(|w|^2 + kappa^2))
- phi_kappa is convex and kappa-Lipschitz, grows like kappa |w| for large coefficients (there it acts like the
  soft threshold, since ((1 + tau rho) / tau) kappa = lambda) and penalises small coefficients less. No
  coefficient is set exactly to 0.
- Infinitely differentiable: no kinks and no active sets, so the whole theory holds without the two extra
  conditions above (Chapter 6, Proposition "Global smoothness of the training loss").
- The regulariser depends on tau: halving tau moves the fixed point by ~4e-5 (soft threshold: 5e-13). The
  layer always uses tau = tau*, so this does not matter here.

## Which one to choose
- Accuracy: on the same data and anchor both give the same error within 1 % for nu <= 0.03; at nu = 0.1 the
  soft threshold is 6-7 % worse (Chapter 6 table; 2D and training at nu = 0.01: within 0.6 %,
  results/soft_check.json). The error is in both cases mainly the shrinkage bias (about 2.6 nu, topic "Why the
  error is not zero").
- Smooth shrinkage: the default, with guarantees that need no extra conditions.
- Soft threshold: the original model of Chapters 1-5 with exactly sparse codes; check the two conditions in the
  training log.
""")

topic("grid", "Detector size M, grid n and memory", """
# Detector M x M and reconstruction grid n x n

- M: size of the simulated TEM images (detector pixels).
- n: the reconstruction runs on N = n^2 spatial nodes; must divide M (stride M/n).
- The dictionary Phi is a dense unitary N x N complex matrix: 16 N^2 bytes (n = 64: 0.27 GB; n = 128: 4.3 GB),
  and training holds ~12 such matrices at once (Cayley step, tangent). The label under the fields shows the
  estimate against your RAM. A full 2048^2 grid would need ~2.8e14 bytes for Phi alone.
- Using only n x n nodes is exact here because the waves are band-limited to the n x n aperture.
- n = 8 is too small (too little phase diversity: the anchor fails); n >= 16 behaves like the 1D results.
""")

topic("defocus", "Defocus range dfmax (training and test)", """
# Defocus range dfmax

## What it sets
The K images of one exit wave form a focal series. The defocus values are evenly spaced,

    Delta f_j = j / (K - 1) * dfmax,      j = 0, ..., K-1
    w_j(k) = exp(i pi Delta f_j (k_x^2 + k_y^2) / n),    k_x, k_y integers in [-n/2, n/2 - 1]

(problems.phase_factors_2d; the 1D chirp of phase_factors applied along each axis). Delta f_0 = 0 is the
in-focus image. Each image is I_j = |F^-1(psi * w_j)|^2.

## Why it matters
- Phase information enters the intensities only through the differences between the w_j. A larger range gives
  more diverse images and a better-conditioned phase retrieval, so mainly the ANCHOR improves.
  Short checks: n = 16, K = 4: anchor error 0.029 (dfmax 1) -> 0.011 (dfmax 4); n = 8, K = 8: anchor fails
  at dfmax 1 (error 0.82) and is exact at dfmax 4.
- The layer constants do NOT depend on it: |w_j| = 1 for every defocus, so A^H A = K I, ||A||^2 = K and
  tau, L_S, rho, kappa, c are identical for every dfmax. The shrinkage bias (topic "Why the error is not
  zero") is set by kappa and the wave, so a larger range mainly lowers the anchor error, not the layer error.
- Weak phase objects need diversity most: their in-focus image is almost constant (1D: Delta f up to 16
  worked, up to 1 did not; in 2D at n = 32, dfmax = 1 with the flat anchor + 500 GS worked).

## Physical units
With pixel size dx (on the specimen) and wavelength lambda the chirp equals the defocus phase
pi lambda z |q|^2, q = k / (n dx), for

    z = Delta f * n * dx^2 / lambda
e.g. n = 64, dx = 0.5 A, 200 kV (lambda = 0.0251 A): Delta f = 1 is about 64 nm. Sign convention and
spherical aberration (Cs) are not modelled - check against your microscope's conventions.

## Caveat: periodic boundary
The FFT model is periodic. Defocus shifts the content at frequency k by Delta f * k grid points, i.e. by half
the field of view at the highest frequency for Delta f = 1. Large dfmax is therefore optimistic for
real, non-periodic specimens (in reality that signal leaves the field of view).

## Test image: "defocus range (empty = training)"
- Empty (default): the test focal series uses the training range - the same acquisition protocol, the
  standard test.
- A number: the test images are taken at Delta f_j in [0, that value] with the same K. The trained Phi is
  applied unchanged; this is legitimate because all layer constants are the same (see above) and Phi models
  the waves, not the microscope. It is a GENERALISATION test: how well does a dictionary learned from one
  focal series transfer to another? The anchor is recomputed from the test data (Phi-free, Def. 2.1).
- The test figure states the test range when it differs from the training range; res["dfmax"] and
  res["dfmax_train"] are stored in the session JSON.
""")

topic("anchor", "Anchor psi0", """
# Anchor psi0

The layer is anchored at a first estimate psi0 that must depend on the data only, never on Phi
(Definition 2.1; this is what keeps the training gradient formula valid).

- spectral_opt: leading eigenvector of a preprocessed data matrix (Definition 6.2), then Gerchberg-Saxton.
- flat: constant real-space wave with matched energy - needed for weak phase objects, whose intensities are
  nearly constant so spectral starts carry no information.
- Gerchberg-Saxton (GS): psi <- (1/K) A^H( sqrt(I) * sign(A psi) ), monotone in the amplitude misfit.
- auto: flat + 500 GS for weak_phase_object, spectral_opt + 50 GS otherwise.
""")

topic("training", "Certified training: what the log shows", """
# Certified training (Algorithm 6.1)

One log line per iteration:

    k=  3 loss=1.589726e-01 |S|=4.040e-02 eps=5.175e-03 order=4 step

- loss: mean over training images of 1/2 ||psi* - psi_true||^2 (normalised units).
- |S|: norm of the computed descent direction (Riemannian gradient on the unitary group).
- eps: rigorous upper bound on the error of |S| caused by truncating the Neumann series (Theorem 3.4).
- order: Neumann order n needed until |S| > (1+theta)/theta * eps; the step is then guaranteed to be a
  descent direction.
- step: accepted after an Armijo line search that subtracts the error bars of both losses (Prop. 6.6);
  Phi <- Phi Cay(-alpha S) keeps Phi exactly unitary.
- Stop ends training after the current step; the model is the last accepted Phi.
- Soft threshold only: kink = distance of the closest code coefficient to |u| = kappa in units of kappa, and
  active_changes = coefficients that switched between zero and non-zero since the previous step (the two
  conditions of the soft-threshold theory, topic "Shrinkage: smooth shrinkage or soft threshold").
""")

topic("distributions", "Exit-wave distributions", """
# Exit-wave distributions (problems.sample_2d)

All are drawn as n x n Fourier coefficients (band-limited); the seed fixes the draw.

- gaussian: i.i.d. complex normal CN(0,1). No structure (worst case for a dictionary).
- uniform_phase: modulus 1, uniformly random phase.
- uniform_box: real and imaginary part uniform in [-1, 1].
- student_t3: real and imaginary part Student-t with 3 degrees of freedom (heavy tails).
- sparse_identity: CN(0,1), only a fraction 'sparsity' non-zero: sparse for Phi = I.
- sparse_dict: Phi0 z with z sparse and Phi0 a hidden random unitary matrix ('hidden Phi0 seed', shared by
  training and test): the case dictionary learning is meant for.
- weak_phase_object: exp(i * phase * phi) in real space, phi a smooth Gaussian field with std 1 - the realistic
  thin-specimen case. Use the flat anchor (auto does this).
""")

topic("test_figure", "Reading the test comparison figure", """
# Test comparison figure

## Text column (left)
- Exit-wave error and TEM-image error of the trained model (definitions: "Error measures"), with the values
  for Phi = I and the anchor for comparison.
- With noise: the noise model and the realised noise, on the detector and in the model data
  (definitions: "Noise models"). A reconstruction error BELOW the model-data noise means the layer removed noise.
- If the test used another defocus range than training, a line states both ranges (topic "Defocus range").

## Image grid (right): rows, and columns generated or measured / reconstructed / difference
1. TEM image at the defocus chosen with the slider, full detector average-pooled for display. With noise the
   first panel is the MEASURED (noisy) image; the difference is always reconstructed minus NOISE-FREE.
   Both grey panels share one scale (from the noise-free image; noise outside it is clipped).
2. Exit-wave amplitude |psi| on the n x n nodes.
3. Exit-wave phase arg psi; the difference is arg(psi_rec conj(psi_true)), wrapped to (-pi, pi]. Isolated
   large values occur where |psi| ~ 0 and the phase is undefined.

## Zoom
By default ("Fit width") the three image columns fill the width to the right of the text column and follow
the window size. - / + or Ctrl + mouse wheel set a fixed panel size from 50 % to 600 %; "Fit width" goes back. The panels are
re-rendered: TEM images come from the detector images average-pooled to at most 1024 x 1024 (M = 2048: blocks of
2 x 2 detector pixels), so zooming shows real detail up to that resolution. The exit-wave rows have only n x n
values; zoom shows them as sharp blocks, one per node. "Save SVG" keeps the current zoom (at least 300 px panels).

## Colours
Grey scale: black = low, white = high, range printed under the panel. Differences: blue negative, grey 0,
red positive, symmetric range +-max|difference| printed under the panel. The waves are aligned to the best
global phase before display (as in the error).
""")

ORDER = ["start", "overview", "errors", "noise", "filter", "bias", "shrinkage", "test_figure", "training", "grid",
         "defocus", "anchor", "distributions"]
