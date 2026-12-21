"""2D TEM workflow: band-limited exit waves -> full-size M x M defocus images -> n x n reconstruction.

TEMExperiment holds ONE instrument/model (grid n, detector M, K defocus values in [0, dfmax], hyper-parameters)
and the learned dictionary Phi.  Typical use:
    ex = TEMExperiment(TEMConfig(train_kind="sparse_dict"))
    ex.generate_training()            # waves -> 2048^2 images -> stride-sampled data -> Phi-free anchors
    ex.fit()                          # Algorithm 6.1 from Phi = I
    res = ex.test("sparse_dict", seed=123)    # a NEW image, reconstructed with the trained Phi and with Phi = I
Used by experiments/tem2d.py (batch) and experiments/tem2d_gui.py (window).
"""
import time
from dataclasses import dataclass, asdict

import torch

from .core import ExitWaveDEQ, ForwardOp, Hyper
from .anchor import make_anchor
from .training import train
from .metrics import rel_err_per_sample
from .problems import CT, phase_factors_2d, full_size_images, to_real_space, sample_2d, random_unitary

GB = 2 ** 30


@dataclass
class TEMConfig:
    M: int = 2048                  # detector M x M pixels
    n: int = 64                    # reconstruction grid n x n (n | M); N = n^2 spatial nodes
    K: int = 8                     # defocus images
    dfmax: float = 1.0             # Delta f_j evenly spaced in [0, dfmax]
    nu: float = 0.01               # lambda = nu * rho
    smooth: bool = True            # True: smooth shrinkage (prox of the smooth regulariser R_tau, Chapter 6, default);
                                   # False: soft threshold (prox of the original lambda ||Phi^H psi||_1, Chapters 1-5)
    train_kind: str = "gaussian"   # problems.KINDS_2D
    train_samples: int = 16
    train_seed: int = 1
    sparsity: float = 0.1          # sparse_identity / sparse_dict
    phase: float = 0.5             # weak_phase_object: phase strength
    dict_seed: int = 0             # hidden Phi0 of sparse_dict (shared by training and test waves)
    anchor: str = "auto"           # auto | spectral_opt | spectral | flat
    gs_iters: int = 0              # 0 = auto (500 for the flat start, else 50)
    iters: int = 20                # certified training iterations
    noise: str = "none"            # training images: none | poisson | gaussian  (see add_noise)
    noise_level: float = 0.0       # poisson: mean electron dose per detector pixel; gaussian: sigma / mean intensity
    noise_filter: bool = True      # band-limit filter of the noisy M x M images (uses all detector pixels)


NOISE_MODELS = ("none", "poisson", "gaussian")


def add_noise(img, model, level, gen):
    """Detector noise on a (K, M, M) intensity stack (one exit wave).
    poisson : shot noise.  level = mean electron dose per pixel D;  counts ~ Poisson(D I / mean(I)), rescaled to
              intensity units (E = I, Var = I mean(I) / D).  Relative noise of a pixel 1/sqrt(expected counts):
              signal dependent, never negative.
              This is the physical model of a counting detector.
    gaussian: additive, signal-independent  I + level * mean(I) * xi,  xi ~ N(0, 1)  (for comparison only).
    none / level <= 0: unchanged."""
    if model == "none" or level <= 0:
        return img
    mean = img.mean()
    if model == "poisson":
        return torch.poisson(img * (level / mean), generator=gen) * (mean / level)
    if model == "gaussian":
        return img + level * mean * torch.randn(img.shape, generator=gen, dtype=img.dtype)
    raise ValueError(model)


def bandlimit(img, n):
    """Ideal low-pass filter of (K, M, M) images to the band of the noise-free intensity.  The wave lives on the
    frequencies [-n/2, n/2 - 1]^2, so |A_j psi|^2 (their autocorrelation) lives on [-(n-1), n-1]^2: the filter
    leaves the true image unchanged and removes the noise outside that band (a fraction 1 - ((2n-1)/M)^2).
    Then the stride-M/n pixels the n x n model uses carry the information of ALL detector pixels."""
    M = img.shape[-1]
    keep = (torch.fft.fftfreq(M, d=1.0 / M).abs() <= n - 1).to(torch.float64)
    mask = keep[:, None] * keep[None, :]
    out = torch.empty_like(img)
    for j in range(img.shape[0]):                       # one image at a time: memory O(M^2)
        out[j] = torch.fft.ifft2(torch.fft.fft2(img[j]) * mask).real
    return out


def shrinkage_label(smooth):
    return "smooth shrinkage" if smooth else "soft threshold"


def noise_label(model, level, filt=True):
    if model == "none" or level <= 0:
        return "no noise"
    s = f"Poisson, {level:g} e\u207b/pixel" if model == "poisson" else f"Gaussian, \u03c3 = {level:g}\u00b7mean"
    return s + (", band-limit filter" if filt else "")


def anchor_settings(kind, anchor="auto", gs_iters=0):
    """Weak phase objects need the flat start with many GS iterations (findings §8); the rest spectral_opt + 50."""
    start = ("flat" if kind == "weak_phase_object" else "spectral_opt") if anchor == "auto" else anchor
    return start, gs_iters or (500 if start == "flat" else 50)


def mem_estimate(n, M, K, B, training):
    """Rough peak bytes.  Training holds ~12 dense N x N complex matrices at once (Phi, Phi_new, S, the two
    outer products in `tangent`, Cayley: I, I -/+ S/2, LU, solution, product); a Picard solve ~3 (Phi = I is
    still dense).  Plus the data and one full-size image stack (K M^2 float64 + complex M^2 work arrays)."""
    N = n * n
    dense = (12 if training else 3) * 16 * N ** 2
    vectors = 40 * B * K * N * 16
    images = K * M * M * 8 + 3 * M * M * 16
    return dense + vectors + images


def choose_n(M, K, B, training, budget):
    """Largest n >= 16 dividing M whose estimated peak fits the budget (bytes)."""
    cands = [n for n in range(16, M + 1) if M % n == 0 and mem_estimate(n, M, K, B, training) <= budget]
    if not cands:
        raise ValueError(f"no grid n >= 16 dividing M={M} fits {budget / GB:.1f} GB")
    return max(cands)


def peak_memory_gb():
    """Peak resident memory of this process (Windows: PeakWorkingSetSize; POSIX: ru_maxrss)."""
    try:
        import ctypes
        from ctypes import wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD)] + [
                (f, ctypes.c_size_t) for f in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(c)
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / GB
    except (AttributeError, OSError):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20      # Linux reports KB


@torch.no_grad()
def detector_data(psi, n, M, K, dfmax, pool=0, noise="none", level=0.0, filt=True, seed=0):
    """Full-size images of every wave (+ detector noise, + optional band-limit filter), stride-sampled to the
    n x n model.  Returns (gt_raw (B,K,n*n), pooled, info):
      pooled  measured (noisy, unfiltered) image stack of the FIRST wave, average-pooled (display), or None
      info    gt_clean (B,K,n*n) noise-free samples; noise_detector[b] = ||I_noisy - I|| / ||I|| over all M x M
              pixels; noise_data[b] = the same on the samples the model actually uses (after the filter)."""
    B, stride = psi.shape[0], M // n
    gt_raw, gt_clean = torch.empty(B, K, n * n), torch.empty(B, K, n * n)
    pooled, nd, nm = None, [], []
    gen = torch.Generator().manual_seed(seed)
    noisy_on = noise != "none" and level > 0
    for b in range(B):
        img = full_size_images(psi[b], n, M, K, dfmax)
        gt_clean[b] = img[:, ::stride, ::stride].reshape(K, n * n)
        meas = add_noise(img, noise, level, gen) if noisy_on else img
        nd.append(((meas - img).norm() / img.norm()).item())
        if b == 0 and pool:
            pooled = pool_images(meas.clamp_min(0), pool)
        if noisy_on and filt:
            meas = bandlimit(meas, n)
        gt_raw[b] = meas[:, ::stride, ::stride].reshape(K, n * n).clamp_min(0)
        nm.append(((gt_raw[b] - gt_clean[b]).norm() / gt_clean[b].norm()).item())
        del img, meas
    return gt_raw, pooled, dict(gt_clean=gt_clean, noise_detector=nd, noise_data=nm)


def pool_images(img, pool):
    """(K, M, M) -> (K, p, p) float32 average-pooled, p = the largest divisor of M that is <= pool."""
    M = img.shape[-1]
    p = max(d for d in range(1, min(pool, M) + 1) if M % d == 0)
    f = M // p
    return img.reshape(img.shape[0], p, f, p, f).mean(dim=(2, 4)).float()


@torch.no_grad()
def image_errors(psi_true, psi_hat, n, M, K, dfmax, pool=0):
    """Relative intensity error of the reconstruction on the FULL M x M detector:
    e_j = || |A_j psi_hat|^2 - |A_j psi_true|^2 || / || |A_j psi_true|^2 ||  per defocus j, and e_all over all K.
    psi_* (n*n,) in the same (physical) units; the global phase does not matter.
    Returns (e_per_defocus list, e_all, pooled_true, pooled_hat) (pooled only if pool > 0)."""
    I_t = full_size_images(psi_true, n, M, K, dfmax)
    I_h = full_size_images(psi_hat, n, M, K, dfmax)
    diff = (I_h - I_t).reshape(K, -1).norm(dim=1)
    ref = I_t.reshape(K, -1).norm(dim=1)
    e_all = (diff.norm() / ref.norm()).item()
    pt, ph = (pool_images(I_t, pool), pool_images(I_h, pool)) if pool else (None, None)
    return (diff / ref).tolist(), e_all, pt, ph


NU_TESTED = 0.1        # largest nu of the Chapter 6 / findings experiments


def check_nu(nu):
    """Assumption (I4): lambda = nu rho with nu > 0.  nu = 0 switches the shrinkage off (S = identity), so Phi drops
    out of the layer and there is nothing to train; nu < 0 would give a negative threshold kappa.  (The nu = 0
    reference runs of experiments/tem2d_bias.py and tem2d_noise.py build ExitWaveDEQ directly, outside the theory.)"""
    if not nu > 0:                                         # also rejects NaN
        raise ValueError(f"nu must be > 0 (assumption (I4): lambda = nu rho, nu > 0); got {nu}")
    return nu


class TEMExperiment:
    def __init__(self, cfg: TEMConfig, log=print):
        assert cfg.M % cfg.n == 0, "n must divide M"
        check_nu(cfg.nu)
        self.cfg, self.log = cfg, log
        self.N = cfg.n * cfg.n
        self.op = ForwardOp(phase_factors_2d(cfg.n, cfg.K, cfg.dfmax))
        self.m = ExitWaveDEQ(self.op, Hyper(nu=cfg.nu, smooth=cfg.smooth))
        self.Phi = torch.eye(self.N, dtype=CT)
        self._Phi0 = None
        self._models = {cfg.dfmax: (self.op, self.m)}
        self.data, self.hist, self.summary, self.tests = None, [], {}, []

    def model_for(self, dfmax=None):
        """(ForwardOp, layer) for a focal series Delta f_j in [0, dfmax]; None = the training series.
        |w_j| = 1 for every defocus, so A^H A = K I and all layer constants (tau, L_S, rho, c, kappa) are the
        same as in training: the trained Phi can be applied to data of another defocus range unchanged."""
        dfmax = self.cfg.dfmax if dfmax is None else float(dfmax)
        if dfmax not in self._models:
            op = ForwardOp(phase_factors_2d(self.cfg.n, self.cfg.K, dfmax))
            m = ExitWaveDEQ(op, Hyper(nu=self.cfg.nu, smooth=self.cfg.smooth))
            assert all(abs(getattr(m, a) - getattr(self.m, a)) <= 1e-12 * abs(getattr(self.m, a))
                       for a in ("tau", "L_S", "rho", "lam", "mu", "kappa", "c"))
            self._models[dfmax] = (op, m)
        return self._models[dfmax]

    def hidden_dict(self):
        if self._Phi0 is None:
            self._Phi0 = random_unitary(self.N, self.cfg.dict_seed)
        return self._Phi0

    def waves(self, kind, B, seed, sparsity=None, phase=None):
        c = self.cfg
        return sample_2d(kind, B, c.n, seed=seed, Phi0=self.hidden_dict() if kind == "sparse_dict" else None,
                         sparsity=c.sparsity if sparsity is None else sparsity, phase=c.phase if phase is None else phase)

    @torch.no_grad()
    def prepare(self, psi, kind, anchor=None, gs_iters=None, pool=0, noise="none", level=0.0, filt=True, noise_seed=0,
                dfmax=None):
        """Images (+ noise) -> data g, normalised targets t, scale ||g~||_inf, Phi-free anchors psi0 (Def. 2.1).
        The targets are the noise-free waves; the anchors and the layer see only the (noisy) data.
        dfmax: defocus range of this focal series (None = training range)."""
        c = self.cfg
        dfmax = c.dfmax if dfmax is None else float(dfmax)
        op, m = self.model_for(dfmax)
        gt_raw, pooled, info = detector_data(psi, c.n, c.M, c.K, dfmax, pool, noise, level, filt, noise_seed)
        g, _, t = m.prepare(gt_raw, psi)
        scale = gt_raw.amax(dim=(1, 2))
        start, gs = anchor_settings(kind, c.anchor if anchor is None else anchor, c.gs_iters if gs_iters is None else gs_iters)
        psi0 = make_anchor(m, gt_raw / scale[:, None, None], start, gs)
        clean = info["gt_clean"]
        return dict(g=g, t=t, psi0=psi0, scale=scale, pooled=pooled, start=start, gs_iters=gs, dfmax=dfmax, m=m,
                    noise_detector=info["noise_detector"], noise_data=info["noise_data"],
                    consistency=((op.A(psi).abs() ** 2 - clean).abs().amax() / clean.amax()).item())

    def generate_training(self, pool=0):
        c = self.cfg
        t0 = time.perf_counter()
        psi = self.waves(c.train_kind, c.train_samples, c.train_seed)
        self.data = self.prepare(psi, c.train_kind, pool=min(pool, c.M), noise=c.noise, level=c.noise_level,
                                 filt=c.noise_filter, noise_seed=10 ** 6 + c.train_seed)
        d = self.data
        mean = lambda v: sum(v) / len(v)
        self.summary = dict(data_seconds=time.perf_counter() - t0, consistency=d["consistency"],
                            anchor=d["start"], gs_iters=d["gs_iters"],
                            noise=noise_label(c.noise, c.noise_level, c.noise_filter),
                            noise_detector=mean(d["noise_detector"]), noise_data=mean(d["noise_data"]),
                            anchor_err=rel_err_per_sample(d["psi0"], d["t"]).mean().item())
        self.log(f"training data: {c.train_samples} x {c.K} images of {c.M}x{c.M} ({c.train_kind}), "
                 f"{self.summary['noise']}: relative noise ||I_meas - I||/||I|| "
                 f"{self.summary['noise_detector']:.2%} on the detector -> {self.summary['noise_data']:.2%} in the "
                 f"model data; anchor {d['start']}+GS{d['gs_iters']} "
                 f"err {self.summary['anchor_err']:.2e}, {self.summary['data_seconds']:.1f} s")

    @torch.no_grad()
    def fit(self, iters=None, stop=None):
        """Certified training (Algorithm 6.1) from Phi = I on the training set."""
        d, c = self.data, self.cfg
        assert d is not None, "call generate_training() first"
        I = torch.eye(self.N, dtype=CT)
        ps_I, pic, _ = self.m.solve(I, d["g"], d["psi0"])
        self.summary["layer_err_I"] = rel_err_per_sample(ps_I, d["t"]).mean().item()
        self.log(f"layer error with Phi = I: {self.summary['layer_err_I']:.4e} ({pic} Picard)")
        t0 = time.perf_counter()
        self.Phi, self.hist = train(self.m, d["g"], d["psi0"], d["t"], iters=c.iters if iters is None else iters,
                                    log=self.log, stop=stop)
        ps, _, _ = self.m.solve(self.Phi, d["g"], d["psi0"])
        self.summary.update(train_seconds=time.perf_counter() - t0, steps=len(self.hist),
                            layer_err_Phi=rel_err_per_sample(ps, d["t"]).mean().item(),
                            unitarity=(self.Phi.mH @ self.Phi - I).norm().item())
        self.log(f"trained {len(self.hist)} iterations in {self.summary['train_seconds']:.0f} s "
                 f"({shrinkage_label(c.smooth)}): train error "
                 f"{self.summary['layer_err_I']:.4e} -> {self.summary['layer_err_Phi']:.4e}")
        if not c.smooth and self.hist:                   # conditions of the soft-threshold theory (Chapter 3)
            margin = min(h["kink_margin"] for h in self.hist)
            changes = sum(h["active_changes"] or 0 for h in self.hist)
            self.summary.update(min_kink_margin=margin, active_set_changes=changes)
            self.log(f"soft threshold: closest code coefficient to the kink |u| = kappa: {margin:.2e} kappa "
                     f"(strict complementarity holds if > 0); active-set changes during training: {changes}"
                     + ("" if changes == 0 else " (the gradient theory of Chapter 3 assumes none; the Armijo "
                                                "test still certified every accepted decrease)"))
        self.evaluate_training(ps_I, ps)

    @torch.no_grad()
    def evaluate_training(self, ps_I, ps):
        """Per training sample: phase-aligned exit-wave error (anchor, Phi = I, trained Phi) and the relative
        error of the re-simulated M x M TEM images (all K defocus values) -> summary['per_sample']."""
        d, c = self.data, self.cfg
        t0 = time.perf_counter()
        s = d["scale"].sqrt()[:, None]
        ref = d["t"] * s                         # true wave in physical units (gauge Q): same images as generated
        img = dict(identity=[], trained=[])
        for b in range(ref.shape[0]):
            for key, p in (("identity", ps_I), ("trained", ps)):
                img[key].append(image_errors(ref[b], p[b] * s[b], c.n, c.M, c.K, c.dfmax)[1])
        per = dict(wave_anchor=rel_err_per_sample(d["psi0"], d["t"]).tolist(),
                   wave_identity=rel_err_per_sample(ps_I, d["t"]).tolist(),
                   wave_trained=rel_err_per_sample(ps, d["t"]).tolist(),
                   image_identity=img["identity"], image_trained=img["trained"])
        self.summary["per_sample"] = per
        self.summary["eval_seconds"] = time.perf_counter() - t0
        self.log("per training image (exit-wave error / TEM-image error, trained Phi):")
        for b, (ew, ei) in enumerate(zip(per["wave_trained"], per["image_trained"])):
            self.log(f"  image {b + 1:3d}: {ew:.4e} / {ei:.4e}")
        return per

    @torch.no_grad()
    def test(self, kind, seed, sparsity=None, phase=None, anchor=None, gs_iters=None, pool=512,
             noise="none", noise_level=0.0, noise_filter=True, dfmax=None):
        """Generate ONE new wave + its (noisy) M x M images and reconstruct with the trained Phi and with Phi = I.
        dfmax: defocus range of the test focal series (None = the training range; another value is a
        generalisation test: same K, same layer constants, trained Phi applied unchanged).
        Returns (res, waves, images):  res = errors against the NOISE-FREE truth (exit wave, phase-aligned; TEM
        images on the full detector, per defocus and over all K) and the noise actually realised;
        waves = real-space waves (n x n, physical units, true wave's phase gauge);  images = dict(true=, measured=,
        trained=) noise-free, measured (noisy) and re-simulated M x M image stacks, average-pooled."""
        c = self.cfg
        psi = self.waves(kind, 1, seed, sparsity, phase)
        d = self.prepare(psi, kind, anchor, gs_iters, pool=pool, noise=noise, level=noise_level, filt=noise_filter,
                         noise_seed=2 * 10 ** 6 + seed, dfmax=dfmax)
        df, m = d["dfmax"], d["m"]
        ps, pic, bound = m.solve(self.Phi, d["g"], d["psi0"])
        ps_I, _, _ = m.solve(torch.eye(self.N, dtype=CT), d["g"], d["psi0"])
        t, s = d["t"], d["scale"].sqrt()[:, None]
        align = lambda p: p * torch.exp(1j * torch.angle((p.conj() * t).sum(1, keepdim=True)))   # remove global phase
        e_j, e_img, I_t, I_h = image_errors(t[0] * s[0], ps[0] * s[0], c.n, c.M, c.K, df, pool)
        e_j_I, e_img_I, _, _ = image_errors(t[0] * s[0], ps_I[0] * s[0], c.n, c.M, c.K, df)
        res = dict(kind=kind, seed=seed, sparsity=c.sparsity if sparsity is None else sparsity,
                   phase=c.phase if phase is None else phase, anchor=d["start"], gs_iters=d["gs_iters"],
                   consistency=d["consistency"], picard=pic, picard_bound=bound.item(),
                   err_anchor=rel_err_per_sample(d["psi0"], t).item(),
                   err_Phi_I=rel_err_per_sample(ps_I, t).item(),
                   err_trained=rel_err_per_sample(ps, t).item(),
                   img_err_trained=e_img, img_err_trained_per_defocus=e_j,
                   img_err_Phi_I=e_img_I, img_err_Phi_I_per_defocus=e_j_I,
                   dfmax=df, dfmax_train=c.dfmax,
                   dfs=torch.linspace(0, df, c.K).tolist(), trained_steps=len(self.hist),
                   noise=noise, noise_level=noise_level, noise_filter=noise_filter,
                   noise_label=noise_label(noise, noise_level, noise_filter),
                   noise_detector=d["noise_detector"][0], noise_data=d["noise_data"][0])
        self.tests.append(res)
        waves = dict(true=to_real_space(t * s, c.n)[0], anchor=to_real_space(align(d["psi0"]) * s, c.n)[0],
                     identity=to_real_space(align(ps_I) * s, c.n)[0], trained=to_real_space(align(ps) * s, c.n)[0])
        dfnote = "" if df == c.dfmax else f", defocus range [0, {df:g}] (training [0, {c.dfmax:g}])"
        self.log(f"test image ({kind}, seed {seed}{dfnote}, {res['noise_label']}; relative noise {res['noise_detector']:.2%} "
                 f"detector / {res['noise_data']:.2%} model data): exit-wave error anchor {res['err_anchor']:.3e}, "
                 f"Phi = I {res['err_Phi_I']:.4e}, "
                 f"trained Phi {res['err_trained']:.4e}; TEM-image error (trained Phi) {e_img:.4e}")
        return res, waves, dict(true=I_t, measured=d["pooled"], trained=I_h)

    def report(self):
        """JSON-serialisable record of the session (config, constants, training history, all tests)."""
        m = self.m
        return dict(config=asdict(self.cfg), hyper=asdict(m.hp),
                    constants=dict(c=m.c, rho=m.rho, L_S=m.L_S, tau=m.tau, kappa=m.kappa, lam=m.lam, mu=m.mu),
                    summary=self.summary, hist=self.hist, tests=self.tests,
                    memory=dict(peak_gb=peak_memory_gb(), Phi_gb=16 * self.N ** 2 / GB))
