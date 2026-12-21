"""2D distributions (sample_2d), the train() stop hook and the TEM workflow (exitwave/tem.py)."""
import json
import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from exitwave import ExitWaveDEQ, ForwardOp, Hyper, make_anchor, train
from exitwave.problems import KINDS_2D, sample, sample_2d, to_real_space, phase_factors_2d, random_unitary, CT
from exitwave.tem import (TEMConfig, TEMExperiment, anchor_settings, choose_n, image_errors, add_noise, bandlimit,
                          GB)
from exitwave.figures import training_errors_scene, comparison_scene, to_svg
import xml.etree.ElementTree as ET

torch.set_default_dtype(torch.float64)
n = 16


@pytest.mark.parametrize("kind", KINDS_2D)
def test_sample_2d_shapes_and_reproducible(kind):
    Phi0 = random_unitary(n * n, 0) if kind == "sparse_dict" else None
    a = sample_2d(kind, 3, n, seed=2, Phi0=Phi0)
    b = sample_2d(kind, 3, n, seed=2, Phi0=Phi0)
    assert a.shape == (3, n * n) and a.dtype == CT
    assert torch.isfinite(a.real).all() and torch.isfinite(a.imag).all()
    assert torch.equal(a, b)
    assert not torch.equal(a, sample_2d(kind, 3, n, seed=3, Phi0=Phi0))


def test_sample_2d_properties():
    assert torch.equal(sample_2d("gaussian", 2, n, seed=1), sample("gaussian", 2, n * n, seed=1))
    w = to_real_space(sample_2d("weak_phase_object", 2, n, seed=1, phase=0.3), n)
    assert torch.allclose(w.abs(), torch.ones_like(w.abs()), atol=1e-12)          # pure phase object
    assert w.angle().abs().max() < 0.3 * 6                                          # weak: |phase| ~ 0.3 * std-1 field
    box = sample_2d("uniform_box", 2, n, seed=1)
    assert box.real.abs().max() <= 1 and box.imag.abs().max() <= 1
    sp = sample_2d("sparse_identity", 4, n, seed=1, sparsity=0.2)
    assert abs((sp != 0).double().mean().item() - 0.2) < 0.05


def test_anchor_settings_and_choose_n():
    assert anchor_settings("weak_phase_object") == ("flat", 500)
    assert anchor_settings("gaussian") == ("spectral_opt", 50)
    assert anchor_settings("gaussian", "flat", 7) == ("flat", 7)
    assert choose_n(2048, 8, 32, True, 8 * GB) == 64


def test_soft_threshold_workflow():
    """TEMConfig(smooth=False) builds soft-threshold layers (training and test model), train() records the two
    conditions of the soft-threshold theory, and a smooth run records neither."""
    from exitwave.tem import shrinkage_label
    logs = []
    ex = TEMExperiment(TEMConfig(M=64, n=n, K=8, train_samples=3, iters=2, smooth=False), log=logs.append)
    assert ex.m.hp.smooth is False and ex.model_for(3.0)[1].hp.smooth is False
    ex.generate_training()
    ex.fit()
    assert len(ex.hist) >= 1 and all(h["kink_margin"] > 0 for h in ex.hist)          # strict complementarity
    assert ex.hist[0]["active_changes"] is None and all(isinstance(h["active_changes"], int) for h in ex.hist[1:])
    assert ex.summary["min_kink_margin"] == min(h["kink_margin"] for h in ex.hist)
    assert any("soft threshold: closest code coefficient" in s for s in logs)
    assert any("kink=" in s for s in logs)
    res, waves, images = ex.test("gaussian", seed=5, pool=32)
    assert res["err_trained"] < 0.06
    rep = ex.report()
    assert rep["hyper"]["smooth"] is False and rep["config"]["smooth"] is False
    json.dumps(rep)
    ex2 = TEMExperiment(TEMConfig(M=64, n=n, K=8, train_samples=2, iters=1), log=lambda s: None)
    ex2.generate_training()
    ex2.fit()
    assert "kink_margin" not in ex2.hist[0] and "min_kink_margin" not in ex2.summary
    assert shrinkage_label(True) == "smooth shrinkage" and shrinkage_label(False) == "soft threshold"


def test_nu_must_be_positive():
    """Assumption (I4): nu > 0; the workflow refuses nu <= 0 and NaN."""
    from exitwave.tem import check_nu
    for bad in (0.0, -0.01, float("nan")):
        with pytest.raises(ValueError):
            check_nu(bad)
        with pytest.raises(ValueError):
            TEMExperiment(TEMConfig(M=64, n=n, nu=bad), log=lambda s: None)
    assert check_nu(0.01) == 0.01


def test_image_errors():
    """Zero for the same wave and for a global phase; equals the direct formula otherwise."""
    psi = sample_2d("gaussian", 2, n, seed=5)
    e_j, e, pt, ph = image_errors(psi[0], psi[0] * 1j, n, 4 * n, 4, 1.0, pool=8)
    assert e < 1e-13 and max(e_j) < 1e-13 and pt.shape == (4, 8, 8)
    from exitwave.problems import full_size_images
    It, Ih = full_size_images(psi[0], n, 4 * n, 4), full_size_images(psi[1], n, 4 * n, 4)
    e_j, e, _, _ = image_errors(psi[0], psi[1], n, 4 * n, 4, 1.0)
    assert abs(e - ((Ih - It).norm() / It.norm()).item()) < 1e-12
    assert abs(e_j[2] - ((Ih[2] - It[2]).norm() / It[2].norm()).item()) < 1e-12


def test_noise_models():
    """Poisson: unbiased, relative std 1/sqrt(dose) on a flat image; Gaussian: std = level * mean."""
    g = torch.Generator().manual_seed(0)
    flat = torch.full((2, 64, 64), 3.0)
    for dose in (10.0, 1000.0):
        p = add_noise(flat, "poisson", dose, g)
        assert abs(p.mean().item() / 3 - 1) < 0.02
        assert abs((p.std() / p.mean()).item() * dose ** 0.5 - 1) < 0.05
        assert (p >= 0).all()
    q = add_noise(flat, "gaussian", 0.1, g)
    assert abs(q.std().item() / 0.3 - 1) < 0.05
    assert torch.equal(add_noise(flat, "none", 5.0, g), flat)


def test_bandlimit_keeps_true_image_and_removes_noise():
    """The filter is exact on noise-free images (band of |A psi|^2) and cuts the noise in the model data."""
    from exitwave.problems import full_size_images
    from exitwave.tem import detector_data
    M = 8 * n
    psi = sample_2d("gaussian", 2, n, seed=5)
    img = full_size_images(psi[0], n, M, 4)
    assert ((bandlimit(img, n) - img).norm() / img.norm()).item() < 1e-12
    _, _, raw = detector_data(psi, n, M, 4, 1.0, noise="poisson", level=50.0, filt=False, seed=3)
    _, _, flt = detector_data(psi, n, M, 4, 1.0, noise="poisson", level=50.0, filt=True, seed=3)
    assert raw["noise_detector"] == flt["noise_detector"]                     # same noise realisation
    ratio = sum(flt["noise_data"]) / sum(raw["noise_data"])
    assert ratio < 0.5                                                         # (2n-1)/M ~ 0.24 in theory


def test_png_encoder_and_fit_width():
    """png_rgb writes the raw RGB rows (filter byte 0) exactly; Fit width gives a figure no wider than asked."""
    import base64, zlib
    from exitwave.figures import png_rgb, comparison_panel_for_width, CMP_IMG_X, CMP_GAP, CMP_RIGHT, wrap
    rgb = torch.randint(0, 256, (5, 7, 3), generator=torch.Generator().manual_seed(0)).to(torch.uint8)
    png = base64.b64decode(png_rgb(rgb))
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    n_idat = int.from_bytes(png[33:37], "big")                   # IHDR chunk is 8 + 13 + 4 bytes after signature
    raw = zlib.decompress(png[41:41 + n_idat])
    want = b"".join(b"\x00" + bytes(rgb[i].flatten().tolist()) for i in range(5))
    assert raw == want
    for w in (600, 777, 1600):
        P = comparison_panel_for_width(w)
        assert CMP_IMG_X + 3 * P + 2 * CMP_GAP + CMP_RIGHT <= w < CMP_IMG_X + 3 * (P + 1) + 2 * CMP_GAP + CMP_RIGHT
    s = "relative noise ||I_meas - I|| / ||I||: 1.23 % on the detector, 0.0771 % in the data the model uses"
    lines = wrap(s, 12.5, 270)
    assert " ".join(lines) == s and len(lines) > 1 and all(len(l) * 12.5 * 0.50 <= 270 for l in lines)


def test_help_topics_cover_every_button():
    """Every help key used in the window exists, and every topic is listed and non-empty."""
    import re
    exp = pathlib.Path(__file__).resolve().parents[1] / "experiments"
    sys.path.insert(0, str(exp))
    from tem2d_help import ORDER, TOPICS, GETTING_STARTED_TIP
    assert ORDER[0] == "start" and len(GETTING_STARTED_TIP) >= 5       # tooltip and guide share the steps
    assert all(s in TOPICS["start"][1] for s in GETTING_STARTED_TIP)
    src = (exp / "tem2d_gui.py").read_text(encoding="utf-8")
    used = set(re.findall(r'help="(\w+)"', src)) | set(re.findall(r'_help_btn\([^,]+, "(\w+)"\)', src)) \
        | set(re.findall(r'helpwin\.show\("(\w+)"\)', src))
    assert used and used <= set(TOPICS)
    assert set(ORDER) == set(TOPICS) and all(len(TOPICS[k][1]) > 200 for k in ORDER)


def test_train_stop_hook_leaves_phi_unchanged():
    op = ForwardOp(phase_factors_2d(n, 8))
    psi = sample_2d("gaussian", 2, n, seed=3)
    m = ExitWaveDEQ(op, Hyper(nu=0.01))
    g, _, t = m.prepare(op.A(psi).abs() ** 2, psi)
    psi0 = make_anchor(m, (g + m.hp.delta) ** 2 - m.hp.delta ** 2)
    Phi, hist = train(m, g, psi0, t, iters=5, stop=lambda: True)
    assert hist == [] and torch.equal(Phi, torch.eye(n * n, dtype=CT))
    calls = []
    Phi, hist = train(m, g, psi0, t, iters=5, stop=lambda: calls.append(1) or len(calls) > 2)
    assert len(hist) == 2 and all(h["status"] == "step" for h in hist)


def test_test_defocus_override():
    """Test focal series with another dfmax: same layer constants, data of the new series, trained Phi reused;
    None and the training value give identical results."""
    from exitwave.problems import full_size_images
    cfg = TEMConfig(M=64, n=n, K=8, train_kind="gaussian", train_samples=3, iters=1)
    ex = TEMExperiment(cfg, log=lambda s: None)
    ex.generate_training()
    ex.fit()
    r0, _, _ = ex.test("gaussian", seed=7, pool=32)
    r1, _, _ = ex.test("gaussian", seed=7, pool=32, dfmax=cfg.dfmax)
    assert r0["err_trained"] == r1["err_trained"] and r0["dfmax"] == r0["dfmax_train"] == cfg.dfmax
    op4, m4 = ex.model_for(4.0)
    assert op4 is not ex.op and ex.model_for(4.0)[1] is m4 and ex.model_for(None)[1] is ex.m
    for a in ("tau", "L_S", "rho", "lam", "kappa", "c"):
        assert abs(getattr(m4, a) - getattr(ex.m, a)) <= 1e-12 * abs(getattr(ex.m, a))
    res, waves, images = ex.test("gaussian", seed=7, pool=64, dfmax=4.0)     # pool = M: unpooled (float32)
    assert res["dfmax"] == 4.0 and res["dfmax_train"] == cfg.dfmax
    assert res["dfs"] == pytest.approx([4.0 * j / 7 for j in range(8)])
    assert res["consistency"] < 1e-12                        # the test model matches the dfmax = 4 images
    psi_true = waves["true"]                                 # (n, n) real space, physical units
    I4 = full_size_images(torch.fft.fft2(psi_true, norm="ortho").reshape(-1), n, 64, 8, 4.0)
    assert ((images["true"].double() - I4).norm() / I4.norm()).item() < 1e-6
    assert res["err_trained"] < 0.06 and res["err_anchor"] < 0.05
    ET.fromstring(to_svg(comparison_scene(res, waves, images, 7, P=40)))
    json.dumps(ex.report())


@pytest.mark.parametrize("train_kind,test_kind", [("gaussian", "uniform_box"), ("sparse_dict", "sparse_dict"),
                                                  ("weak_phase_object", "weak_phase_object")])
def test_workflow_train_then_new_test_image(train_kind, test_kind):
    cfg = TEMConfig(M=64, n=n, K=8, train_kind=train_kind, train_samples=3, iters=2)
    logs = []
    ex = TEMExperiment(cfg, log=logs.append)
    ex.generate_training(pool=32)
    assert ex.data["consistency"] < 1e-12 and ex.data["pooled"].shape == (8, 32, 32)
    ex.fit()
    assert 1 <= len(ex.hist) <= 2 and ex.summary["unitarity"] < 1e-10
    per = ex.summary["per_sample"]
    assert all(len(v) == 3 for v in per.values())
    assert max(per["wave_trained"]) < 0.06 and max(per["image_trained"]) < 0.2
    res, waves, images = ex.test(test_kind, seed=99, pool=32)
    assert res["consistency"] < 1e-12
    assert res["err_trained"] < 0.06 and res["err_Phi_I"] < 0.06
    assert images["true"].shape == images["trained"].shape == (8, 32, 32)
    assert len(res["img_err_trained_per_defocus"]) == 8 and res["img_err_trained"] < 0.2
    res_n, waves_n, images_n = ex.test(test_kind, seed=99, pool=32, noise="poisson", noise_level=1000.0)
    assert 0 < res_n["noise_data"] < res_n["noise_detector"] and images_n["measured"].shape == (8, 32, 32)
    assert res_n["err_trained"] < 0.2
    for scene in (training_errors_scene(per, "wave"), training_errors_scene(per, "image"),
                  comparison_scene(res, waves, images, 7, P=40), comparison_scene(res_n, waves_n, images_n, 7, P=40)):
        ET.fromstring(to_svg(scene))                      # well-formed SVG
    # the displayed waves are phase-aligned: their error equals the phase-aligned metric
    e = ((waves["trained"] - waves["true"]).norm() / waves["true"].norm()).item()
    assert abs(e - res["err_trained"]) < 1e-9
    if train_kind == "sparse_dict":                       # training and test share the hidden dictionary
        assert ex.hidden_dict() is ex._Phi0
    json.dumps(ex.report())                               # the session record is JSON-serialisable
