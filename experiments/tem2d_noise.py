"""Poisson (shot) noise on the full M x M detector: does the band-limit filter help, and which nu is best?

M = 2048, n = 64, K = 8, B = 4 waves (seed 1), Phi = I.  For every exit-wave kind, dose D (mean electrons per
pixel) and filter on/off: per-pixel image noise, noise in the n x n model data, anchor error and layer error
for nu in NUS (all phase-aligned exit-wave errors against the noise-free truth).
Run:  python experiments/tem2d_noise.py      -> results/tem2d_noise_n64_M2048_K8.json
"""
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exitwave import ExitWaveDEQ, Hyper
from exitwave.metrics import rel_err_per_sample
from exitwave.problems import CT
from exitwave.tem import TEMConfig, TEMExperiment

torch.set_default_dtype(torch.float64)
M, n, K, B = 2048, 64, 8, 4
DOSES = (10.0, 100.0, 1000.0)
NUS = (0.0, 0.003, 0.01)
KINDS = ("gaussian", "sparse_identity")

ex = TEMExperiment(TEMConfig(M=M, n=n, K=K), log=print)
I = torch.eye(n * n, dtype=CT)
out = dict(config=dict(M=M, n=n, K=K, B=B, doses=DOSES, nus=NUS, kinds=KINDS, seed=1, noise_seed=5))
for kind in KINDS:
    psi = ex.waves(kind, B, seed=1)
    for dose in DOSES:
        for filt in (False, True):
            t0 = time.perf_counter()
            d = ex.prepare(psi, kind, noise="poisson", level=dose, filt=filt, noise_seed=5)
            rec = dict(noise_detector=sum(d["noise_detector"]) / B, noise_data=sum(d["noise_data"]) / B,
                       anchor=rel_err_per_sample(d["psi0"], d["t"]).mean().item())
            for nu in NUS:
                m = ExitWaveDEQ(ex.op, Hyper(nu=nu))
                ps, _, _ = m.solve(I, d["g"], d["psi0"])
                rec[f"layer_nu={nu}"] = rel_err_per_sample(ps, d["t"]).mean().item()
            rec["seconds"] = time.perf_counter() - t0
            out[f"{kind},dose={dose},filter={filt}"] = rec
            print(f"{kind:15s} dose {dose:6.0f} filter {filt!s:5}: image noise {rec['noise_detector']:.3f}, "
                  f"data noise {rec['noise_data']:.4f}, anchor {rec['anchor']:.4f}, "
                  + ", ".join(f"nu={nu}: {rec[f'layer_nu={nu}']:.4f}" for nu in NUS), flush=True)
path = ROOT / "results" / f"tem2d_noise_n{n}_M{M}_K{K}.json"
json.dump(out, open(path, "w"), indent=1)
print("wrote", path.relative_to(ROOT))
