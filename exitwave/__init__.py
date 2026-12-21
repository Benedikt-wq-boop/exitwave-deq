"""Implicit (DEQ) exit-wave reconstruction layer with certified dictionary training.

core      : forward operator, layer in signal coordinates, Picard solve, Jacobians, certificates
anchor    : data-only anchors psi0 (spectral, preprocessed spectral, flat wave, Gerchberg-Saxton)
problems  : synthetic test problems (phase factors, exit-wave distributions)
training  : Algorithm 6.1 (adaptive Neumann order, certificate, Armijo with loss error bars, Cayley)
metrics   : phase-aligned relative error
"""
from .core import ForwardOp, Hyper, ExitWaveDEQ, cayley, polar, skew
from .anchor import spectral_opt, gerchberg_saxton, flat_start, make_anchor
from .training import certified_direction, train
from .metrics import rel_err, rel_err_per_sample
