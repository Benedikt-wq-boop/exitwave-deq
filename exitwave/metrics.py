import torch


def rel_err_per_sample(psi, target):
    """min_alpha ||e^{i alpha} psi - target|| / ||target||, per sample (rows)."""
    ip = (psi.conj() * target).sum(1).abs()
    num = (psi.abs() ** 2).sum(1) + (target.abs() ** 2).sum(1) - 2 * ip
    return num.clamp_min(0).sqrt() / target.norm(dim=1)


def rel_err(psi, target):
    return rel_err_per_sample(psi, target).mean().item()
