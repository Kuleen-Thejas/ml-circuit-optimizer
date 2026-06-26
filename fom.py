"""
Figure of Merit (FoM) equations from the paper.

Eq (1) — LNA:    FoM = G(dB) / ((NF_linear - 1) * P_mW)
Eq (2) — Filter: FoM = 1 / |f_result - f_target|
"""
import numpy as np


def fom_filter(f_result: float, f_target: float, eps: float = 1e-3) -> float:
    """
    Equation (2) from the paper.
    Higher FoM = result is closer to target frequency.
    eps prevents division by zero when perfectly on target.
    """
    return 1.0 / (abs(f_result - f_target) + eps)


def fom_lna(gain_db: float, nf_linear: float, power_mw: float,
            eps: float = 1e-9) -> float:
    """
    Equation (1) from the paper.
    gain_db   : power gain in dB
    nf_linear : noise figure as a linear ratio (not dB)
    power_mw  : DC power consumption in mW
    """
    denominator = (nf_linear - 1.0) * power_mw
    if denominator <= 0:
        return 0.0
    return gain_db / (denominator + eps)


def reward_from_fom(fom_new: float, fom_prev: float) -> float:
    """
    Reward signal used in DQN training:
    positive if FoM improved, negative if it degraded.
    """
    return fom_new - fom_prev
