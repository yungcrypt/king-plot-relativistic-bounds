"""Core analytical and statistical routines for Paper III:
  - Exact orthogonal-distance-regression (ODR) King-plot fitting with covariance
  - Point-nucleus Casimir-Racah vs. |kappa|-locked squared-pole spin-orbit law
  - Zero-parameter 172-element relativistic total atomic binding energy law
  - Universal Seltzer C_Seltzer(Z) and quadratic field-shift C_QFS(Z) scaling laws
"""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize

C_AU = 137.035999084
ALPHA = 1.0 / C_AU
HARTREE_TO_EV = 27.211386245988
HARTREE_TO_GHZ = 6579683.920502
BOHR_FM = 52917.7210903


def exact_odr_king_fit(
    x: np.ndarray,
    sx: np.ndarray,
    y: np.ndarray,
    sy: np.ndarray,
    cov_xy: np.ndarray | None = None,
) -> dict:
    """Exact total-least-squares / ODR King-plot linear fit y = F_ba * x + K_ba."""
    cov = np.zeros_like(x) if cov_xy is None else cov_xy

    def chi2_fn(params: np.ndarray) -> float:
        f_ba, k_ba = params
        var = sy ** 2 + (f_ba ** 2) * (sx ** 2) - 2.0 * f_ba * cov
        resid = y - (f_ba * x + k_ba)
        return float(np.sum((resid ** 2) / var))

    p0 = np.polyfit(x, y, 1)
    res = minimize(chi2_fn, p0, method="Nelder-Mead", options={"xatol": 1e-13, "fatol": 1e-13, "maxiter": 20000})
    f_ba, k_ba = float(res.x[0]), float(res.x[1])
    var = sy ** 2 + (f_ba ** 2) * (sx ** 2) - 2.0 * f_ba * cov
    sig_eff = np.sqrt(var)
    resid = y - (f_ba * x + k_ba)
    z_scores = resid / sig_eff
    chi2 = float(np.sum(z_scores ** 2))
    dof = len(x) - 2
    if dof == 2:
        p_val = math.exp(-0.5 * chi2)
    elif dof == 1:
        p_val = math.erfc(math.sqrt(0.5 * chi2))
    else:
        p_val = float("nan")
    return {
        "F_ba": f_ba,
        "K_ba": k_ba,
        "chi2": chi2,
        "dof": dof,
        "p_value": p_val,
        "residuals": resid.tolist(),
        "sig_eff": sig_eff.tolist(),
        "z_scores": z_scores.tolist(),
    }


def casimir_point_nucleus(l: int, z: float) -> float | None:
    """Exact point-nucleus Casimir-Racah spin-orbit factor H_r^pt(l, Z) (normalized to 1 at Z->0)."""
    x = z * ALPHA
    if x >= float(l):
        return None
    g = math.sqrt(float(l * l) - x * x)
    denom = g * (4.0 * g * g - 1.0)
    if denom <= 0.0:
        return None
    return float(l * (4 * l * l - 1)) / denom


def squared_pole_spin_orbit(kappa_abs: int, z: float) -> float:
    """Zero-free-parameter finite-nucleus regularized |kappa|-locked squared-pole factor."""
    return (1.0 + (z * ALPHA / float(kappa_abs)) ** 2) ** 2


def total_binding_energy_zero_param_ha(z: float) -> float:
    """Zero-parameter relativistic total atomic binding energy -E_tot(Z) in Hartrees (Z = 10..172)."""
    e_nr = 0.768745 * (z ** (7.0 / 3.0)) - 0.5000 * (z ** 2) + 0.2699 * (z ** (5.0 / 3.0))
    e_rel = (1.0 / 3.0) * (z ** 4) * (ALPHA ** 2) * ((1.0 + (z * ALPHA) ** 2) ** 2)
    return e_nr + e_rel


def seltzer_universal_ratio(z: float) -> float:
    """Leading analytic Dirac-Fermi Seltzer ratio C_Seltzer(Z) = -(9/200) * (Z*alpha)^2."""
    return -(9.0 / 200.0) * ((z * ALPHA) ** 2)
