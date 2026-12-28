"""Automated verification test suite for Paper III:
  Finite-Nucleus Relativistic Scaling of King-Plot Isotope-Shift Nonlinearities,
  Casimir Spin-Orbit Poles, and Fifth-Force Amplification Across Z = 20-172.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from king_plot_physics import (
    casimir_point_nucleus,
    seltzer_universal_ratio,
    squared_pole_spin_orbit,
    total_binding_energy_zero_param_ha,
)

RESULTS = ROOT / "results"


def test_01_ca_plus_experimental_linearity() -> None:
    d1 = json.loads((RESULTS / "01_ca_yb_experimental_king_plot_audit.json").read_text(encoding="utf-8"))
    fit = d1["Ca_plus_Solaro2020_Knollmann2019"]["fit"]
    assert abs(fit["F_ba"] - (-0.00148328)) < 1e-6
    assert 1.0 < fit["chi2"] < 2.0
    assert fit["dof"] == 1
    assert fit["p_value"] > 0.15


def test_02_yb_plus_experimental_nonlinearity_and_collinearity() -> None:
    d1 = json.loads((RESULTS / "01_ca_yb_experimental_king_plot_audit.json").read_text(encoding="utf-8"))
    yb = d1["Yb_plus_Counts2020"]
    assert abs(yb["linear_king_fit"]["F_ba"] - 1.01141055) < 1e-5
    assert yb["linear_king_fit"]["chi2"] > 8.0
    assert yb["linear_king_fit"]["dof"] == 2
    pats = yb["nonlinearity_patterns"]
    assert pats["cosine_alignment_with_QFS"] > 0.94
    assert pats["cosine_alignment_with_Yukawa"] > 0.99


def test_03_universal_seltzer_and_qfs_scaling_laws() -> None:
    d4 = json.loads((RESULTS / "04_relativistic_king_plot_scaling_laws.json").read_text(encoding="utf-8"))
    sc = d4["universal_scaling_laws"]
    assert sc["C_Seltzer_analytic_rms_pct"] < 6.5
    assert sc["C_QFS_analytic_rms_pct"] < 6.0
    assert abs(seltzer_universal_ratio(120.0) - (-0.0345)) < 0.001


def test_04_high_z_tradeoff_theorem() -> None:
    d4 = json.loads((RESULTS / "04_relativistic_king_plot_scaling_laws.json").read_text(encoding="utf-8"))
    ladder = {r["ion"]: r for r in d4["s_to_p12_dirac_tradeoff_ladder"]}
    assert ladder["Yb+"]["Boost_10MeV_vs_Ca"] > 400.0
    assert ladder["Th3+"]["Boost_10MeV_vs_Ca"] > 2500.0
    assert ladder["E120+"]["Boost_10MeV_vs_Ca"] > 15000.0
    assert ladder["Fl"]["Boost_10MeV_vs_Ca"] > 200000.0
    assert ladder["E120+"]["S5_ratio_vs_Ca"] < 0.02


def test_05_ca_plus_fifth_force_exclusion_bounds() -> None:
    d2 = json.loads((RESULTS / "02_dks_king_plot_moments_and_fifth_force.json").read_text(encoding="utf-8"))
    b = d2["Ca_plus_Solaro2020_95CL_bounds_yeyn_4pi"]
    assert b["1e+02_eV"] < 2e-14
    assert b["1e+05_eV"] < 5e-12
    assert b["1e+07_eV"] < 5e-9


def test_06_casimir_pole_singularity_and_fn_regularization() -> None:
    assert casimir_point_nucleus(1, 117.0) > 60.0
    assert casimir_point_nucleus(1, 120.0) is None
    assert 3.0 < squared_pole_spin_orbit(1, 120.0) < 3.2
    d3 = json.loads((RESULTS / "03_finite_nucleus_casimir_spin_orbit_and_bulk.json").read_text(encoding="utf-8"))
    s7 = d3["homogeneous_spin_orbit_7target_audit"]["summary_all7_rms_pct"]
    assert s7["Casimir_PointNucleus"] > 300.0
    assert s7["Casimir_FiniteNucleus_Exact"] < 15.0
    assert s7["SquaredPole_KappaLocked"] < 15.0
    assert s7["Casimir_FiniteNucleus_Exact"] < s7["Lande_Classical"] * 0.6


def test_07_172_element_zero_param_energy_and_shannon() -> None:
    d3 = json.loads((RESULTS / "03_finite_nucleus_casimir_spin_orbit_and_bulk.json").read_text(encoding="utf-8"))
    el = d3["bulk_172_element_dks_audit"]["energy_law_zero_param"]
    assert el["zero_param_rel_all163_rms_pct"] < 3.2
    assert el["zero_param_rel_natural83_rms_pct"] < 1.5
    assert el["zero_param_rel_superheavy80_rms_pct"] < 4.5
    sh = d3["bulk_172_element_dks_audit"]["shannon_entropy_invariant_Z10_172"]
    assert 5.0 < sh["mean_I_S_nats"] < 5.6
    assert d3["bulk_172_element_dks_audit"]["Z172_shell_fission"]["Delta_8p_SO_eV"] > 100.0
    assert abs(total_binding_energy_zero_param_ha(172.0) - el["E172_ZeroParamRel_Ha"]) < 1.0


def test_08_vector_figures_exist_and_nonempty() -> None:
    for fname in (
        "fig1_king_plot_and_scaling.pdf",
        "fig2_fifth_force_bounds_and_tradeoff.pdf",
        "fig3_casimir_pole_and_bulk_172.pdf",
    ):
        p = ROOT / "paper" / fname
        assert p.exists() and p.stat().st_size > 2000


def main() -> None:
    tests = [
        test_01_ca_plus_experimental_linearity,
        test_02_yb_plus_experimental_nonlinearity_and_collinearity,
        test_03_universal_seltzer_and_qfs_scaling_laws,
        test_04_high_z_tradeoff_theorem,
        test_05_ca_plus_fifth_force_exclusion_bounds,
        test_06_casimir_pole_singularity_and_fn_regularization,
        test_07_172_element_zero_param_energy_and_shannon,
        test_08_vector_figures_exist_and_nonempty,
    ]
    for t in tests:
        t()
        print(f"  PASS  {t.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} PAPER III TESTS PASSED!")


if __name__ == "__main__":
    main()
