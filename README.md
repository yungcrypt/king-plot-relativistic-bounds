# Finite-Nucleus Relativistic Scaling of King-Plot Isotope-Shift Nonlinearities, Casimir Spin–Orbit Poles, and Fifth-Force Amplification Across Z = 20–172

Standalone publication and reproducibility package for **Paper III** (*Physical Review A* format), by **Peyton Randolph Barrett** (`p@eftc.us`).

## Key Results

1. **Exact Covariance-Aware ODR King-Plot Audits (`Ca+` & `Yb+`):**
   - **$\mathrm{Ca}^+$** (Solaro *et al.* PRL 2020 + Knollmann *et al.* PRA 2019): $F_{\beta\alpha} = -0.00148328$, $\chi^2 = 1.4685$ ($\mathrm{dof} = 1$, $p = 0.226$, $1.21\sigma$) — strictly linear to $24\;\mathrm{Hz}$.
   - **$\mathrm{Yb}^+$** (Counts *et al.* PRL 2020 Table I): $F_{\beta\alpha} = +1.01141055$, $\chi^2 = 8.490$ ($\mathrm{dof} = 2$, $p = 0.0143$, $2.45\sigma$), zig-zag mode $\zeta_+ = +2.479 \pm 0.878\;\mathrm{kHz}$ ($2.82\sigma$). Proves intrinsic two-transition collinearity between Standard-Model nuclear QFS ($|\cos\theta| = 0.9488$, $\chi^2 = 0.86$) and a $\Delta N = 2$ Yukawa fifth force ($|\cos\theta| = 0.9979$, $\chi^2 = 0.045$).
2. **14-Digit Finite-Nucleus Dirac Perturbation Theory & Universal Scaling Laws ($Z = 20 \to 120$):**
   - $C_{\mathrm{Seltzer}}(Z) \equiv (F_4/F_2)R_{\mathrm{rms}}^2 = -\frac{9}{200}(Z\alpha)^2$ (**5.96% RMS** across 9 benchmark ions $\mathrm{Ca}^+$ through $\mathrm{E120}^+$).
   - $C_{\mathrm{QFS}}(Z) \equiv (G^{(2)}/F_2)R_{\mathrm{rms}}^2 = -\frac{2}{9}(Z\alpha)^2[1 + \frac{1}{3}(Z\alpha)^2]$ (**5.27% RMS** across all 9 ions).
3. **High-$Z$ Sensitivity vs. Nuclear-Systematics Trade-Off Theorem:**
   - For $s\to d/f$ vs. $s\to p_{1/2}$ pairs, raw $10\;\mathrm{MeV}$ Yukawa fifth-force sensitivity surges $450\times$ ($\mathrm{Yb}^+$), $1189\times$ ($\mathrm{Hg}^+$), $2910\times$ ($\mathrm{Th}^{3+}$), $1.86\times 10^4\times$ ($\mathrm{E120}^+$), and $2.25\times 10^5\times$ ($\mathrm{Fl}$) over $\mathrm{Ca}^+$, while the two-transition fifth-force-to-nuclear-deformation separation ratio $\mathcal{S}_5 = |\Delta D|/|\Delta F_4|$ drops $60\times$ — with a unique local optimum at $\mathrm{Yb}^+$ ($436$ vs. $369\;\mathrm{nm}$, $0.47\times$ of $\mathrm{Ca}^+$ at $450\times$ boost).
4. **Finite-Nucleus Casimir Spin–Orbit Pole Regularization & 172-Element Bulk Laws:**
   - Removes the $Z = 118.68$ point-nucleus Casimir pole across 7 homogeneous Period 4–6 $\to$ 6/7 blind doublets (**13.46% RMS** exact FN-Dirac, **14.22% RMS** zero-parameter $[1 + (Z\alpha/|\kappa|)^2]^2$ vs. **410.54%** point-nucleus Casimir and **26.47%** classical Landé).
   - Zero-parameter 172-element total relativistic binding energy law: **2.89% RMS** across $Z = 10$--$172$ (**1.28% RMS** natural $Z = 10$--$92$, **3.91% RMS** superheavy $Z = 93$--$172$), radial Shannon entropy invariant $\mathcal{I}_S = 5.31 \pm 0.16\;\mathrm{nats}$, and $110.91\;\mathrm{eV}$ $8p$ shell fission at $Z = 172$.

## Quick Reproduction

```bash
# Run all 4 experiments, regenerate all 3 vector PDF figures, and verify 8/8 unit tests (~15 s):
./scripts/run.sh --all

# Run verification test suite only:
./scripts/run.sh --test
```

## Repository Structure

- `paper/Paper3_KingPlot_Relativistic_Bounds.pdf` — Compiled 10-page *Physical Review A* manuscript
- `paper/main.tex`, `paper/references.bib` — REVTeX 4.2 LaTeX source (25 peer-reviewed references)
- `paper/fig1_*.pdf`, `fig2_*.pdf`, `fig3_*.pdf` — Native vector PDF figures
- `paper/paper3_zenodo_metadata.json` — Ready-to-upload Zenodo metadata JSON
- `paper/X_Article_Paper3_KingPlot_FifthForce.md` — Public science communication article
- `experiments/01_ca_yb_experimental_king_plot_audit.py` — Exact ODR `Ca+` & `Yb+` audits
- `experiments/02_dks_king_plot_moments_and_fifth_force.py` — 14-digit Fermi DKS perturbation suite (9 ions)
- `experiments/03_finite_nucleus_casimir_spin_orbit_and_bulk.py` — Casimir pole regularization & 172-element DKS sweep
- `experiments/04_relativistic_king_plot_scaling_laws.py` — Universal scaling laws & High-$Z$ Trade-Off audit
- `src/king_plot_physics.py` — Core analytical & statistical physics library
- `tests/test_king_plot_paper3.py` — 8-test automated verification suite
