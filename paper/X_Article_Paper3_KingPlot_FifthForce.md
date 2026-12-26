# Hunting a Fifth Force Inside Atomic Clocks — And the Hidden Trap at High Z

Can a tabletop optical atomic clock — measuring frequencies to 18 decimal places — discover a brand-new force of nature between electrons and neutrons?

That is the promise of **King-plot isotope-shift spectroscopy**. Take two narrow optical transitions in an ion and measure how their frequencies shift across four or five even-even isotopes. Under standard leading-order atomic physics, those shifts MUST fall on a straight line. Any statistically significant bend in the line points to either subtle higher-order nuclear structure (how the nucleus deforms as you add neutrons) — or a hypothetical new light boson mediating an electron–neutron fifth force.

In our new preprint (*Finite-Nucleus Relativistic Scaling of King-Plot Isotope-Shift Nonlinearities, Casimir Spin–Orbit Poles, and Fifth-Force Amplification Across Z = 20–172*), we ran a unified, first-principles finite-nucleus relativistic Dirac audit from Calcium ($Z=20$) all the way to the superheavy relativistic horizon ($Z=172$). Four sharp results fell straight out of the math:

### 1. Why Ca+ Is Strictly Linear While Yb+ Zig-Zags — and Why 2 Lines Aren't Enough
Running exact covariance-aware orthogonal-distance regression on peer-reviewed optical-clock tables:
- **$\mathrm{Ca}^+$** (Solaro et al. 2020 + Knollmann et al. 2019): $\chi^2 = 1.47$ ($\mathrm{dof} = 1$, $p = 0.226$) — strictly linear down to $24\;\mathrm{Hz}$, because our first-principles Dirac calculation predicts a Standard-Model quadratic field shift of only $\sim 2\;\mathrm{Hz}$.
- **$\mathrm{Yb}^+$** (Counts et al. 2020): $\chi^2 = 8.49$ ($\mathrm{dof} = 2$), concentrating into a $2.8\sigma$ alternating zig-zag mode ($\zeta_+ = +2.48 \pm 0.88\;\mathrm{kHz}$).
- **The Collinearity Trap:** In a 2-transition, 4-pair $\mathrm{Yb}^+$ King plot, Standard-Model nuclear quadratic field shifts align with the observed zig-zag to $|\cos\theta| = 0.949$ ($\chi^2$ drops from $8.49 \to 0.86$), while a $\Delta N = 2$ Yukawa fifth force aligns to $|\cos\theta| = 0.998$. They point within $18^\circ$ of each other — proving mathematically why a 2-transition plot cannot separate them alone.

### 2. Two Zero-Parameter Universal Relativistic Scaling Laws (Z = 20 to 120)
By switching from noisy finite-difference eigenvalues to exact 14-digit first- and second-order full-spectrum Dirac perturbation theory on a two-parameter Fermi nucleus across 9 benchmark ions ($\mathrm{Ca}^+, \mathrm{Sr}^+, \mathrm{Ba}^+, \mathrm{Yb}^+, \mathrm{Hg}^+, \mathrm{Ra}^+, \mathrm{Th}^{3+}, \mathrm{Fl}, \mathrm{E120}^+$), five orders of magnitude in higher-order nuclear coefficients collapse onto two parameter-free analytic laws:
- **Seltzer nuclear-deformation ratio:** $C_{\mathrm{Seltzer}}(Z) \equiv (F_4/F_2)R_{\mathrm{rms}}^2 = -\frac{9}{200}(Z\alpha)^2$ (**5.96% RMS** across all 9 ions).
- **Quadratic field-shift ratio:** $C_{\mathrm{QFS}}(Z) \equiv (G^{(2)}/F_2)R_{\mathrm{rms}}^2 = -\frac{2}{9}(Z\alpha)^2[1 + \frac{1}{3}(Z\alpha)^2]$ (**5.27% RMS**).

### 3. The High-Z Sensitivity vs. Nuclear-Systematics Trade-Off
Everyone knows heavy ions pull electrons closer to the nucleus, boosting fifth-force sensitivity. We quantified the exact trade-off for relativistic $s\to d/f$ vs. $s\to p_{1/2}$ clock pairs at $m_\phi = 10\;\mathrm{MeV}$:
- **Raw fifth-force boost skyrockets:** $450\times$ in $\mathrm{Yb}^+$, $1189\times$ in $\mathrm{Hg}^+$, $2910\times$ in $\mathrm{Th}^{3+}$, $18{,}615\times$ in $\mathrm{E120}^+$, and $225{,}004\times$ in $\mathrm{Fl}$ compared to $\mathrm{Ca}^+$.
- **Yet nuclear-deformation noise grows EVEN FASTER:** the two-transition fifth-force-to-nuclear-deformation separation ratio $\mathcal{S}_5 = |\Delta D| / |\Delta F_4|$ actually **drops $60\times$** from $\mathrm{Ca}^+$ to $\mathrm{E120}^+$.
- **The Sweet Spot:** $\mathrm{Yb}^+$ ($436\;\mathrm{nm}$ vs. $369\;\mathrm{nm}$) hits a unique local optimum — keeping $47\%$ of $\mathrm{Ca}^+$'s nuclear separation cleanliness while gaining a $450\times$ raw fifth-force boost! Beyond $\mathrm{Yb}^+$, heavy ions like $\mathrm{Ra}^+$ and $\mathrm{Th}^{3+}$ *must* use generalized 3-transition King plots to cancel nuclear deformation before unlocking their $1000\text{--}3000\times$ fifth-force reach.

### 4. Taming the Z = 118.68 Casimir Singularity & All 172 Elements
In the textbook point-nucleus Dirac equation, the Casimir spin–orbit factor blows up to infinity at $Z = \sqrt{3}/(2\alpha) = 118.68$, overshooting Tennessine ($Z=117$) by $+1027\%$. Finite-nucleus Dirac regularization removes the pole completely — matching 7 strict blind Period 6/7 fine-structure doublets to **13.5% RMS** (vs. **410.5%** for point-nucleus Casimir), tracked analytically with zero free parameters by $[1 + (Z\alpha/|\kappa|)^2]^2$ (**14.2% RMS**). Applying the exact same squared-pole factor to the Lieb–Simon–Scott–Schwinger energy law predicts all 163 total atomic binding energies from $Z=10$ to $Z=172$ to **2.89% RMS** (**1.28%** on natural elements) with zero fitted parameters — alongside a radial Shannon information entropy invariant $\mathcal{I}_S = 5.31 \pm 0.16\;\mathrm{nats}$ across the entire periodic table.

No hype. No hidden knobs. Every number, table, and vector figure is backed by open, reproducible Dirac–Kohn--Sham physics.
