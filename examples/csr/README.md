<!--
This file is part of the Xwakes Package.
Copyright (c) CERN, 2026.
-->

# Coherent synchrotron radiation

Demonstration of longitudinal 1D coherent synchrotron radiation (CSR)
using the custom wake interface in Xwakes.

| Example | Contents |
| --- | --- |
| [001_csr_analytical.py](001_csr_analytical.py) | Gaussian energy modulation and integration of the singular kernel |
| [002_csr_gaussian.py](002_csr_gaussian.py) | Custom Xwakes wake and weighted bunch profiles |
| [003_csr_resolved.py](003_csr_resolved.py) | CSR and bunch compression in a chicane |
| [004_csr_sampling_convergence.py](004_csr_sampling_convergence.py) | Sensitivity to macroparticle sampling |

## Longitudinal CSR

The examples use free-space, ultrarelativistic steady-state 1D CSR for a
single bunch and one passage.
With $\zeta$ increasing towards the head, line density $\lambda$
normalized to unity and bend radius $\rho>0$, the potential is

$$
P(\zeta)=C\int_0^\infty\frac{\lambda'(\zeta-u)}{u^{1/3}}\,du,
\qquad C=-\frac{2}{4\pi\epsilon_0\,3^{1/3}\rho^{2/3}}.
$$

Radiation from the tail catches up with particles ahead. For like,
singly charged particles, $\Delta E=|Q|LP$ in eV, with $P$ in V/(C m),
charge magnitude $|Q|$ in C and integration length $L$ in m.
The Gaussian head gains energy but the bunch loses energy on average.

`001` and `002` use a 1 nC Gaussian bunch with $\sigma_z=1$ mm and
$\rho=10$ m. The 1 m integration length represents an established CSR field.
The Gaussian solution uses a parabolic cylinder function and scales as
$\rho^{-2/3}\sigma_z^{-4/3}$ at fixed $\zeta/\sigma_z$.

## Custom wake

`001` interpolates the density linearly (zero outside the mesh) and
integrates the singular kernel against its derivative. For slice width
$h$, define

$$
A_j=\frac32 h^{-1/3}[(j+1)^{2/3}-j^{2/3}],\quad
K_j=\frac{C}{h}(A_j-A_{j-1}),\quad A_{-1}=0.
$$

The potential on the mesh is $P_i=\sum_{j=0}^i (\lambda_{i-j}h)K_j$.
`002` supplies $W_j=-LK_j$ in V/C to a longitudinal `Component`.
A positive wake gives energy loss. These are mesh-dependent effective
coefficients, not point-charge wake samples. Rebuild them when the slice
width or range changes.

Xwakes uses $t=-(\zeta_{\rm test}-\zeta_{\rm source})/(\beta_0c)$;
CSR therefore uses negative callback times and the full zero-lag coefficient.
For singly charged particles, the kick is
$\Delta\delta=-e\sum_k w_kW_{i-k}/(\beta_0p_0c)$ with $p_0c$ in eV.
Here $w_k$ is the sum of macroparticle weights (charge magnitude divided
by $e$) in slice $k$, not density. No extra slice-width factor is needed.

## Chicane and sampling

`003` follows a chirped, double-peaked 50 pC bunch at 1 GeV/c through four
rectangular dipoles. The open optics have transverse waists at the centre.
Each CSR kick measures the arriving bunch, which has finite emittance
and uncorrelated energy spread.

The 1D model assumes longitudinal scales much larger than $\rho/\gamma^3$
and much smaller than $\rho$, and a transverse size small compared with
$(\rho\sigma_z^2)^{1/3}$. The 3 m dipoles are longer than the characteristic
overtaking length $(24\rho^2\sigma_z)^{1/3}$ (about 0.65 m at the entrance).
CSR is applied in the local steady-state approximation, assuming slow
profile evolution over this length. Transients, radiation in drifts, shielding,
space charge, transverse CSR and incoherent radiation are omitted.

`004` compares random Gaussian particles with equal-weight quantiles
at fixed slice width. The smooth bin-charge solution separates sampling
noise from the mesh error. Since CSR differentiates the density, finer
slicing can amplify sampling noise. Quiet sampling does not model
physical shot noise.

## References

- [Saldin, Schneidmiller and Yurkov, NIM A 398 (1997), 373–394](https://doi.org/10.1016/S0168-9002(97)00822-X).
- [Borland, LINAC 2002](https://proceedings.jacow.org/l02/PAPERS/MO202.PDF).
