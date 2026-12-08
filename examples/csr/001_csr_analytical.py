# copyright ############################### #
# This file is part of the Xwakes Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

"""Evaluate the steady-state CSR potential of a Gaussian bunch."""

################################################################################
# Required packages
################################################################################
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, LogLocator
from scipy.constants import epsilon_0
from scipy.integrate import quad
from scipy.special import gamma, pbdv

################################################################################
# User parameters
################################################################################

########################################
# Bunch and established CSR field
########################################
RHO        = 10.0                        # Bend radius [m]
LENGTH     = 1.0                         # Established CSR field length [m]
SIGMA_Z    = 1e-3                        # RMS bunch length [m]
CHARGE     = 1e-9                        # Bunch charge magnitude [C]

########################################
# Longitudinal mesh
########################################
HALF_RANGE = 8 * SIGMA_Z
N_BINS     = [128, 256, 512, 1024]

################################################################################
# Evaluate the analytical Gaussian CSR potential
################################################################################
def gaussian_csr_potential(zeta_eval, radius, sigma_z):
    """Return the Gaussian steady-state CSR energy-kick potential [V/(C m)].

    zeta_eval increases towards the bunch head and is in metres. The positive
    radius and RMS bunch length sigma_z are also in metres. Multiply by the
    bunch charge magnitude and integration length for the energy change [eV]
    of a like, singly charged particle. Negative values represent energy loss.
    """
    zeta_eval = np.asarray(zeta_eval)
    factor = (-1 / (4 * np.pi * epsilon_0) * np.sqrt(2 / np.pi)
              * gamma(2 / 3) / (3 * radius**2 * sigma_z**4)**(1 / 3))
    return (factor * np.exp(-0.25 * (zeta_eval / sigma_z)**2)
            * pbdv(1 / 3, -zeta_eval / sigma_z)[0])


plot_zeta = np.linspace(-HALF_RANGE, HALF_RANGE, 1024)
density   = (np.exp(-0.5 * (plot_zeta / SIGMA_Z)**2)
             / (np.sqrt(2 * np.pi) * SIGMA_Z))
potential = gaussian_csr_potential(plot_zeta, RHO, SIGMA_Z)
fig, axes = plt.subplots(2, 2, figsize = (11, 7), layout = 'constrained')
axes[0, 0].plot(plot_zeta / SIGMA_Z, CHARGE * density * 1e9)
axes[0, 1].plot(plot_zeta / SIGMA_Z, CHARGE * LENGTH * potential * 1e-3,
                'k-', label = 'Analytical Gaussian')

################################################################################
# Integrate the singular kernel on a sequence of meshes
################################################################################
constant = -2 / (4 * np.pi * epsilon_0 * 3**(1 / 3) * RHO**(2 / 3))
errors   = []
print('Longitudinal mesh convergence (|zeta| < 4 sigma_z)')
print('------------------------------------------------')
print(f'{"Bins":>8} {"Bin width [um]":>16} {"Relative L2 [%]":>18}')

for n_bins in N_BINS:

    ########################################
    # Sample the normalized density at cell centres
    ########################################
    dz      = 2 * HALF_RANGE / n_bins
    zeta    = -HALF_RANGE + (np.arange(n_bins) + 0.5) * dz
    density = (np.exp(-0.5 * (zeta / SIGMA_Z)**2)
               / (np.sqrt(2 * np.pi) * SIGMA_Z))

    ########################################
    # Integrate the kernel and transfer the density difference
    ########################################
    # Integrate u**(-1/3) on each interval, then move the backward density
    # difference onto the kernel. The zero-lag coefficient must be retained.
    lag               = np.arange(n_bins)
    integrated_kernel = 1.5 * dz**(-1 / 3) * ((lag + 1)**(2 / 3) - lag**(2 / 3))
    coefficients      = constant * np.diff(np.r_[0.0, integrated_kernel]) / dz
    numerical         = np.convolve(density * dz, coefficients)[:n_bins]
    analytical        = gaussian_csr_potential(zeta, RHO, SIGMA_Z)

    ########################################
    # Compare with the continuous Gaussian potential
    ########################################
    residual = numerical - analytical
    mask     = np.abs(zeta) < 4 * SIGMA_Z
    error    = np.linalg.norm(residual[mask]) / np.linalg.norm(analytical[mask])
    errors.append(error)
    print(f'{n_bins:8d} {dz * 1e6:16.3f} {100 * error:18.6f}')
    if n_bins == N_BINS[0]:
        axes[0, 1].plot(zeta / SIGMA_Z, numerical * CHARGE * LENGTH * 1e-3,
                        '.', label = f'Integrated bins ({n_bins})')
    axes[1, 0].plot(zeta / SIGMA_Z, residual * CHARGE * LENGTH,
                    label = f'{n_bins} bins')

assert np.all(np.diff(errors) < 0)

################################################################################
# Evaluate the density-derivative integral independently
################################################################################
def transformed_integrand(v, zeta_normalized):
    """Return the dimensionless integrand with u/sigma_z = v**3.

    u is the positive source-to-test separation. The substitution removes
    the integrable u**(-1/3) singularity: u**(-1/3) du is proportional
    to 3*v*dv. zeta_normalized is the observation coordinate / sigma_z.
    """
    source = zeta_normalized - v**3
    return -3 * v * source * np.exp(-0.5 * source**2) / np.sqrt(2 * np.pi)


sample_zeta = np.linspace(-3, 3, 13) * SIGMA_Z
quadrature  = []
for zz in sample_zeta:
    integral, _ = quad(
        transformed_integrand, 0, 20**(1 / 3),
        args   = (zz / SIGMA_Z,),
        epsabs = 1e-12,
        epsrel = 1e-11)
    quadrature.append(constant * integral / SIGMA_Z**(4 / 3))

quadrature        = np.array(quadrature)
sample_analytical = gaussian_csr_potential(sample_zeta, RHO, SIGMA_Z)
quadrature_error  = (np.linalg.norm(quadrature - sample_analytical)
                     / np.linalg.norm(sample_analytical))
assert quadrature_error < 1e-10

################################################################################
# Calculate the bunch-average loss and induced energy spread
################################################################################
# Weight the potential by the Gaussian density. The mean-loss coefficient
# also follows analytically from the Gaussian autocorrelation.
normalization = 1 / (4 * np.pi * epsilon_0 * RHO**(2 / 3) * SIGMA_Z**(4 / 3))
mean = quad(
    lambda x: gaussian_csr_potential(x * SIGMA_Z, RHO, SIGMA_Z)
    / normalization * np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), -8, 8)[0]
second_moment = quad(
    lambda x: (gaussian_csr_potential(x * SIGMA_Z, RHO, SIGMA_Z)
               / normalization)**2 * np.exp(-x**2 / 2) / np.sqrt(2 * np.pi),
    -8, 8)[0]
rms = np.sqrt(second_moment - mean**2)
mean_analytic = -gamma(5 / 6) / (6**(1 / 3) * np.sqrt(np.pi))
np.testing.assert_allclose(mean, mean_analytic, rtol = 1e-10)
np.testing.assert_allclose(
    gaussian_csr_potential(2 * sample_zeta, 8 * RHO, 2 * SIGMA_Z),
    sample_analytical / (4 * 2**(4 / 3)))

print('\nGaussian energy modulation\n--------------------------')
print('Mean energy change [keV]: '
      f'{mean * normalization * CHARGE * LENGTH * 1e-3:.6f}')
print(f'Induced rms energy spread [keV]: '
      f'{rms * normalization * CHARGE * LENGTH * 1e-3:.6f}')
print(f'Normalized mean energy change: {mean:.8f}')
print(f'Independent quadrature relative L2 error: {quadrature_error:.3e}')

################################################################################
# Show the energy modulation and numerical convergence
################################################################################
axes[0, 1].plot(sample_zeta / SIGMA_Z, quadrature * CHARGE * LENGTH * 1e-3,
                'x', label = 'Independent quadrature')
axes[0, 0].set(ylabel = 'Charge density [nC/m]', title = 'Gaussian bunch')
axes[0, 1].set(ylabel = 'Energy change [keV]', title = 'Steady-state CSR')
axes[1, 0].set(ylabel = 'Numerical minus analytical [eV]',
               title = 'Longitudinal integration error')
for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
    ax.set(xlim = (-4, 4), xlabel = r'$\zeta/\sigma_z$ (positive to head)')
    ax.grid(alpha = 0.3)
axes[0, 1].legend()
axes[1, 0].legend()

########################################
# The integrated singular kernel gives O(h**(5/3)) for a smooth density
########################################
axes[1, 1].loglog(N_BINS, 100 * np.array(errors), 'o-',
                  label = 'Integrated bins')
axes[1, 1].loglog(
    N_BINS, 100 * errors[0] * (N_BINS[0] / np.array(N_BINS))**(5 / 3),
                  '--', label = r'$h^{5/3}$')
axes[1, 1].set(
    xlabel = 'Longitudinal bins',
    ylabel = 'Relative L2 error [%]',
    title  = r'Mesh convergence ($|\zeta| < 4\sigma_z$)')
axes[1, 1].set_xticks(N_BINS, labels = [str(n) for n in N_BINS])
axes[1, 1].set_xticks([], minor = True)
axes[1, 1].yaxis.set_major_locator(LogLocator(base = 10, subs = (1, 2, 5)))
axes[1, 1].yaxis.set_major_formatter(FormatStrFormatter('%g'))
axes[1, 1].grid(alpha = 0.3, which = 'both')
axes[1, 1].legend()
plt.show()
