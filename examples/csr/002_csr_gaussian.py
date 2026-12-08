# copyright ############################### #
# This file is part of the Xwakes Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

"""Track longitudinal CSR with a custom Xwakes component."""

################################################################################
# Required packages
################################################################################
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c, e, epsilon_0
from scipy.special import gamma, pbdv
import xpart as xp
import xwakes as xw

################################################################################
# User parameters
################################################################################
RHO        = 10.0                        # Bend radius [m]
LENGTH     = 1.0                         # Established CSR field length [m]
SIGMA_Z    = 1e-3                        # RMS bunch length [m]
CHARGE     = 1e-9                        # Bunch charge magnitude [C]
P0C        = 3e9                         # Electron reference momentum [eV/c]
HALF_RANGE = 8 * SIGMA_Z
N_SLICES   = 512

########################################
# Additional asymmetric profile
########################################
N_PER_SLICE    = 8
TAIL_FRACTION  = 0.65
TAIL_CENTRE    = -0.8 * SIGMA_Z
TAIL_SIGMA     = 0.7 * SIGMA_Z
HEAD_CENTRE    = SIGMA_Z
HEAD_SIGMA     = 0.4 * SIGMA_Z

################################################################################
# Evaluate the analytical Gaussian CSR potential
################################################################################
def gaussian_csr_potential(zeta_eval, radius, sigma_z):
    """Return the Gaussian steady-state CSR potential [V/(C m)].

    The observation coordinate zeta_eval points towards the bunch head.
    All length parameters are in metres. Multiply the potential by |Q| L
    for the energy change [eV] of a like, singly charged particle.
    """
    zeta_eval = np.asarray(zeta_eval)
    factor = (-1 / (4 * np.pi * epsilon_0) * np.sqrt(2 / np.pi)
              * gamma(2 / 3) / (3 * radius**2 * sigma_z**4)**(1 / 3))
    return (factor * np.exp(-0.25 * (zeta_eval / sigma_z)**2)
            * pbdv(1 / 3, -zeta_eval / sigma_z)[0])


################################################################################
# Define the mesh-dependent CSR wake
################################################################################

########################################
# Integrate the singular kernel on the slicer's mesh
########################################
beta0             = float(xp.Particles('electron', p0c = P0C).beta0[0])
dz                = 2 * HALF_RANGE / N_SLICES
zeta              = -HALF_RANGE + (np.arange(N_SLICES) + 0.5) * dz
lag               = np.arange(N_SLICES)
integrated_kernel = 1.5 * dz**(-1 / 3) * ((lag + 1)**(2 / 3) - lag**(2 / 3))
constant          = -2 / (4 * np.pi * epsilon_0 * 3**(1 / 3) * RHO**(2 / 3))
coefficients      = constant * np.diff(np.r_[0.0, integrated_kernel]) / dz
wake_values       = -LENGTH * coefficients  # Positive wake gives loss.

########################################
# Supply the callback and configure a longitudinal wake
########################################
def wake_vs_t(t):
    """Return the effective wake [V/C] at Xwakes time separations [s].

    Xwakes uses t = -(zeta_test-zeta_source)/(beta0*c). Round to the
    nearest mesh lag so the full zero-lag coefficient survives roundoff.
    Negative lag indices correspond to trailing particles and give zero.
    """
    lag_index = np.rint(-np.asarray(t) * beta0 * c / dz).astype(int)
    valid     = (lag_index >= 0) & (lag_index < N_SLICES)
    return np.where(valid, wake_values[np.clip(lag_index, 0, N_SLICES - 1)],
                    0.0)


component = xw.Component(
    wake             = wake_vs_t,
    plane            = 'z',
    source_exponents = (0, 0),
    test_exponents   = (0, 0),
    name             = 'CSR1D integrated bins')
wake = xw.Wake(components = [component])
wake.configure_for_tracking(
    zeta_range = (-HALF_RANGE, HALF_RANGE),
    num_slices = N_SLICES)

################################################################################
# Track the Gaussian charge profile
################################################################################

########################################
# Place a weighted particle at each slice centre
########################################
# Use midpoint quadrature for the Gaussian slice charges, so the same
# discretization as the analytical example is tracked without sampling noise.
macrocharge = (CHARGE * dz * np.exp(-0.5 * (zeta / SIGMA_Z)**2)
               / (np.sqrt(2 * np.pi) * SIGMA_Z))
particles = xp.Particles(
    'electron',
    p0c    = P0C,
    zeta   = zeta,
    weight = macrocharge / e)
wake.track(particles)
# Reference-linearized energy change [eV].
gaussian_kicks = np.asarray(particles.delta * particles.p0c * particles.beta0)

########################################
# Compare the continuous and discrete predictions
########################################
analytical = CHARGE * LENGTH * gaussian_csr_potential(zeta, RHO, SIGMA_Z)
direct     = np.convolve(macrocharge, LENGTH * coefficients)[:N_SLICES]
np.testing.assert_allclose(gaussian_kicks, direct, rtol = 1e-10, atol = 1e-7)
mask  = np.abs(zeta) < 4 * SIGMA_Z
error = (np.linalg.norm((gaussian_kicks - analytical)[mask])
         / np.linalg.norm(analytical[mask]))
direct_error = np.linalg.norm(gaussian_kicks - direct) / np.linalg.norm(direct)
print('Gaussian bunch\n-------------')
print(f'Longitudinal slices: {N_SLICES}')
print(f'Slice width [um]: {dz * 1e6:.3f}')
print(f'Analytical relative L2 error (|zeta| < 4 sigma_z): {error:.6%}')
print(f'Discrete convolution relative L2 error: {direct_error:.3e}')

################################################################################
# Inspect the direction and zero-lag coefficient of the wake
################################################################################

########################################
# Retain the full zero-lag coefficient
########################################
np.testing.assert_allclose(
    wake_vs_t(np.array([-1e-10, 0, 1e-10]) * dz / (beta0 * c)),
    wake_values[0])

########################################
# Isolated source with zero-weight test probes
########################################
# One charged source and zero-weight test probes at every slice center.
source_slice  = N_SLICES // 2
source_charge = np.zeros(N_SLICES)
source_charge[source_slice] = CHARGE
probes = xp.Particles(
    'electron',
    p0c    = P0C,
    zeta   = zeta,
    weight = source_charge / e)
wake.track(probes)
impulse          = np.asarray(probes.delta * probes.p0c * probes.beta0)
expected_impulse = np.zeros(N_SLICES)
expected_impulse[source_slice:] = (CHARGE * LENGTH
                                     * coefficients[:N_SLICES - source_slice])
np.testing.assert_allclose(impulse, expected_impulse,
    rtol = 1e-10,
    atol = 1e-6)

################################################################################
# Track an asymmetric weighted charge profile
################################################################################

########################################
# Sample a smooth double-peaked density with unequal particle weights
########################################
# Place several particles in each slice. The wake uses their slice charges,
# not the analytic form used to generate the distribution.
n_particles = N_PER_SLICE * N_SLICES
positions   = -HALF_RANGE + (np.arange(n_particles) + 0.5) * dz / N_PER_SLICE
tail        = np.exp(-0.5 * ((positions - TAIL_CENTRE) / TAIL_SIGMA)**2)
head        = np.exp(-0.5 * ((positions - HEAD_CENTRE) / HEAD_SIGMA)**2)
density     = (TAIL_FRACTION * tail / TAIL_SIGMA
               + (1 - TAIL_FRACTION) * head / HEAD_SIGMA)
charges     = CHARGE * density / density.sum()
indices     = np.floor((positions + HALF_RANGE) / dz).astype(int)
# Accumulate weights directly to avoid cancellation in the very small tails.
histogram   = np.bincount(indices, weights = charges, minlength = N_SLICES)
direct_asymmetric = np.convolve(histogram, LENGTH * coefficients)[:N_SLICES]
# The continuous solution for the mixture is the linear superposition of
# the shifted Gaussian potentials, independent of the discrete kernel.
analytic_asymmetric = CHARGE * LENGTH * (
    TAIL_FRACTION * gaussian_csr_potential(zeta - TAIL_CENTRE, RHO, TAIL_SIGMA)
    + (1 - TAIL_FRACTION)
    * gaussian_csr_potential(zeta - HEAD_CENTRE, RHO, HEAD_SIGMA))
asymmetric_residual = direct_asymmetric - analytic_asymmetric
asymmetric_error = (np.linalg.norm(asymmetric_residual[mask])
                    / np.linalg.norm(analytic_asymmetric[mask]))

########################################
# Electron, positron, and charge-doubling comparisons
########################################
print('\nLike-charge CSR for the asymmetric profile')
print('-------------------------------------------')
print(f'{"Species":<12} {"Charge [nC]":>14} {"Mean kick [keV]":>18}')
kick_profiles = {}
for species, charge_scale in [
    ('electron', 1), ('positron', 1), ('electron', 2)
]:
    particles = xp.Particles(
        species,
        p0c    = P0C,
        zeta   = positions,
        weight = charge_scale * charges / e)
    wake.track(particles)
    kicks = np.asarray(particles.delta * particles.p0c * particles.beta0)
    np.testing.assert_allclose(kicks, charge_scale * direct_asymmetric[indices],
        rtol = 1e-10,
        atol = 1e-6)
    assert wake.slicer is not None
    np.testing.assert_allclose(
        np.asarray(wake.slicer.num_particles).ravel() * e,
        charge_scale * histogram,
        rtol = 1e-12,
        atol = 1e-24)
    kick_profiles[species, charge_scale] = kicks
    mean_kick = np.average(kicks, weights = charges)
    print(f'{species:<12} {CHARGE * charge_scale * 1e9:14.3f} '
          f'{mean_kick * 1e-3:18.6f}')

asymmetric_kicks = kick_profiles['electron', 1]
print('Gaussian-superposition relative L2 error (|zeta| < 4 sigma_z): '
      f'{asymmetric_error:.6%}')

################################################################################
# Compare the analytical, discrete and tracked energy kicks
################################################################################

########################################
# Compare the tracked Gaussian modulation with the analytical solution
########################################
fig, ax = plt.subplots(figsize = (7, 4.5), layout = 'constrained')
ax.plot(zeta / SIGMA_Z, analytical * 1e-3, 'k-', label = 'Analytical')
ax.plot(zeta / SIGMA_Z, gaussian_kicks * 1e-3, 'o',
        markersize = 3,
        markevery  = max(1, N_SLICES // 64),
        label      = f'Xwakes ({N_SLICES} slices)')
ax.set(
    xlim   = (-4, 4),
    xlabel = r'$\zeta/\sigma_z$ (positive to head)',
    ylabel = 'Energy change [keV]',
    title  = 'Gaussian CSR: analytical and tracked')
ax.grid(alpha = 0.3)
ax.legend()

########################################
# Effective discrete kernel (not a physical point-charge wake)
########################################
fig_wake, wake_axes = plt.subplots(2, 2, figsize = (11, 7))
lag = np.arange(-2, 9)
discrete_wake = component.function_vs_zeta(lag * dz, beta0 = beta0)
wake_axes[0, 0].stem(lag, discrete_wake / 1e15)
wake_axes[0, 0].set(
    xlabel = 'Test-minus-source separation / bin width',
    ylabel = 'Effective wake [10$^{15}$ V/C]',
    title  = 'Discrete CSR coefficients')

########################################
# Overtaking impulse response
########################################
wake_axes[0, 1].plot((zeta - zeta[source_slice]) / dz, expected_impulse / 1e3,
    'o', label = 'Discrete prediction')
wake_axes[0, 1].plot((zeta - zeta[source_slice]) / dz, impulse / 1e3,
    'x', label = 'Xwakes')
wake_axes[0, 1].set(
    xlim   = (-2, 8),
    xlabel = 'Test-minus-source separation / bin width',
    ylabel = 'Energy change [keV]',
    title  = 'Discrete impulse response')
wake_axes[0, 1].legend()

########################################
# Resolve the asymmetric charge profile and its energy modulation
########################################
plot_range = 4 * SIGMA_Z * 1e3
wake_axes[1, 0].plot(zeta * 1e3, histogram / dz * 1e9)
wake_axes[1, 0].set(
    xlim   = (-plot_range, plot_range),
    xlabel = r'$\zeta$ [mm]',
    ylabel = 'Charge density [nC/m]',
    title  = 'Asymmetric charge profile')

wake_axes[1, 1].plot(zeta * 1e3, analytic_asymmetric / 1e3, 'k-',
    label = 'Gaussian superposition')
wake_axes[1, 1].plot(zeta * 1e3, direct_asymmetric / 1e3, '--',
    label = 'Discrete convolution')
wake_axes[1, 1].plot(positions * 1e3, asymmetric_kicks / 1e3,
    '.', markersize = 2, label = 'Xwakes particles')
wake_axes[1, 1].set(
    xlim   = (-plot_range, plot_range),
    xlabel = r'$\zeta$ [mm]',
    ylabel = 'Energy change [keV]',
    title  = 'CSR from the asymmetric bunch')
wake_axes[1, 1].legend()
fig_wake.tight_layout()

plt.show()
