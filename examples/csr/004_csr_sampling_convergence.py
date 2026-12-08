# copyright ############################### #
# This file is part of the Xwakes Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

"""Separate CSR macroparticle sampling noise from longitudinal mesh error."""

################################################################################
# Required packages
################################################################################
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c, e, epsilon_0
from scipy.special import gamma, ndtr, ndtri, pbdv
import xpart as xp
import xwakes as xw

################################################################################
# User parameters
################################################################################
RHO         = 10.0                       # Bend radius [m]
LENGTH      = 1.0                        # Established CSR field length [m]
SIGMA_Z     = 1e-3                       # RMS bunch length [m]
CHARGE      = 1e-9                       # Bunch charge magnitude [C]
P0C         = 3e9                        # Electron reference momentum [eV/c]
HALF_RANGE  = 8 * SIGMA_Z
N_SLICES    = 256
N_PARTICLES = [20_000, 80_000, 320_000, 1_280_000]
SEEDS       = [81, 82, 83, 84]

################################################################################
# Configure a wake on a fixed longitudinal mesh
################################################################################
# Configure the kernel once. Each wake.track call slices its new bunch;
# only the latest profile enters this single-passage wake.

########################################
# Integrated singular kernel
########################################
beta0             = float(xp.Particles('electron', p0c = P0C).beta0[0])
dz                = 2 * HALF_RANGE / N_SLICES
lag               = np.arange(N_SLICES)
integrated_kernel = 1.5 * dz**(-1 / 3) * ((lag + 1)**(2 / 3) - lag**(2 / 3))
constant          = -2 / (4 * np.pi * epsilon_0 * 3**(1 / 3) * RHO**(2 / 3))
coefficients      = constant * np.diff(np.r_[0.0, integrated_kernel]) / dz
wake_values       = -LENGTH * coefficients  # Positive wake gives loss.

########################################
# Custom wake callback
########################################
def wake_vs_t(t):
    """Return the effective longitudinal wake [V/C] on the fixed mesh.

    Time t is the Xwakes test-minus-source lag [s]. Radiation overtakes
    its source, so only nonnegative spatial lags contribute. Round to the
    nearest mesh index to retain the full zero-lag coefficient.
    """
    lag_index = np.rint(-np.asarray(t) * beta0 * c / dz).astype(int)
    valid     = (lag_index >= 0) & (lag_index < N_SLICES)
    return np.where(valid, wake_values[np.clip(lag_index, 0, N_SLICES - 1)],
                    0.0)

########################################
# Configure the Xwakes component and slicer
########################################
component = xw.Component(
    wake             = wake_vs_t,
    plane            = 'z',
    source_exponents = (0, 0),
    test_exponents   = (0, 0),
    name             = 'CSR1D integrated bins')
wake      = xw.Wake(components = [component])
wake.configure_for_tracking(
    zeta_range = (-HALF_RANGE, HALF_RANGE),
    num_slices = N_SLICES)


################################################################################
# Establish the smooth bin-integrated reference
################################################################################

########################################
# Exact Gaussian slice charges
########################################
edges        = np.linspace(-HALF_RANGE, HALF_RANGE, N_SLICES + 1)
zeta         = (edges[:-1] + edges[1:]) / 2
exact_charge = CHARGE * np.diff(ndtr(edges / SIGMA_Z))
# Put the exact Gaussian bin charges on slice centres, then track them directly.
particles = xp.Particles(
    'electron',
    p0c    = P0C,
    zeta   = zeta,
    weight = exact_charge / e)
wake.track(particles)
# Reference-linearized energy change [eV].
smooth = np.asarray(particles.delta * particles.p0c * particles.beta0)

########################################
# Separate the fixed-grid analytical error
########################################
factor        = (-1 / (4 * np.pi * epsilon_0) * np.sqrt(2 / np.pi)
          * gamma(2 / 3) / (3 * RHO**2 * SIGMA_Z**4)**(1 / 3))
analytical    = (CHARGE * LENGTH * factor * np.exp(-0.25 * (zeta / SIGMA_Z)**2)
              * pbdv(1 / 3, -zeta / SIGMA_Z)[0])
mask          = np.abs(zeta) < 3 * SIGMA_Z
normalization = np.linalg.norm(smooth[mask])
mesh_error    = (np.linalg.norm((smooth - analytical)[mask])
                 / np.linalg.norm(analytical[mask]))
print(f'Fixed-grid smooth bin-charge error: {mesh_error:.6%}')

########################################
# Check the discrete histogram convolution
########################################
# Reuse the same kernel for a direct convolution of the known bin charges.
np.testing.assert_allclose(
    smooth, np.convolve(exact_charge, LENGTH * coefficients)[:N_SLICES],
    rtol = 1e-10,
    atol = 1e-7)

################################################################################
# Compare random and deterministic macroparticle distributions
################################################################################

########################################
# Sampling-error arrays and profile plots
########################################
random_errors = []
quiet_errors  = []
fig_profiles, profile_axes = plt.subplots(
    1, 2, figsize = (12, 5), sharey = True)

for n_particles in N_PARTICLES:
    seed_errors = []

    ########################################
    # Random Gaussian sampling
    ########################################
    for seed in SEEDS:
        rng       = np.random.default_rng(seed)
        positions = rng.normal(0, SIGMA_Z, n_particles)
        assert np.all(np.abs(positions) < HALF_RANGE)
        macrocharge = np.full(n_particles, CHARGE / n_particles)
        # Track this random realization explicitly through the configured wake.
        particles = xp.Particles(
            'electron',
            p0c    = P0C,
            zeta   = positions,
            weight = macrocharge / e)
        wake.track(particles)
        kicks     = np.asarray(particles.delta * particles.p0c
                               * particles.beta0)
        histogram = np.histogram(positions,
            bins    = edges,
            weights = macrocharge)[0]
        direct    = np.convolve(histogram, LENGTH * coefficients)[:N_SLICES]
        indices   = np.floor((positions + HALF_RANGE) / dz).astype(int)
        np.testing.assert_allclose(kicks, direct[indices],
            rtol = 1e-10,
            atol = 1e-6)
        seed_errors.append(np.linalg.norm((direct - smooth)[mask])
                           / normalization)
        if seed == SEEDS[0]:
            profile_axes[0].plot(zeta / SIGMA_Z, direct / 1e3,
                label = f'{n_particles:,}',
                alpha = 0.7)

    ########################################
    # Equal-weight Gaussian quantiles
    ########################################
    positions   = SIGMA_Z * ndtri((np.arange(n_particles) + 0.5) / n_particles)
    macrocharge = np.full(n_particles, CHARGE / n_particles)
    # Only the particle positions change; use the same native wake machinery.
    particles = xp.Particles(
        'electron',
        p0c    = P0C,
        zeta   = positions,
        weight = macrocharge / e)
    wake.track(particles)
    kicks     = np.asarray(particles.delta * particles.p0c * particles.beta0)
    histogram = np.histogram(positions, bins = edges)[0] * CHARGE / n_particles
    direct    = np.convolve(histogram, LENGTH * coefficients)[:N_SLICES]
    indices   = np.floor((positions + HALF_RANGE) / dz).astype(int)
    np.testing.assert_allclose(kicks, direct[indices],
        rtol = 1e-10,
        atol = 1e-6)

    ########################################
    # Compare sampling errors
    ########################################
    # Evaluate the discrete field on every slice centre, including any empty
    # slice; the tracked-particle comparisons above check the occupied slices.
    quiet_error  = np.linalg.norm((direct - smooth)[mask]) / normalization
    random_error = np.sqrt(np.mean(np.square(seed_errors)))
    random_errors.append(random_error)
    quiet_errors.append(quiet_error)
    profile_axes[1].plot(zeta / SIGMA_Z, direct / 1e3,
        label = f'{n_particles:,}',
        alpha = 0.7)
    print(f'N={n_particles:8d}: random RMS error = {random_error:.4%}; '
          f'quantile error = {quiet_error:.4%}')

assert random_errors[-1] < random_errors[0] / 4
assert quiet_errors[-1] < quiet_errors[0] / 10
log_n = np.log(N_PARTICLES)
random_slope = np.polyfit(log_n, np.log(random_errors), 1)[0]
quiet_slope  = np.polyfit(log_n, np.log(quiet_errors), 1)[0]
print(f'Log-log slope, random sampling: {random_slope:.3f}')
print(f'Log-log slope, equal-weight quantiles: {quiet_slope:.3f}')

################################################################################
# Compare the sampling error with the fixed-mesh error
################################################################################

########################################
# Random and quiet-start energy profiles
########################################
titles = ['Random sampling (first seed)', 'Equal-weight quantiles']
for ax, title in zip(profile_axes, titles, strict = True):
    ax.plot(zeta / SIGMA_Z, smooth / 1e3, 'k--',
            label = 'Smooth bin-integrated reference')
    ax.set(
        xlim   = (-3, 3),
        xlabel = r'$\zeta / \sigma_z$ (positive towards head)',
        ylabel = 'Energy change [keV]',
        title  = title)
    ax.legend()
fig_profiles.tight_layout()

########################################
# Sampling error and fixed-grid error
########################################
fig, ax = plt.subplots(figsize = (8, 5))
ax.loglog(N_PARTICLES, random_errors, 'o-',
          label = f'Random, RMS over {len(SEEDS)} seeds')
ax.loglog(N_PARTICLES, quiet_errors, 's-', label = 'Equal-weight quantiles')
ax.loglog(N_PARTICLES,
    random_errors[0] * np.sqrt(N_PARTICLES[0] / np.array(N_PARTICLES)),
    label = r'$N^{-1/2}$')
ax.axhline(float(mesh_error),
    color     = 'gray',
    linestyle = ':',
    label     = 'Fixed-grid analytical error')
ax.set(
    xlabel = f'Macroparticles ({N_SLICES} slices fixed)',
    ylabel = 'Relative L2 error',
    title  = r'Sampling convergence ($|\zeta| < 3\sigma_z$)')
ax.legend()
ax.grid(True,
    which = 'both',
    alpha = 0.3)
fig.tight_layout()

plt.show()
