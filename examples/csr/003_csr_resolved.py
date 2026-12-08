# copyright ############################### #
# This file is part of the Xwakes Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

"""Track a finite-emittance bunch through a chicane with steady-state CSR."""

################################################################################
# Required packages
################################################################################
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c, e, epsilon_0
from scipy.special import ndtri
from scipy.stats import qmc
import xtrack as xt
import xwakes as xw

################################################################################
# User parameters
################################################################################

########################################
# Chicane geometry
########################################
BEND_LENGTH        = 3.0                 # Reference arc length [m]
BEND_ANGLE         = 0.5                 # Bend-angle magnitude [rad]
OUTER_DRIFT        = 1.0                 # Drift between bends 1/2 and 3/4 [m]
CENTRAL_DRIFT      = 1.0                 # Drift between bends 2/3 [m]

########################################
# Beam and optical waist
########################################
P0C                = 1e9                 # Electron reference momentum [eV/c]
CHARGE             = 50e-12              # Bunch charge magnitude [C]
BETX_CENTRE        = 7.5                 # Central waist beta [m]
BETY_CENTRE        = 7.5                 # Central waist beta [m]
NEMITT_X           = 0.5e-6              # Normalized rms emittance [m rad]
NEMITT_Y           = 0.5e-6              # Normalized rms emittance [m rad]

########################################
# Longitudinal distribution
########################################
CHIRP              = -0.2                # Initial delta-versus-zeta slope [1/m]
SIGMA_DELTA        = 1e-5                # Uncorrelated rms momentum spread
TAIL_FRACTION      = 0.65
TAIL_CENTRE        = -0.24e-3            # Tail peak position [m]
TAIL_SIGMA         = 0.21e-3             # Tail peak rms width [m]
HEAD_CENTRE        = 0.30e-3             # Head peak position [m]
HEAD_SIGMA         = 0.12e-3             # Head peak rms width [m]
INITIAL_HALF_RANGE = 1.2e-3              # Initial bunch support [m]

########################################
# Numerical resolution
########################################
HALF_RANGE         = 1.6e-3              # Wake mesh half-range [m]
N_SLICES           = 256
KICKS_PER_BEND     = 16
N_ZETA_PER_SLICE   = 24                  # Longitudinal samples per wake slice
N_PHASE            = 64                  # Sobol samples per plane (power of 2)
SEED               = 12345
N_PLOT_PARTICLES   = 2500

################################################################################
# Define the magnetic chicane
################################################################################

########################################
# Place four rectangular dipoles along the reference path
########################################
# RBend uses parallel faces, and is specified by its chord. The reference
# arc length determines the curvature and the CSR integration length.
bend_starts = np.r_[0.0, np.cumsum([BEND_LENGTH + OUTER_DRIFT,
                                   BEND_LENGTH + CENTRAL_DRIFT,
                                   BEND_LENGTH + OUTER_DRIFT])]
bend_ends   = bend_starts + BEND_LENGTH
line_length = bend_ends[-1]
chord       = BEND_LENGTH * np.sinc(BEND_ANGLE / (2 * np.pi))
env         = xt.Environment()
line        = env.new_line(
    compose = True, refer = 'start', length = line_length)
line.new('b1', xt.RBend,
    length_straight = chord,
    angle           = BEND_ANGLE,
    rbend_model     = 'curved-body',
    model           = 'bend-kick-bend',
    at              = bend_starts[0])
line.new('b2', 'b1', angle = -BEND_ANGLE, at = bend_starts[1])
line.new('b3', 'b2', at = bend_starts[2])
line.new('b4', 'b1', at = bend_starts[3])

########################################
# Name the central waist and the observation planes
########################################
line.new('mid_chicane', xt.Marker, at = line_length / 2)
observations = [f'after_b{i}' for i in range(1, 5)]
for name, position in zip(observations, bend_ends, strict = True):
    line.new(name, xt.Marker, at = position)
line.end_compose()
line.set_particle_ref('electron', p0c = P0C)
magnetic_line = line.copy()

################################################################################
# Inspect reference geometry and optics
################################################################################

########################################
# Draw the reference chicane
########################################
sv = magnetic_line.survey()
sv.plot(
    projection    = 'ZX',
    labels        = ['b1', 'b2', 'b3', 'b4'],
    boxes         = 'b[1-4]',
    element_width = 0.15,
    legend        = False,
    figsize       = (10, 4))
plt.title('Chicane layout')
plt.tight_layout()

########################################
# Impose a symmetric transverse waist at the centre
########################################
# First propagate zero entrance dispersion to obtain the central dispersion.
# Then prescribe alpha_x = alpha_y = 0 at the central plane, retaining
# that dispersion. This is an open transport, not a periodic solution.
optics_line = magnetic_line.copy()
optics_line.cut_at_s(
    np.linspace(0, line_length, int(line_length / 0.05) + 1),
    with_progress = False)
tw_seed = optics_line.twiss(method = '4d', betx = BETX_CENTRE,
                            bety = BETY_CENTRE)
assert isinstance(tw_seed, xt.TwissTable)
twiss = optics_line.twiss(
    method  = '4d',
    init_at = 'mid_chicane',
    betx    = BETX_CENTRE,
    bety    = BETY_CENTRE,
    alfx    = 0.0,
    alfy    = 0.0,
    dx      = tw_seed['dx', 'mid_chicane'],
    dpx     = tw_seed['dpx', 'mid_chicane'])
entrance = twiss.get_twiss_init(twiss.name[0])
twiss.plot(yl = 'betx bety', yr = 'dx', figsize = (10, 5))
plt.gcf().suptitle('Magnetic-lattice optics (no CSR)')

################################################################################
# Insert local steady-state CSR kicks inside the dipoles
################################################################################

########################################
# Integrate the singular kernel on the longitudinal mesh
########################################
beta0             = float(line.particle_ref.beta0[0])
radius            = BEND_LENGTH / abs(BEND_ANGLE)
ds                = BEND_LENGTH / KICKS_PER_BEND
edges             = np.linspace(-HALF_RANGE, HALF_RANGE, N_SLICES + 1)
centres           = (edges[:-1] + edges[1:]) / 2
dz                = edges[1] - edges[0]
lag               = np.arange(N_SLICES)
integrated_kernel = 1.5 * dz**(-1 / 3) * ((lag + 1)**(2 / 3) - lag**(2 / 3))
constant          = -2 / (4 * np.pi * epsilon_0 * 3**(1 / 3) * radius**(2 / 3))
coefficients      = constant * np.diff(np.r_[0.0, integrated_kernel]) / dz
wake_values       = -ds * coefficients  # Positive wake gives loss.

########################################
# Supply the effective longitudinal wake
########################################
def wake_vs_t(t):
    """Return the effective wake [V/C] for one bend segment.

    Xwakes uses t = -(zeta_test-zeta_source)/(beta0*c). CSR overtakes
    its source, giving nonzero coefficients at negative time lags and
    zero. Round to the nearest mesh index to retain the zero-lag term.
    """
    lag_index = np.rint(-np.asarray(t) * beta0 * c / dz).astype(int)
    valid     = (lag_index >= 0) & (lag_index < N_SLICES)
    return np.where(valid, wake_values[np.clip(lag_index, 0, N_SLICES - 1)],
                    0.0)


########################################
# Place independent kicks at the bend-segment midpoints
########################################
# Each wake has its own slicer and measures the actual arriving bunch.
segment_centres = (np.arange(KICKS_PER_BEND) + 0.5) * ds
kick_positions  = (bend_starts[:, None] + segment_centres).ravel()
wake_names      = [f'csr_{i}' for i in range(len(kick_positions))]
placements      = []
for name, position in zip(wake_names, kick_positions, strict = True):
    component = xw.Component(
        wake             = wake_vs_t,
        plane            = 'z',
        source_exponents = (0, 0),
        test_exponents   = (0, 0),
        name             = 'CSR1D resolved profile')
    wake = xw.Wake(components = [component])
    wake.configure_for_tracking(
        zeta_range = (-HALF_RANGE, HALF_RANGE),
        num_slices = N_SLICES)
    placements.append(env.place(name, obj = wake, at = float(position)))

line.insert(placements, with_progress = False)

################################################################################
# Prepare a quiet, finite-emittance chirped bunch
################################################################################

########################################
# Sample the double-peaked charge profile
########################################
# Subdivide the wake mesh so every full slice initially contains the same
# number of longitudinal samples. Weights represent the smooth density.
z_grid = (-HALF_RANGE
          + (np.arange(N_SLICES * N_ZETA_PER_SLICE) + 0.5)
          * dz / N_ZETA_PER_SLICE)
z_grid = z_grid[np.abs(z_grid) < INITIAL_HALF_RANGE]
tail   = np.exp(-0.5 * ((z_grid - TAIL_CENTRE) / TAIL_SIGMA)**2) / TAIL_SIGMA
head   = np.exp(-0.5 * ((z_grid - HEAD_CENTRE) / HEAD_SIGMA)**2) / HEAD_SIGMA
density = TAIL_FRACTION * tail + (1 - TAIL_FRACTION) * head
z_charge = CHARGE * density / density.sum()

########################################
# Populate each zeta plane with the same quiet phase-space sample
########################################
# A low-discrepancy Gaussian sample represents the transverse normalized
# coordinates and uncorrelated delta. Repeating it at every zeta plane
# avoids introducing random longitudinal density noise. Set the sample
# mean and rms of each normal variate to zero and one, respectively.
sampler = qmc.Sobol(d = 5, scramble = True, rng = np.random.default_rng(SEED))
phase   = ndtri(sampler.random_base2(m = int(np.log2(N_PHASE))))
assert len(phase) == N_PHASE  # Sobol sample count must be a power of two.
phase -= phase.mean(axis = 0)
phase /= phase.std(axis = 0)
normal      = np.tile(phase, (len(z_grid), 1))
zeta        = np.repeat(z_grid, N_PHASE)
macrocharge = np.repeat(z_charge / N_PHASE, N_PHASE)

########################################
# Use the magnetic entrance optics to construct the physical coordinates
########################################
particles = magnetic_line.build_particles(
    particle_on_co = entrance.particle_on_co,
    W_matrix       = entrance.W_matrix,
    x_norm         = normal[:, 0],
    px_norm        = normal[:, 1],
    y_norm         = normal[:, 2],
    py_norm        = normal[:, 3],
    nemitt_x       = NEMITT_X,
    nemitt_y       = NEMITT_Y,
    zeta           = zeta,
    delta          = CHIRP * zeta + SIGMA_DELTA * normal[:, 4],
    weight         = macrocharge / e)
initial = particles.copy()
control = particles.copy()

################################################################################
# Track each bunch once through the chicane
################################################################################
# The named monitor records the four bend exits without separate tracking
# calls or allocating a particle record at every CSR kick and slice boundary.
line.track(particles, multi_element_monitor_at = observations)
record = line.record_multi_element_last_track
assert record is not None
magnetic_line.track(control)

# The monitor is indexed by particle ID; all particles remain active.
assert np.all(np.asarray(particles.state) > 0)
assert np.all(np.asarray(control.state) > 0)
np.testing.assert_array_equal(initial.particle_id, np.arange(len(zeta)))
np.testing.assert_array_equal(particles.particle_id, control.particle_id)
np.testing.assert_array_equal(particles.particle_id, initial.particle_id)
for name in wake_names:
    source_weight = np.asarray(line[name].slicer.num_particles).sum()
    np.testing.assert_allclose(source_weight * e, CHARGE,
                               rtol = 1e-11, atol = 0)

################################################################################
# Inspect the evolution and the model's characteristic scales
################################################################################

########################################
# Read the bunch at the entrance and at the four bend exits
########################################
# The record arrays are ordered by particle ID. Use the original weights
# to form projected rms sizes and charge profiles.
locations = ['Entrance'] + [f'After bend {i}' for i in range(1, 5)]
s_obs     = np.r_[0.0, bend_ends]
zeta_at   = [np.asarray(initial.zeta)] + [
    record.get('zeta', obs_name = name, turn = 0) for name in observations]
x_at      = [np.asarray(initial.x)] + [
    record.get('x', obs_name = name, turn = 0) for name in observations]
np.testing.assert_allclose(zeta_at[-1], particles.zeta, atol = 1e-12)

rows = []
for zz, xx in zip(zeta_at, x_at, strict = True):
    z_mean  = np.average(zz, weights = macrocharge)
    x_mean  = np.average(xx, weights = macrocharge)
    sigma_z = np.sqrt(np.average((zz - z_mean)**2, weights = macrocharge))
    sigma_x = np.sqrt(np.average((xx - x_mean)**2, weights = macrocharge))
    overtaking_length = (24 * radius**2 * sigma_z)**(1 / 3)
    derbenev          = sigma_x / (radius * sigma_z**2)**(1 / 3)
    rows.append([sigma_z * 1e3, sigma_x * 1e3,
                 overtaking_length / BEND_LENGTH, derbenev])
sz, sx, formation_ratio, transverse_ratio = np.array(rows).T

########################################
# Compare the two exit bunches
########################################
r56 = magnetic_line.get_R_matrix(
    particle_on_co = magnetic_line.particle_ref)['R_matrix'][4, 5]
control_mean = np.average(control.zeta, weights = macrocharge)
control_rms  = np.sqrt(np.average((control.zeta - control_mean)**2,
                                  weights = macrocharge))
energy_shift = np.asarray(particles.energy) - np.asarray(control.energy)
zeta_shift   = np.asarray(particles.zeta) - np.asarray(control.zeta)
mean_loss    = np.average(energy_shift, weights = macrocharge)
rms_shift    = np.sqrt(np.average(zeta_shift**2, weights = macrocharge))
assert mean_loss < 0

print('Chicane transport and CSR\n-------------------------')
print(f'R56 [m] (zeta, pzeta convention): {r56:.6f}')
print(f'Linear compression factor 1 + R56*chirp: {1 + r56 * CHIRP:.6f}')
print(f'Macroparticles: {len(zeta):,}; slice width [um]: {dz * 1e6:.2f}')
print(f'CSR kicks per bend: {KICKS_PER_BEND}')
print(f'Exit rms bunch length [mm], without / with CSR: '
      f'{control_rms * 1e3:.6f} / {sz[-1]:.6f}')
print(f'Mean CSR energy change [keV]: {mean_loss * 1e-3:.6f}')
print(f'CSR-induced rms longitudinal displacement [um]: {rms_shift * 1e6:.3f}')

print('\nBunch sizes and steady-state CSR scales\n'
      '--------------------------------------')
xt.Table(
    data = {
        'location':       np.array(locations),
        's [m]':          s_obs,
        'sigma_z [mm]':   sz,
        'sigma_x [mm]':   sx,
        'L_o/L_bend':     formation_ratio,
        'Derbenev ratio': transverse_ratio},
    index = 'location').show(maxwidth = 'full')

################################################################################
# Plot the evolving charge profile and the actual CSR fields
################################################################################

########################################
# Read the source histograms of the first and last wake elements
########################################
first_charge = np.asarray(line[wake_names[0]].slicer.num_particles).ravel() * e
last_charge  = np.asarray(line[wake_names[-1]].slicer.num_particles).ravel() * e
first_rate   = np.convolve(first_charge, coefficients)[:N_SLICES]
last_rate    = np.convolve(last_charge, coefficients)[:N_SLICES]

########################################
# Compare the entrance, maximum-dispersion region and exit
########################################
# Use the raw mesh histograms, with no smoothing of the plotted fields.
fig, axes = plt.subplots(1, 2, figsize = (11, 4), layout = 'constrained')
plot_range = INITIAL_HALF_RANGE * 0.75 * 1e3
for zz, label in [(zeta_at[0], 'Entrance'), (zeta_at[2], 'After bend 2'),
                  (zeta_at[-1], 'Exit')]:
    charge_bins = np.histogram(zz, bins = edges, weights = macrocharge)[0]
    axes[0].plot(centres * 1e3, charge_bins / dz * 1e9, label = label)
axes[0].set(ylabel = 'Charge density [nC/m]', title = 'Bunch evolution')
axes[1].plot(centres * 1e3, first_rate * 1e-3, label = 'First kick')
axes[1].plot(centres * 1e3, last_rate * 1e-3, label = 'Last kick')
axes[1].set(ylabel = 'CSR energy-kick rate [keV/m]',
            title = 'CSR from the arriving bunch')
for ax in axes:
    ax.set(xlim = (-plot_range, plot_range),
           xlabel = r'$\zeta$ [mm] (positive towards head)')
    ax.legend()
    ax.grid(alpha = 0.3)

################################################################################
# Compare the exit distributions with and without CSR
################################################################################

########################################
# Projected charge profiles and finite-width longitudinal phase space
########################################
exit_charge    = np.histogram(particles.zeta, bins = edges,
                              weights = macrocharge)[0]
control_charge = np.histogram(control.zeta, bins = edges,
                              weights = macrocharge)[0]
# Choose representative particle IDs at equal intervals of cumulative charge
# so that the scatter plots represent the weighted, rather than uniform,
# macroparticle distribution. Use the same IDs in both tracked bunches.
cumulative = np.cumsum(macrocharge) / CHARGE
plot_ids   = np.searchsorted(cumulative,
    (np.arange(N_PLOT_PARTICLES) + 0.5) / N_PLOT_PARTICLES)
fig_exit, exit_axes = plt.subplots(2, 2, figsize = (12, 8),
                                   layout = 'constrained')
exit_axes[0, 0].plot(centres * 1e3, exit_charge / dz * 1e9,
    color = 'tab:red', label = 'With CSR')
exit_axes[0, 0].plot(centres * 1e3, control_charge / dz * 1e9,
    'k--', label = 'Without CSR')
exit_axes[0, 0].set(
    xlim   = (-plot_range, plot_range),
    xlabel = r'$\zeta$ [mm]',
    ylabel = 'Charge density [nC/m]',
    title  = 'Exit charge profile')
exit_axes[0, 0].legend()

for bunch, label, color in [
    (initial, 'Entrance', '0.6'),
    (control, 'Exit without CSR', 'black'),
    (particles, 'Exit with CSR', 'tab:red'),
]:
    exit_axes[0, 1].scatter(
        np.asarray(bunch.zeta)[plot_ids] * 1e3,
        np.asarray(bunch.delta)[plot_ids] * 1e6,
        s = 5, color = color, alpha = 0.3, label = label)
exit_axes[0, 1].set(
    xlabel = r'$\zeta$ [mm]',
    ylabel = r'$\delta$ [$10^{-6}$]',
    title  = 'Longitudinal phase space')
exit_axes[0, 1].legend()

########################################
# Compare individual particles at the two exits
########################################
# The line is the charge-weighted mean on the same longitudinal mesh.
# Binning here is a diagnostic only: it does not modify the tracked kicks.
control_zeta = np.asarray(control.zeta)
slice_index  = np.floor((control_zeta + HALF_RANGE) / dz).astype(int)
assert np.all((slice_index >= 0) & (slice_index < N_SLICES))
charge = np.bincount(slice_index, weights = macrocharge,
                     minlength = N_SLICES)
occupied = charge > charge.max() * 1e-4
for ax, values, ylabel in [
    (exit_axes[1, 0], energy_shift * 1e-3,
     'CSR-induced energy change [keV]'),
    (exit_axes[1, 1], zeta_shift * 1e6,
     r'$\zeta_\mathrm{CSR}-\zeta_\mathrm{control}$ [$\mu$m]'),
]:
    weighted_sum = np.bincount(slice_index, weights = macrocharge * values,
                               minlength = N_SLICES)
    ax.scatter(control_zeta[plot_ids] * 1e3, values[plot_ids],
               s = 4, alpha = 0.2, label = 'Particles')
    ax.plot(centres[occupied] * 1e3,
            weighted_sum[occupied] / charge[occupied],
            color = 'tab:blue', label = 'Slice mean')
    ax.set(xlabel = r'No-CSR exit $\zeta$ [mm]', ylabel = ylabel)
exit_axes[1, 0].set_title('Energy modulation relative to the control')
exit_axes[1, 1].set_title('Feedback through magnetic transport')
exit_axes[1, 0].legend()
for ax in exit_axes.ravel():
    ax.grid(alpha = 0.3)
fig_exit.suptitle(f'{CHARGE / 1e-12:g} pC, {P0C / 1e9:g} GeV/c')

plt.show()
