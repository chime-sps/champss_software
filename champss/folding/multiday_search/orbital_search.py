"""
Circular-orbit grid search over the dF0 vs MJD S/N panel.

The orbital model is:
    F_spin(t) = F0_base + A * cos(2π * (t - T0) * F_binary)

where:
    t        – MJD (days)
    F0_base  – rest (barycentre) spin frequency offset, in the same units as
               the f0_offsets axis of the SN_F0_MJD panel (Hz)
    A        – semi-amplitude in spin frequency (Hz)
    F_binary – orbital frequency in cycles/day
    T0       – reference MJD of the orbit (parameterised as phase φ = T0 × F_binary
               so φ ∈ [0, 1))

Grid ranges
-----------
  F0_base  : every f0_offsets bin
  F_binary : 1/(10 × T_total) to 0.5 c/d, spacing 1/T_total
  A        : integer multiples of dF0_step: dF0_step × {1, 2, …, nA}
             where nA = round(F0_range / (4 × dF0_step))
  phase    : ceil(nA × 2π) uniform values in [0, 1), so that one step
             shifts the cosine by ≤ 1 dF bin at the largest amplitude
"""

import numpy as np
from numba import njit, prange


# ---------------------------------------------------------------------------
# Numba search kernel
# ---------------------------------------------------------------------------

@njit(parallel=True)
def _orbital_sn_grid(SN_F0_MJD, f0_offsets, mjds_days, F_bins, phases, A_vals, F0_bases):
    """
    Evaluate the orbital S/N grid.

    Parameters
    ----------
    SN_F0_MJD : float64 array (nF0_full, ndays) – full S/N panel used for the lookup
    f0_offsets : float64 array (nF0_full,) – dF0 axis of SN_F0_MJD in Hz
    mjds_days  : float64 array (ndays,) – observation MJDs
    F_bins     : float64 array (nFbin,) – trial orbital frequencies, c/d
    phases     : float64 array (nPhase,)– trial phases ∈ [0, 1)
    A_vals     : float64 array (nA,)    – trial semi-amplitudes, Hz
    F0_bases   : float64 array (nF0,)   – trial orbit-centre offsets, Hz

    The orbit centre is restricted to F0_bases, but the S/N along the orbit is read from the
    full panel, so orbits whose amplitude reaches beyond the range of F0_bases are evaluated
    correctly (previously the lookup used only the F0_bases sub-panel and clamped to its edges).

    Returns
    -------
    grid : float64 array (nF0, nFbin, nPhase, nA)
        Summed S/N for each orbital parameter combination.
    """
    nF0_full, ndays = SN_F0_MJD.shape
    nF0    = len(F0_bases)
    nFbin  = len(F_bins)
    nPhase = len(phases)
    nA     = len(A_vals)

    grid  = np.zeros((nF0, nFbin, nPhase, nA))
    dF0   = f0_offsets[1] - f0_offsets[0]
    F0min = f0_offsets[0]
    two_pi = 2.0 * np.pi

    for iF0 in prange(nF0):
        F0_base = F0_bases[iF0]
        for iFbin in range(nFbin):
            F_bin = F_bins[iFbin]
            for iPhase in range(nPhase):
                phi = phases[iPhase]
                for iA in range(nA):
                    A = A_vals[iA]
                    total_sn = 0.0
                    for j in range(ndays):
                        # F_orbit = A * cos(2π*(mjd*F_bin − φ))
                        F_orbit = A * np.cos(two_pi * (mjds_days[j] * F_bin - phi))
                        F_total = F0_base + F_orbit
                        # Nearest-bin lookup (f0_offsets is uniformly spaced)
                        k = int((F_total - F0min) / dF0 + 0.5)
                        if k < 0:
                            k = 0
                        elif k >= nF0_full:
                            k = nF0_full - 1
                        total_sn += SN_F0_MJD[k, j]
                    grid[iF0, iFbin, iPhase, iA] = total_sn

    return grid


@njit(parallel=True)
def _orbital_sn_local(SN_F0_MJD, f0_offsets, mjds_days, Fb_loc, phases, A_loc, F0_loc):
    """
    Batched local grids for the refinement: start s has its own trial axes Fb_loc[s],
    A_loc[s], F0_loc[s] (all starts share the phase axis). Parallel over (start, F_bin) so
    that small local grids still use all cores. Returns the best S/N and its indices
    (s, iF0, iFbin, iPhase, iA) per (start, F_bin) row, flattened to nS * nFb.
    """
    nF0_full, ndays = SN_F0_MJD.shape
    nS, nFb = Fb_loc.shape
    nA = A_loc.shape[1]
    nF0 = F0_loc.shape[1]
    nPhase = len(phases)
    dF0 = f0_offsets[1] - f0_offsets[0]
    F0min = f0_offsets[0]
    two_pi = 2.0 * np.pi
    best = np.full(nS * nFb, -np.inf)
    arg = np.zeros((nS * nFb, 5), dtype=np.int64)
    for row in prange(nS * nFb):
        s = row // nFb
        iFb = row % nFb
        F_bin = Fb_loc[s, iFb]
        if F_bin <= 0.0:
            continue
        for iPhase in range(nPhase):
            phi = phases[iPhase]
            cosv = np.empty(ndays)
            for j in range(ndays):
                cosv[j] = np.cos(two_pi * (mjds_days[j] * F_bin - phi))
            for iA in range(nA):
                A = A_loc[s, iA]
                if A <= 0.0:
                    continue
                for iF0 in range(nF0):
                    F0_base = F0_loc[s, iF0]
                    total_sn = 0.0
                    for j in range(ndays):
                        k = int((F0_base + A * cosv[j] - F0min) / dF0 + 0.5)
                        if k < 0:
                            k = 0
                        elif k >= nF0_full:
                            k = nF0_full - 1
                        total_sn += SN_F0_MJD[k, j]
                    if total_sn > best[row]:
                        best[row] = total_sn
                        arg[row, 0] = s
                        arg[row, 1] = iF0
                        arg[row, 2] = iFb
                        arg[row, 3] = iPhase
                        arg[row, 4] = iA
    return best, arg


# ---------------------------------------------------------------------------
# High-level search driver
# ---------------------------------------------------------------------------

def run_orbital_search(SN_F0_MJD, f0_offsets, mjds, n_refine=16, n_fbin_fine=61):
    """
    Build the orbital parameter grid and search it.

    Parameters
    ----------
    SN_F0_MJD : ndarray (nF0, ndays)
    f0_offsets : ndarray (nF0,)   – dF0 axis in Hz
    mjds       : ndarray (ndays,) – observation MJDs
    n_refine   : int – number of separate coarse maxima (in F_bin) re-searched on a fine
                 local grid (0 disables the refinement)
    n_fbin_fine: int – F_bin points across +-1 coarse step in the refinement

    Returns
    -------
    result : dict or None
        None if no orbit is preferred (best S/N ≤ 1.5 × incoherent baseline).
        Otherwise a dict with keys:

          SN_grid      – (nF0, nFbin, nPhase, nA) S/N array
          F_bins       – (nFbin,) trial orbital frequencies
          phases       – (nPhase,) trial phases
          A_vals       – (nA,)    trial amplitudes
          best_sn      – float (after refinement)
          coarse_sn    – float (best of the coarse grid)
          baseline_sn  – float (best incoherent sum)
          F0_best      – Hz  (best f0_offset)
          F_bin_best   – c/d
          phase_best   – [0, 1)
          A_best       – Hz
          indices      – (iF0, iFbin, iPhase, iA) of the coarse maximum
        F0_best, F_bin_best, phase_best, A_best are the refined values.
    """
    T_total = float(mjds[-1] - mjds[0])  # days
    if T_total <= 0 or len(mjds) < 2:
        return None

    dF0_step = float(f0_offsets[1] - f0_offsets[0])
    F0_range = float(f0_offsets[-1] - f0_offsets[0])

    # Orbital frequency grid (cycles / day) — 4× finer than 1/T_total to
    # avoid missing orbits whose period falls between coarse bins
    F_bin_min = 1.0 / (10.0 * T_total)
    F_bin_max = 0.5          # 2-day minimum period
    dF_bin    = 1.0 / (4.0 * T_total)
    F_bins = np.arange(F_bin_min, F_bin_max + 0.5 * dF_bin, dF_bin)
    if len(F_bins) == 0:
        return None

    # A grid: exact multiples of dF0_step up to F0_range / 4
    nA     = max(4, int(round(F0_range / (4.0 * dF0_step))))
    A_vals = dF0_step * np.arange(1, nA + 1, dtype=np.float64)

    # Phase grid: 2× coarser than the 1-bin criterion (factor of 2 speed-up)
    N_phi  = max(8, int(np.ceil(nA * np.pi)))   # ceil(nA * 2π) / 2
    phases = np.linspace(0.0, 1.0, N_phi, endpoint=False)

    # F0 search: centre quarter of the full f0_offsets range
    nF0_full   = len(f0_offsets)
    i0 = nF0_full // 8 * 3          # start at 3/8
    i1 = nF0_full // 8 * 5 + 1      # end   at 5/8  (quarter of full range)
    f0_search      = f0_offsets[i0:i1]
    SN_F0_search   = SN_F0_MJD[i0:i1, :]

    n_iter = len(f0_search) * len(F_bins) * N_phi * nA
    print(
        f"Orbital grid: nF0={len(f0_search)}  nF_bin={len(F_bins)}  "
        f"nPhase={N_phi}  nA={nA}  nDays={len(mjds)}\n"
        f"  dF0={dF0_step:.3e} Hz  dF_bin={dF_bin:.4f} day⁻¹  "
        f"A_max={float(A_vals[-1]):.3e} Hz\n"
        f"  Total iterations: {n_iter:,}"
    )

    # orbit centres from the central quarter, S/N lookup along the orbit over the full panel
    SN_grid = _orbital_sn_grid(
        np.ascontiguousarray(SN_F0_MJD, dtype=np.float64),
        np.asarray(f0_offsets, dtype=np.float64),
        mjds.astype(np.float64),
        F_bins.astype(np.float64),
        phases.astype(np.float64),
        A_vals.astype(np.float64),
        f0_search.astype(np.float64),
    )

    # Incoherent baseline: best coherent sum at any constant F0 (full range)
    baseline_sn = float(np.max(np.sum(SN_F0_MJD, axis=1)))
    coarse_sn   = float(SN_grid.max())

    idx = np.unravel_index(int(np.argmax(SN_grid)), SN_grid.shape)
    iF0, iFbin, iPhase, iA = idx
    best = (coarse_sn, float(f0_search[iF0]), float(F_bins[iFbin]),
            float(phases[iPhase]), float(A_vals[iA]))

    if n_refine > 0:
        refined = _refine_orbits(SN_grid, SN_F0_MJD, f0_offsets, mjds, F_bins, phases,
                                 A_vals, f0_search, dF_bin, n_refine, n_fbin_fine)
        if refined[0] > best[0]:
            best = refined

    return dict(
        SN_grid     = SN_grid,
        F_bins      = F_bins,
        phases      = phases,
        A_vals      = A_vals,
        f0_search   = f0_search,
        best_sn     = best[0],
        coarse_sn   = coarse_sn,
        baseline_sn = baseline_sn,
        F0_best     = best[1],
        F_bin_best  = best[2],
        phase_best  = best[3],
        A_best      = best[4],
        indices     = idx,
    )


def _refine_orbits(SN_grid, SN_F0_MJD, f0_offsets, mjds, F_bins, phases, A_vals,
                   f0_search, dF_bin, n_refine, n_fbin_fine):
    """
    Local fine search around the best coarse solutions.

    The coarse F_bin step 1/(4 T) lets the predicted frequency drift by up to
    ~pi A T dF_bin / 2 over the span (~10 mHz for A = 20 mHz, T = 36 d), so large-amplitude
    orbits fall between grid points and are under-scored.  For the n_refine best separate
    coarse maxima in F_bin (at least 3 coarse steps apart) re-search
      F_bin  : +-1 coarse step, n_fbin_fine points
      phase  : full [0, 1) at the coarse resolution (phase and F_bin are strongly
               correlated because the phase is referenced to MJD 0)
      A      : +-3 coarse steps in half steps
      F0_base: +-6 F0 bins around the coarse centre
    Each start costs ~1% of the coarse grid; returns (sn, F0_base, F_bin, phase, A) of the best refined orbit.
    """
    dF0 = float(f0_offsets[1] - f0_offsets[0])
    dA = float(A_vals[1] - A_vals[0]) if len(A_vals) > 1 else float(A_vals[0])
    fbin_prof = SN_grid.max(axis=(0, 2, 3))
    starts = []
    for i in np.argsort(fbin_prof)[::-1]:
        if any(abs(int(i) - j) < 3 for j in starts):
            continue
        starts.append(int(i))
        if len(starts) >= n_refine:
            break

    nS = len(starts)
    Fb_loc = np.zeros((nS, n_fbin_fine))
    A_loc = np.zeros((nS, 13))
    F0_loc = np.zeros((nS, 13))
    for s, iFbin in enumerate(starts):
        sub = SN_grid[:, iFbin]
        iF0, _, iA = np.unravel_index(int(np.argmax(sub)), sub.shape)
        Fb_loc[s] = F_bins[iFbin] + dF_bin * np.linspace(-1.0, 1.0, n_fbin_fine)
        A_loc[s] = A_vals[iA] + dA * np.arange(-3.0, 3.5, 0.5)
        F0_loc[s] = f0_search[iF0] + dF0 * np.arange(-6, 7)
    best, arg = _orbital_sn_local(np.ascontiguousarray(SN_F0_MJD, dtype=np.float64),
                                  np.asarray(f0_offsets, dtype=np.float64),
                                  np.asarray(mjds, dtype=np.float64), Fb_loc,
                                  np.asarray(phases, dtype=np.float64), A_loc, F0_loc)
    r = int(np.argmax(best))
    s, iF0, iFb, iPh, iA = arg[r]
    return (float(best[r]), float(F0_loc[s, iF0]), float(Fb_loc[s, iFb]),
            float(phases[iPh]), float(A_loc[s, iA]))


# ---------------------------------------------------------------------------
# Plotting helpers (called from SemicoherentFoldSearch.plot)
# ---------------------------------------------------------------------------

def overlay_orbit(ax_2d, ax_top, orbit, f0_offsets, mjds, SN_F0_MJD, show_points=False):
    """
    Overlay the best-fit orbit on the dF0 vs MJD 2D panel and add the
    orbit-summed S/N profile to the top marginal in tab:orange.

    Parameters
    ----------
    ax_2d       : Axes – the dF0 × MJD pcolormesh axes (x=dF0, y=MJD)
    ax_top      : Axes – the marginal axes above ax_2d
    orbit       : dict returned by run_orbital_search
    f0_offsets  : ndarray (nF0,)
    mjds        : ndarray (ndays,)
    SN_F0_MJD  : ndarray (nF0, ndays)
    show_points : bool – also mark, for every day, the F0 bin at which the orbit is evaluated
                  (the nearest-bin look-up of the search)
    """
    F0_best    = orbit['F0_best']
    F_bin_best = orbit['F_bin_best']
    phase_best = orbit['phase_best']
    A_best     = orbit['A_best']

    # Dense curve for the 2D overlay (x=dF0 in mHz, y=MJD – transposed layout)
    mjd_dense = np.linspace(float(mjds.min()), float(mjds.max()), 500)
    F_curve = F0_best + A_best * np.cos(
        2.0 * np.pi * (mjd_dense * F_bin_best - phase_best)
    )
    ax_2d.plot(F_curve, mjd_dense,
               color='white', lw=0.8, ls=':', alpha=0.9, zorder=5)
    if show_points:
        dF0_ = f0_offsets[1] - f0_offsets[0]
        F_days = F0_best + A_best * np.cos(2.0 * np.pi * (np.asarray(mjds) * F_bin_best - phase_best))
        k = np.clip(np.rint((F_days - f0_offsets[0]) / dF0_).astype(int), 0, len(f0_offsets) - 1)
        ax_2d.scatter(f0_offsets[k], mjds, s=28, facecolors='none', edgecolors='red',
                      linewidths=1.0, zorder=6)

    # De-orbited top marginal: roll each day's S/N column by the predicted
    # orbital bin offset, then take the mean over days.  This collapses the
    # sinusoidal track onto the rest frequency and stays on the same y-scale
    # as the existing incoherent mean profile.
    nF0  = len(f0_offsets)
    dF0  = f0_offsets[1] - f0_offsets[0]
    rolled = np.empty_like(SN_F0_MJD)
    for j, mjd in enumerate(mjds):
        delta_F = A_best * np.cos(2.0 * np.pi * (mjd * F_bin_best - phase_best))
        shift   = int(round(delta_F / dF0))
        rolled[:, j] = np.roll(SN_F0_MJD[:, j], -shift)

    orbit_profile = rolled.mean(axis=1)
    orbitprof_std = np.std(np.sort(orbit_profile)[:3*len(orbit_profile)//4] )
    orbitprof_mean = np.mean(np.sort(orbit_profile)[:3*len(orbit_profile)//4] )
    orbit_profile = (orbit_profile - orbitprof_mean)/orbitprof_std

    ax_top.plot(f0_offsets, orbit_profile, color='tab:orange', lw=1, alpha=0.8,
                label='Best Orbit')
    ax_top.legend(fontsize=8, framealpha=0.5, loc='upper right')


def add_corner_plot(fig, gs_corner, orbit):
    """
    Fill the 4×4 corner plot (lower triangle = 2D S/N contours,
    diagonal = 1D marginals, upper triangle = parameter text).

    Parameters
    ----------
    fig       : Figure
    gs_corner : GridSpecFromSubplotSpec – 4 rows × 4 cols
    orbit     : dict returned by run_orbital_search
    """
    SN_grid   = orbit['SN_grid']        # (nF0_search, nFbin, nPhase, nA)
    F_bins    = orbit['F_bins']
    phases    = orbit['phases']
    A_vals    = orbit['A_vals']
    f0_search = orbit['f0_search']

    # Convert F_bin axis to P_orb (days) — flip so the axis is ascending
    P_orb_vals = 1.0 / F_bins[::-1]
    SN_grid_p  = SN_grid[:, ::-1, :, :]   # flip F_bin axis to match P_orb order
    best_P_orb = 1.0 / orbit['F_bin_best']

    param_axes   = [f0_search * 1e3, P_orb_vals, phases, A_vals * 1e3]
    param_labels = [r'$\Delta F_0$ (mHz)', r'$P_\mathrm{orb}$ (day)',
                    r'Phase', r'$A$ (mHz)']
    best_vals    = [orbit['F0_best'] * 1e3, best_P_orb,
                    orbit['phase_best'], orbit['A_best'] * 1e3]

    SN_grid = SN_grid_p   # use the flipped grid throughout

    nparams = 4

    axes = [[None] * nparams for _ in range(nparams)]

    for row in range(nparams):
        for col in range(nparams):
            if col > row:
                continue   # upper triangle – handled separately
            ax = fig.add_subplot(gs_corner[row, col])
            axes[row][col] = ax

            if row == col:
                # 1-D marginal: max over all other axes
                other = tuple(k for k in range(nparams) if k != row)
                profile = SN_grid.max(axis=other)
                ax.plot(param_axes[row], profile, color='tab:blue', lw=1)
                ax.axvline(best_vals[row], color='tab:orange', lw=1, ls='--')
                ax.set_xlim(param_axes[row][0], param_axes[row][-1])
                ax.set_yticks([])
            else:
                # 2-D S/N contour: max over remaining axes
                other = tuple(k for k in range(nparams) if k != row and k != col)
                sn_2d = SN_grid.max(axis=other)
                # sn_2d has shape corresponding to axes [col, row] (col < row)
                # pcolormesh wants (x, y) = (col_axis, row_axis)
                ax.pcolormesh(param_axes[col], param_axes[row],
                              sn_2d.T, cmap='viridis', shading='auto')
                ax.axhline(best_vals[row], color='tab:orange', lw=0.8, alpha=0.8)
                ax.axvline(best_vals[col], color='tab:orange', lw=0.8, alpha=0.8)

            # Axis labels only on edges
            if row == nparams - 1:
                ax.set_xlabel(param_labels[col], fontsize=9)
            else:
                ax.set_xticklabels([])
            if col == 0 and row != 0:
                ax.set_ylabel(param_labels[row], fontsize=9)
            else:
                if row != col:
                    ax.set_yticklabels([])

            ax.tick_params(labelsize=7)

    # Upper-triangle cell (0, nparams-1): print orbital parameters
    ax_text = fig.add_subplot(gs_corner[0, nparams - 1])
    ax_text.axis('off')
    T0_mjd = orbit['phase_best'] / orbit['F_bin_best'] if orbit['F_bin_best'] != 0 else 0.0
    P_orb  = 1.0 / orbit['F_bin_best'] if orbit['F_bin_best'] != 0 else float('inf')
    lines = [
        r'Best-fit orbit',
        r'',
        rf"$\Delta F_0 = {orbit['F0_best']*1e3:.3f}$ mHz",
        rf"$P_\mathrm{{orb}} = {P_orb:.2f}$ d",
        rf"$\phi = {orbit['phase_best']:.3f}$",
        rf"$A = {orbit['A_best']*1e3:.3f}$ mHz",
        r'',
        rf"S/N$_\mathrm{{orb}}$ = {orbit['best_sn']:.1f}",
        rf"S/N$_\mathrm{{base}}$ = {orbit['baseline_sn']:.1f}",
    ]
    ax_text.text(0.05, 0.95, '\n'.join(lines),
                 transform=ax_text.transAxes,
                 va='top', ha='left', fontsize=9,
                 family='monospace')
