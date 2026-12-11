import logging
import math
import os
import json
from importlib.resources import files
from datetime import datetime, timezone
from functools import cached_property, lru_cache

import numpy as np
import scipy.stats as stats
from scipy.fft import rfft
from scipy.signal import correlate
from scipy.special import chdtri, erf
from scipy.optimize import curve_fit
from astropy import time, coordinates as coord, units as u

from sps_common.constants import DM_CONSTANT, FREQ_BOTTOM, FREQ_TOP, TSAMP
from sps_common.interfaces.utilities import sigma_sum_powers
from sps_databases import db_utils
from beamformer.utilities.common import find_closest_pointing

from pygdsm import HaslamSkyModel
from astropy.coordinates import SkyCoord
import astropy.units as u
import healpy as hp

log = logging.getLogger(__name__)

TPA_profiles = np.load(os.path.dirname(__file__) + "/smoothed_baselined_TPA_pulses.npz")
kernels = np.load(os.path.dirname(__file__) + "/kernels.npz")

# parameters of the system:
GAIN = 1.16e-3  # K mJy^-1
TSYS = 50  # K
BETA = 1.15 #andrade et al 2025

# dispersion constant in ms
KAPPA = 8.3e6 #ms
# pointing map switchover:
V2_START = datetime(2026, 2, 27, tzinfo=timezone.utc)

def gaussian(mu, sig):
    x = np.linspace(0, 1, 1024)
    return np.exp(-0.5 * ((x - mu) / sig) ** 2) / (sig * np.sqrt(2 * np.pi))

def dm_distribution(x, mu, sig, l):
    gauss = l * np.exp(l * (2 * mu + l * sig**2 - 2 * x) / 2) / 2
    tail = 1 - erf(
        (mu + l * sig**2 - x) / np.sqrt(2) / sig
    )  # complimentary error function

    return gauss * tail / np.sum(gauss * tail)

@lru_cache(maxsize=None)
def _haslam_map_600MHz():

    """ Cache skymap generation for repeated use."""

    haslam = HaslamSkyModel(freq_unit="MHz", spectral_index=-2.6)
    return haslam.generate(600), haslam.nside

def _radec_to_xyz(ra_deg, dec_deg):
    
    """ This function converts ra/dec in degrees to a cartesian vector """

    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    cos_dec = np.cos(dec)
    return np.stack([cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)], axis=-1)

@lru_cache(maxsize=None)
def _load_pointing_file(file_name):
    
    """ This function loads the pointing map ONCE and caches it."""
    
    resource = files("beamformer") / "data" / file_name
    with resource.open("r") as f:
        pointings = json.load(f)
    ra = np.array([p["ra"] for p in pointings])
    dec = np.array([p["dec"] for p in pointings])
    return pointings, _radec_to_xyz(ra, dec)


def load_pointing_map(date):
    
    """ We switched pointing maps on Feb 27th, 2026... """

    if date >= V2_START:
        file_name = "pointings_map_v2-0.json"
    else:
        file_name = "pointings_map_v1-3.json"
    
    return _load_pointing_file(file_name)

def get_nchan(ra, dec, date):

    """ Match a pointing with its nearest neighbor in vector space. """

    pointings, xyz = load_pointing_map(date)
    idx = np.argmax(xyz @ _radec_to_xyz(ra, dec))
    
    return pointings[idx]["nchans"]

def generate_injection(pspec, f_nyquist=508):
    """
    This function generates a random injection and its parameters.
    """
    f_dist = np.loadtxt(os.path.dirname(__file__) + "/atnf_freqs.txt", usecols=[1])
    f_log = np.logspace(-3, 2.7, int((4 / 6) * len(f_dist)))
    f_choices = np.concatenate([f_dist, f_log])
    f_choices = f_choices[f_choices < f_nyquist]
    f = np.random.choice(f_choices)

    dm_spread = np.linspace(1, pspec.dms[-1], 10000)
    dm_weights = 0.6 * dm_distribution(dm_spread, 24, 24, 0.02)
    dm_weights += 0.4 / len(dm_spread)
    # 24 is chosen as the maximum DM value at b = 90 deg from NE2001
    dm = np.random.choice(dm_spread, p=dm_weights)

    S_choices = np.logspace(np.log10(5e-2), np.log10(5e-1), 10000)
    S = np.random.choice(S_choices)

    prof_idx = np.random.choice(range(len(TPA_profiles.keys())))
    prof = TPA_profiles[str(prof_idx)]

    injection_dict = {
        "TPA_idx": prof_idx,
        "profile": prof,
        "flux": S,
        "frequency": f,
        "DM": dm,
    }

    return injection_dict


def x_to_chi2(x, df):
    """
    This function returns the approximate equivalent chi2 value for a normal
    distribution sigma. This function returns results with no greater than 0.01% error.

    Inputs:
    --------
        x (float): value in a normal distribution
        df (int) : degrees of freedom in your chi-squared distribution

    Returns:
    --------
        chi2 (float): approximate chi-squared value
    """

    if x <= 7.3:
        mean = 0.0
        sd = 1.0

        # Calculate the cumulative distribution function (CDF) of normal distribution
        p = stats.norm.cdf(x, loc=mean, scale=sd)

        # Calculate the cumulative distribution function (CDF) of chi-squared distribution
        chi2 = stats.chi2.ppf(p, df)

        return chi2 / 2

    else:
        # A&S 26.2.23. This is the inverse of the operation for logp in PRESTO
        A = 2.515517
        B = 0.802853
        C = 0.010328
        D = 1.432788
        E = 0.189269
        F = 0.001308
        const = np.array([F, E - x * F, D - C - x * E, 1 - B - x * D, -(x + A)])
        t = np.roots(const)[1]
        prob = np.exp(-(t**2) / 2)

        chi2 = chdtri(df, prob)

        # normalize to CHAMPSS power spectrum by dividing by 2
        return chi2 / 2

def solve_kepler(M, e, tol=1e-12, max_iter=50):
    """Solve Kepler's equation M = E - e*sin(E) via Newton-Raphson"""
    E = M.copy()
    for _ in range(max_iter):
        dE = (M - E + e * np.sin(E)) / (1 - e * np.cos(E))
        E += dE
        if np.max(np.abs(dE)) < tol:
            break
    return E

def spin_evolution_BT(t, nu_0, A1, PB, T0, e, omega):
    """
    Spin frequency evolution using BT model (Blandford & Teukolsky 1976)
    Valid for arbitrary eccentricity, unlike ELL1.

    Parameters:
    -----------
    t : array
        Times (MJD)
    nu_0 : float
        Intrinsic spin frequency (Hz)
    A1 : float
        Projected semi-major axis (light-seconds)
    PB : float
        Orbital period (days)
    T0 : float
        Time of periastron passage (MJD)  <-- replaces TASC
    e : float
        Orbital eccentricity
    omega : float
        Argument of periastron (radians)  <-- replaces eps1/eps2

    Returns:
    --------
    nu : array
        Observed spin frequency (Hz)
    """
    # Convert PB to seconds
    PB_sec = PB * 86400.0

    # Mean anomaly (t and T0 both in MJD/days, ratio is dimensionless)
    M = 2 * np.pi * (t - T0) / PB

    # Eccentric anomaly via Newton-Raphson
    E = solve_kepler(M, e)

    # Rate of change of Roemer delay (= v_r/c, positive = pulsar moving away)
    # dΔ_R/dt = (A1 * 2π/PB_sec) / (1 - e·cosE) * (-sinω·sinE + √(1-e²)·cosω·cosE)
    sqrt_1me2 = np.sqrt(1 - e**2)
    d_delta_R_dt = (
        A1 * (2 * np.pi / PB_sec) / (1 - e * np.cos(E))
        * (-np.sin(omega) * np.sin(E) + sqrt_1me2 * np.cos(omega) * np.cos(E))
    )

    # Doppler shift: receding (d_delta_R_dt > 0) → redshift → frequency decreases
    nu_obs = nu_0 * (1 - d_delta_R_dt)
    return nu_obs

class Injection:
    """This class allows pulse injection."""

    def __init__(
        self,
        pspec_obj,
        full_harm_bins,
        DM,
        frequency,
        profile,
        scale_injections=False,
        flux=None,
        sigma=None,
        TPA_idx=None,
        orbit_params = None,
    ):
        self.pspec = pspec_obj.power_spectra
        self.ndays = pspec_obj.num_days
        self.pspec_obj = pspec_obj
        self.birdies = pspec_obj.bad_freq_indices
        self.f = frequency
        self.deltaDM = self.onewrap_deltaDM()
        self.true_dm = DM
        self.trial_dms = self.pspec_obj.dms
        self.true_dm_trial = np.argmin(np.abs(self.trial_dms - self.true_dm))
        
        if not TPA_idx:
            self.phase_prof = np.array(profile)
        else:
            self.phase_prof = TPA_profiles[str(TPA_idx)]
        
        self.TPA_idx = TPA_idx
        self.sigma = sigma
        self.flux = flux
        self.power_threshold = 1
        self.full_harm_bins = full_harm_bins
        self.rescale_to_expected_sigma = scale_injections
        self.use_rfi_information = True
        self.W = self.get_fwhm()
        self.Tsky = self.get_tsky()
        self.orbit_params = orbit_params


        if flux is not None:
            self.use_sigma = False
        else:
            self.use_sigma = True

    def get_tsky(self):

        """ Uses a cached Haslam map to estimate tsky."""
        sky_map, nside = _haslam_map_600MHz()
        ra = self.pspec_obj.ra  # degrees
        dec = self.pspec_obj.dec  # degrees
        coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
        gal_coord = coord.galactic
        pix_idx = hp.ang2pix(nside, gal_coord.l.deg, gal_coord.b.deg, lonlat=True)
        temperature = sky_map[pix_idx]
        log.info(f"Sky temperature at RA={ra}, Dec={dec}: {temperature:.2f} K")
        return temperature

    def get_width(self):
        phase_width = np.mean(self.phase_prof) / max(self.phase_prof)
        time_width = phase_width / self.f

        return time_width

    def get_fwhm(self):
        phi = np.linspace(0, 1, 1024)
        acf = correlate(self.phase_prof, self.phase_prof)[len(self.phase_prof) - 1 :]
        hwhm_idx = np.where(acf <= 0.5 * acf[0])[0][0]
        hwhm = phi[hwhm_idx]
        fwhm = 2 * hwhm / np.sqrt(2)
        time_fwhm = fwhm / self.f

        return time_fwhm

    def onewrap_deltaDM(self):
        """Return the deltaDM where the dispersion smearing is one pulse period in
        duration.
        """
        deltaDM = 1 / (1.0 / FREQ_BOTTOM**2 - 1.0 / FREQ_TOP**2) / self.f / DM_CONSTANT
        return deltaDM



    def smear_fft(self, scaled_fft):
        

        #---------------------
        # intrachannel smearing
        #---------------------

        start_date = self.pspec_obj.datetimes[0] 
        nchan = get_nchan(
                ra=self.pspec_obj.ra,
                dec=self.pspec_obj.dec,
                date=self.pspec_obj.datetimes[0],
                )
        dnu = (FREQ_TOP - FREQ_BOTTOM) / nchan
        nu_0 = 500 #MHz, approx
        dt_chan = KAPPA * self.true_dm * dnu / nu_0**3 # in ms
        dt_chan /= 1e3 #in s

        log.info(f"Intrachannel smearing is about {dt_chan} s.")

        #---------------------
        # incorrect dedispersion
        #---------------------
        
        dm_offset = np.abs(self.true_dm - self.trial_dms[self.true_dm_trial])
        log.info(f'DM offset is {dm_offset} pcc.')
        dt_dedisp = DM_CONSTANT * dm_offset * (1 / FREQ_BOTTOM**2 - 1 / FREQ_TOP**2) #in s
        
        log.info(f"Smearing from incorrect dedispersion is about {dt_dedisp} s.")

        #---------------------
        # create smearing kernel
        #---------------------

        #see paper for explanation of the 1.25 factor!
        t_eff = np.sqrt(1.25*TSAMP**2 + dt_chan**2 + dt_dedisp**2)
        log.info(f"The effective time resolution is t_eff = {t_eff} s.")

        fwhm = t_eff * self.f  # get the FWHM in units of the pulse period
        conversion_factor = 2 * np.sqrt(2 * np.log(2))
        sigma = fwhm / conversion_factor  # convert from sigma to fwhm

        if sigma > 1 / 1024:
            smear_gaussian = gaussian(0.5, sigma)
            smear_fft = rfft(smear_gaussian)[1:]
            smear_fft /= max(np.abs(smear_fft))
            smeared_fft = smear_fft[: len(scaled_fft)] * scaled_fft
            return smeared_fft

        else:
            return scaled_fft

    def sigma_to_power(self, n_harm, df):
        """
        This function converts an input Gaussian sigma to an approximately equivalent
        power. In order to do so, we have to estimate the number of summed harmonics in
        our final profile. This code was largely written by Scott Ransom.

        Inputs:
        -------
            n_harm (int): number of harmonics before the Nyquist cutoff frequency
        Returns:
        -------
            scaled_fft (arr): the first Nsignif harmonics of the FFT of the pulse profile, scaled so that the sum
            of the powers will equal the input sigma, and not including the zeroth harmonic
            n_harm (int): The actually inected number of harmonics.
        """
        # Compute the normalized powers of the injected profile (Sum of pows == 1)

        prof_fft = rfft(self.phase_prof)[1:]
        norm_pows = np.abs(prof_fft) ** 2.0
        maxpower = norm_pows.sum()

        if maxpower.all() == 0:
            return np.zeros(len(n_harm))

        else:
            norm_pows /= maxpower
            # check the sum of powers is 1
            assert math.isclose(norm_pows.sum(), 1.0)
            Nallharms = len(norm_pows)

            # Compute the theoretical power in the harmonics where we will inject
            # a significant amount of our power (i.e. > 1%)
            Nsignif = int(((norm_pows / norm_pows.max()) > 0.01).sum())

            # use ALL HARMONICS to calculate power
            power = x_to_chi2(self.sigma, 2 * Nsignif * self.ndays)

            # Now compute the theoretical power for each harmonic to inject. We will
            # add this value to the current stack. Note that we are subtracting the
            # predicted amount of power due to the means of the power spectra.

            power -= Nsignif * self.ndays

            # if there are fewer significant harmonics than there are harmonics that fit
            # then use Nsignif
            # otherwise only take harmonics that fit before the Nyquist cutoff frequency
            if Nsignif < n_harm:
                n_harm = Nsignif

            scaled_fft = prof_fft[:n_harm] * np.sqrt(power / maxpower)
            phases = np.angle(prof_fft)

            return scaled_fft, phases

    def flux_to_power(self):
        """
        This function takes a flux in mJy and converts it to a power.
        NOTES: PULSE PROFILE MUST BE NOISELESS AND SCALED TO 1
        """

        Npol = 2
        delta_f = 200e6  # need more precise way of grabbing this but right now this is not stored.
        tau = 2 * self.pspec.shape[1] * TSAMP
        Nbin = len(self.phase_prof)

        RMS = np.sqrt(1 / Nbin)
        signal = (
            self.flux
            * RMS
            * np.sqrt(Npol * delta_f * tau / Nbin)
            * GAIN
            / (TSYS + self.Tsky)
            / BETA
        )
        prof = self.phase_prof
        prof *= signal / np.mean(prof)
        prof_fft = rfft(prof)[1:] 
        phases = np.angle(prof_fft)
        prof_fft *= np.sqrt(self.ndays)

        norm_pows = np.abs(prof_fft) ** 2.0
        Nsignif = int(((norm_pows / norm_pows.max()) > 0.01).sum())
        prof_fft = prof_fft[:Nsignif]

        return prof_fft, phases

    def time_windowing(self, prof_fft):
        # apply Van der Klis Eq 2.19 for time-bin windowing effect
        harmonic_freqs = np.arange(1, len(prof_fft) + 1) * self.f
        B = np.sinc(harmonic_freqs * TSAMP)
        prof_fft *= B

        return prof_fft

    def disperse(self, prof_fft, kernels=kernels):
        """
        This function disperses an input pulse profile over a range of -2*deltaDM to
        2*deltaDM according to the algorithm specified above.

        A more detailed walk-through of the algorithm can be found in reyniersquillace/RadioTime/Kernel_Dedispersion.

        Inputs:
        -------
                prof_fft (arr) : FFT array to disperse, not including the zeroth harmonic
                kernels (NpzFile)  : NpzFile containing the smeared impulse function kernels and an
                                    1D array containing the labels of kernels in units of DM/deltaDM
        Returns:
        --------
                dispersed_prof_fft (arr): a 2D array of size (len(DM_labels), len(prof)) containing the
                                          dispersed profile values
                target_dm_idx (ndarray) : dm bins of the injection
        """

        # i is our index referring to the DM_labels in the target power spectrum
        # find the starting index, where the DM scale is -2

        i_min = np.argmin(np.abs((self.true_dm - 2 * self.deltaDM) - self.trial_dms))
        i0 = np.argmin(np.abs(self.true_dm - self.trial_dms))
        # find the stopping index, where the DM scale is +2
        i_max = np.argmin(np.abs((self.true_dm + 2 * self.deltaDM) - self.trial_dms))

        # reminder; we are inclusive of i_max because that's the last index into which we want to inject
        target_dm_idx = np.arange(i_min, i_max + 1)
        dms = self.trial_dms[target_dm_idx]
        dispersed_prof_fft = np.zeros((len(dms), len(prof_fft)), dtype="complex_")

        # load the dispersion kernels and multiply our pulse profile by them
        for i in range(len(dms)):
            key = np.argmin(
                np.abs(
                    np.abs((dms[i] - self.true_dm) / self.deltaDM) - kernels["scaling"]
                )
            )
            dispersed_prof_fft[i] = prof_fft * kernels[str(key)][1 : len(prof_fft) + 1]

        return dispersed_prof_fft, target_dm_idx

    def scalloping(self, prof_fft, df, N=4, f_to_use = None):
        """
        This function calculates the array of frequency-domain harmonics for a given
        pulse profile.

        Inputs:
        _______
                prof_fft (ndarray): FFT of pulse profile, not including zeroth harmonic, with length n_harm
                df (float)        : frequency bin width in target spectrum
                N (int)           : number of bins over which to sinc-interpolate the harmonic
        Returns:
        ________
                bins (ndarray) : frequency bins of the injection
                harmonics (ndarray) : Fourier-transformed harmonics of the profile convolved with
                                        [cycles] number of Delta functions
        """
        f_to_use = self.f if f_to_use is None else f_to_use
        
        n_harm = len(prof_fft)
        # Because of the rapid drop-off of the sinc function, adding further interpolation bins gives a negligible increase
        # in power fidelity. Hence the default is 4.
        n_bins = len(self.pspec_obj.freq_labels)

        offsets = np.arange(-(N // 2) + 1, N // 2 + 1)

        bin_true = np.arange(1, n_harm + 1) * f_to_use / df
        bin_below = np.floor(bin_true + 1e-8).astype(int)
        all_bins = bin_below[:, None] + offsets[None, :]
        amplitude = prof_fft[:, None] * np.sinc(bin_true[:, None] - all_bins)
        all_powers = np.abs(amplitude) ** 2

        valid = (all_bins >= 1) & (all_bins < n_bins)
        bins, inverse = np.unique(all_bins[valid], return_inverse=True)
        harmonics = np.zeros(len(bins))
        np.add.at(harmonics, inverse, all_powers[valid])

        return bins, harmonics
    
    @cached_property
    def f_obs_per_day(self):
        """
        This function computes the observed spin frequency on each day and caches it.
        """
        chime = coord.EarthLocation.of_site('CHIME')
        psr = coord.SkyCoord(self.pspec_obj.ra, self.pspec_obj.dec, unit=u.deg, frame='icrs')

        topo_times = time.Time(self.pspec_obj.datetimes, scale='utc', location=chime)
        bary_mjds = (topo_times.tdb + topo_times.light_travel_time(psr)).mjd

        # power spectrum is already barycentred by the time we get to injections
        f_obs = spin_evolution_BT(np.atleast_1d(bary_mjds),
                                 self.f,
                                 self.orbit_params['A1'],
                                 self.orbit_params['PB'],
                                 self.orbit_params['T0'],
                                 self.orbit_params['e'],
                                 np.deg2rad(self.orbit_params['omega']))  # make sure omega is in deg

        return f_obs

    def add_slow_orbit(self, prof_fft, df, N=4):
        """
        This function injects a binary pulsar under the approximation that the frequency across a single
        observation is constant.
        """
        all_bins, all_harms = [], []

        for f_obs in self.f_obs_per_day:
            b, h = self.scalloping(prof_fft, df, N=N, f_to_use=f_obs)
            all_bins.append(np.ravel(b))
            all_harms.append(np.ravel(h) / self.ndays)

        all_bins = np.concatenate(all_bins).astype(np.int64)
        all_harms = np.concatenate(all_harms)

        bins, inv = np.unique(all_bins, return_inverse=True)
        harmonics = np.bincount(inv, weights=all_harms, minlength=len(bins))

        return bins, harmonics

    def get_rednoise_normalisation(self, inj_bins, inj_dms):
        """
        This function retrieves the rednoise information from the power spectrum and
        scales the injections by the median power at each frequency location.

        Inputs:
        -------
            inj_bins (arr): the frequency bins at which the injections occur
            inj_dms (arr) : the dm bins at which the injections occur

        Returns:
        --------
            normalizer (arr): the scaling factor for each injection bin
        """
        rn_scales = self.pspec_obj.rn_scales
        rn_medians = self.pspec_obj.rn_medians
        harmonic_sum = np.zeros((len(inj_dms), len(inj_bins)))

        for day in range(self.pspec_obj.num_days):
            day_medians = (
                rn_medians[day] / np.nanmin(rn_medians[day,:,5:], axis=1)[:, np.newaxis]
            )
            day_scales = rn_scales[day]

            scale_sum = np.zeros(len(day_scales) + 1)
            scale_sum[1:] = np.cumsum(day_scales)
            scale_sum[0] = 0
            mid_bins = ((scale_sum[1:] + scale_sum[:-1]) / 2).astype("int")
            for i, inj_dm in enumerate(inj_dms):
                rn_interpolated = np.interp(inj_bins, mid_bins, day_medians[inj_dm])
                harmonic_sum[i] += 1/rn_interpolated
                
        nan_mask = np.isnan(harmonic_sum)
        harmonic_sum[nan_mask] = 0.
        # take mean across days
        harmonic_sum /= self.pspec_obj.num_days

        return harmonic_sum

    def predict_sigma(self, harms, bins, dm_indices, used_nharm, add_expected_mean):
        """
        This function predicts the sigma of an injection and scales it to a specific
        value if wanted.

        Returns:
        ________
                harms (ndarray) : (Potentially rescaled) Fourier-transformed harmonics
                best_nharm (int) : number of summed harmonics giving the highest sigma
                best_sigma (float) : highest sigma
                rescale_factor (float) : factor applied to harms
        """
        freqs = self.pspec_obj.freq_labels
        df = freqs[1] - freqs[0]
        n_bins = len(freqs)

        true_dm_injection_index = self.true_dm_trial - dm_indices[0]
        bin_power = dict(zip(bins.tolist(), harms[true_dm_injection_index].tolist()))

        allowed_harmonics = np.array([1, 2, 4, 8, 16, 32])
        used_search_harmonics = allowed_harmonics[allowed_harmonics * self.f <= freqs[-1]]

        all_summed_powers = []
        all_summed_powers_no_bg = []
        all_nsums = []
        all_nharms = []
        for search_harmonic in used_search_harmonics:
            top_bin_below = int(np.floor(search_harmonic * self.f / df + 1e-8))
            for top_bin in top_bin_below + np.array([-1, 0, 1, 2]):
                if top_bin < 1 or top_bin >= n_bins:
                    continue
                bins_in_sum = np.round(
                    top_bin * np.arange(1, search_harmonic + 1) / search_harmonic
                ).astype(int)
                summed_power = sum(bin_power.get(b, 0.0) for b in bins_in_sum)
                n_not_injected = sum(b not in bin_power for b in bins_in_sum)
                nsum = search_harmonic * self.ndays

                all_summed_powers_no_bg.append(summed_power)
                if add_expected_mean:
                    summed_power += nsum
                else:
                    summed_power += n_not_injected * self.ndays
                all_summed_powers.append(summed_power)
                all_nsums.append(nsum)
                all_nharms.append(search_harmonic)

        if len(all_summed_powers) == 0:
            return harms, 0, np.nan, 1

        all_summed_powers = np.array(all_summed_powers)
        all_summed_powers_no_bg = np.array(all_summed_powers_no_bg)
        all_nsums = np.array(all_nsums)
        all_nharms = np.array(all_nharms)
        possible_sigmas = sigma_sum_powers(all_summed_powers, all_nsums)
        if np.all(np.isnan(possible_sigmas)):
            return harms, 0, np.nan, 1
        best_sigma_trial = np.nanargmax(possible_sigmas)
        best_nharm = all_nharms[best_sigma_trial]
        best_sigma = possible_sigmas[best_sigma_trial]
        if self.rescale_to_expected_sigma and add_expected_mean:
            expected_power = (
                x_to_chi2(self.sigma, self.ndays * best_nharm * 2)
                - self.ndays * best_nharm
            )
            rescale_factor = expected_power / all_summed_powers_no_bg[best_sigma_trial]
            if np.isfinite(rescale_factor):
                harms *= rescale_factor
            best_sigma = self.sigma
        else:
            rescale_factor = 1
        return harms, best_nharm, best_sigma, rescale_factor

    def injection(self):
        """
        This function creates the fake power spectrum and then interpolates it onto the
        range of the real power spectrum.

        Returns:
        _______
                output_dict (dict): Dictionary containing the fields:
                    injected_powers (arr): 2D power grid of form (trial DM, frequency)
                    freq_indices (arr) : 1D array of bin indices at which the pulse was injected
                    dm_indices (arr): 1D array of the injected dm indices
                    predicted_nharm (int): nharm at which the injection should be detected,
                                            excluding the influence of the power spectrum.
                    predicted_sigma (float): sigma at which the injection should be detected,
                                            excluding the influence of the power spectrum.
                    predicted_nharm (int): nharm at which the injection should be detected,
                                            including the influence of the power spectrum.
                    predicted_sigma (float): sigma at which the injection should be detected,
                                           including the influence of the power spectrum.
                    injected_nharm (int): Nuber of harmonics which have been injected.
        """

        # pull frequency bins from target power spectrum
        freqs = self.pspec_obj.freq_labels
        f_nyquist = freqs[-1]
        N = 2 * len(freqs)
        tau = TSAMP * N
        df = 1 / tau

        n_harm = int(np.floor(f_nyquist / self.f))

        if 32 < n_harm:
            n_harm = 32

        if self.use_sigma:
            scaled_prof_fft, phases = self.sigma_to_power(n_harm, df)
            log.info(
                f"Injecting at f = {self.f:.2f} Hz, DM = {self.true_dm:.2f} pc / cm^3, and sigma = {self.sigma}."
            )
        else:
            scaled_prof_fft, phases = self.flux_to_power()
            log.info(
                f"Injecting at f = {self.f:.2f} Hz, DM = {self.true_dm:.2f} pc / cm^3, and S = {self.flux:.2f} mJy."
            )

        if len(scaled_prof_fft) > n_harm:
            scaled_prof_fft = scaled_prof_fft[:n_harm]
        else:
            n_harm = len(scaled_prof_fft)

        windowed_prof_fft = self.time_windowing(scaled_prof_fft)
        smeared_prof_fft = self.smear_fft(windowed_prof_fft)

        log.info(f"Injecting {n_harm} harmonics.")
        dispersed_prof_fft, dm_indices = self.disperse(smeared_prof_fft)

        # grab idx of true dm in full pspec
        true_dm_in_pspec = np.argmin(np.abs(self.true_dm - self.trial_dms))
        # grab idx of true dm in harms
        true_dm_in_harms = np.where(dm_indices == true_dm_in_pspec)[0][0]

        harms = []

        for i in range(len(dispersed_prof_fft)):
            
            if self.orbit_params is None:
                bins, harm = self.scalloping(dispersed_prof_fft[i], df)
            else:
                bins, harm = self.add_slow_orbit(dispersed_prof_fft[i], df)
            
            harms.append(harm)
            # note that harms are POWERS, not amplitudes

        harms = np.asarray(harms)
        harms *= self.get_rednoise_normalisation(
            bins,
            dm_indices,
        )

        # estimate sigma
        (
            harms,
            predicted_nharm,
            predicted_sigma,
            rescale_factor,
        ) = self.predict_sigma(harms, bins, dm_indices, n_harm, True)

        if self.use_rfi_information:
            # Maybe want to enable buffering this value for faster multiple injection
            bin_fractions = self.pspec_obj.get_bin_weights_fraction()
            harms *= bin_fractions[bins]
        injected_indices = np.ix_(dm_indices, bins)
        _, detection_nharm, detection_sigma, _ = self.predict_sigma(
            harms + self.pspec[injected_indices],
            bins,
            dm_indices,
            n_harm,
            False,
        )

        log.info(
            f"Expected detection at {detection_sigma:.2f} sigma with"
            f" {detection_nharm} harmonics."
        )
        log.info(
            "Without spectra effects detection would be at"
            f" {predicted_sigma:.2f} sigma with {predicted_nharm} harmonics."
        )
        if self.rescale_to_expected_sigma:
            log.info(
                f"Rescaling injection so that it should be detected at {self.sigma}."
            )
        # prediction_ denotes that this injection would appear at those values without any
        #    effects from the power spectra values
        # detection_ includes the power spectra value for a more accurate prediction
        output_dict = {
            "injected_powers": harms,
            "freq_indices": bins,
            "dm_indices": dm_indices,
            "predicted_nharm": predicted_nharm,
            "predicted_sigma": predicted_sigma,
            "detection_nharm": detection_nharm,
            "detection_sigma": detection_sigma,
            "injected_nharm": n_harm,
            "FWHM": self.W * self.f,  # in phase,
            "TPA_idx": self.TPA_idx,
            "orbit_params": self.orbit_params,
        }

        return output_dict


def main(
    pspec,
    full_harm_bins,
    injection_dict="random",
    remove_spectra=False,
    scale_injections=False,
    only_predict=False,
    orbit_file=None,
):
    """
    This function runs the injection.

    Inputs:
    ______
            injection_profile (str or dict): either a string specifying the key that references the
                                              profile in the dictionary defaults, or a dict with
                                              custom injection profile keys
                                              (profile, sigma, frequency, DM)
            remove_spectra (bool)           : Whether to remove the spectra. Replaced by static value
            scale_injections (bool)         : Whether to scale the injection so that the
                                            detected sigma should be
                                            the same as the input sigma. Default: False
            only_predict (bool)             : Only predict the inection without changing the spectrum.
            orbit_file (str)                : path to a json file containing the 5 Keplerian orbit parameters
    Returns:
    --------
            injection_profiles (list(dict)) : List containing dict describing the injection.
    """
    if injection_dict == "random":
        injection_dict = generate_injection(pspec)

    if remove_spectra:
        log.info("Replacing spectra with expected mean value.")
        pspec.power_spectra[:] = pspec.num_days
        pspec.bad_freq_indices = [[]]
    
    if orbit_file is not None:

        log.info('Injecting a binary orbit.')
        with open(orbit_file, 'r', encoding='utf-8') as file:
            orbit_params = json.load(file)

    else:
        orbit_params = None
            
    # If the power is 0 nothing should be injected
    # Here I just check the zero bins in DM0 at the start and set them all to 0 at the end
    # There are probably easier ways to do this
    zero_bins = pspec.power_spectra[0, :] == 0

    injection_output_dict = Injection(
        pspec, full_harm_bins, **injection_dict, scale_injections=scale_injections, 
        orbit_params = orbit_params,
    ).injection()
    if len(injection_output_dict["injected_powers"]) == 0:
        log.info("Pulsar too weak.")

    injection_dict["dms"] = injection_output_dict["dm_indices"]
    injection_dict["bins"] = injection_output_dict["freq_indices"]
    injection_dict["predicted_nharm"] = injection_output_dict["predicted_nharm"]
    injection_dict["predicted_sigma"] = injection_output_dict["predicted_sigma"]
    injection_dict["detection_nharm"] = injection_output_dict["detection_nharm"]
    injection_dict["detection_sigma"] = injection_output_dict["detection_sigma"]
    injection_dict["injected_nharm"] = injection_output_dict["injected_nharm"]
    injection_dict["FWHM"] = injection_output_dict["FWHM"]
    injection_dict["TPA_idx"] = injection_output_dict["TPA_idx"]
    injection_dict["injected_powers"] = injection_output_dict["injected_powers"]
    injection_dict["orbit_params"] = injection_output_dict["orbit_params"]

    if isinstance(injection_dict["profile"], (np.ndarray, list)):
        injection_dict["profile"] = "custom_profile"

    if not only_predict:
        # Just using pspec.power_spectra[dms_temp,:][:, bins_temp] will return the slice but
        # not change the object
        injected_indices = np.ix_(
            injection_output_dict["dm_indices"],
            injection_output_dict["freq_indices"],
        )

        pspec.power_spectra[injected_indices] += injection_output_dict[
            "injected_powers"
        ].astype(pspec.power_spectra.dtype)

    pspec.power_spectra[:, zero_bins] = 0

    return injection_dict
