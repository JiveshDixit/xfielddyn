# xFieldDyn
# Author: Jivesh Dixit
"""
Space-time spectral analysis.

The centrepiece is ``wheeler_kiladis``, the zonal-wavenumber / frequency spectrum
of Wheeler and Kiladis (1999). This is the diagnostic that decides whether a
forecast model is actually reproducing eastward-propagating intraseasonal
convection or merely producing red noise with the right variance: a model can
score well on ACC and still put all of its intraseasonal power in the wrong
quadrant of the spectrum.
"""

import jax.numpy as jnp
import numpy as np

# Physical constants
_OMEGA = 7.292e-5          # Earth's rotation rate, s^-1
_A = 6.371e6               # Earth's radius, m
_BETA = 2.0 * _OMEGA / _A  # equatorial beta, m^-1 s^-1
_G = 9.81
_SEC_PER_DAY = 86400.0


# ---------------------------------------------------------------------------
# Symmetric / antisymmetric decomposition
# ---------------------------------------------------------------------------

def split_symmetric(X, lat, lat_axis=1):
    """
    Split a field into components symmetric and antisymmetric about the equator.

    Equatorial wave theory predicts which meridional structure each wave type
    has -- Kelvin and equatorial Rossby waves are symmetric in the mass field,
    mixed Rossby-gravity waves antisymmetric -- so the two spectra isolate
    different wave families and are always plotted separately.

    The latitude grid must be symmetric about the equator (every latitude has
    its mirror); otherwise the split pairs the wrong rows and a ``ValueError``
    is raised.
    """
    X = np.asarray(X)
    lat = np.asarray(lat, dtype=float)
    if not np.allclose(np.sort(lat), -np.sort(lat)[::-1], atol=1e-3):
        raise ValueError("split_symmetric needs a latitude grid symmetric about the "
                         "equator (each latitude paired with its negative).")
    flip = np.argsort(-lat)                    # north -> south
    Xs = np.take(X, flip, axis=lat_axis)
    Xrev = np.flip(Xs, axis=lat_axis)
    sym = 0.5 * (Xs + Xrev)
    asym = 0.5 * (Xs - Xrev)
    return sym, asym


# ---------------------------------------------------------------------------
# Wheeler-Kiladis spectrum
# ---------------------------------------------------------------------------

def _taper(n, frac=0.1):
    """Split-cosine-bell taper over the first and last `frac` of each segment."""
    m = max(1, int(frac * n))
    w = np.ones(n)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(m) / m))
    w[:m] = ramp
    w[-m:] = ramp[::-1]
    return w


def _detrend_linear(seg):
    """Remove a least-squares line along axis 0 at every point of the segment."""
    n = seg.shape[0]
    t = np.arange(n, dtype=float) - (n - 1) / 2.0
    flat = seg.reshape(n, -1)
    mean = flat.mean(axis=0)
    slope = (t @ (flat - mean)) / (t @ t)
    return (flat - mean - np.outer(t, slope)).reshape(seg.shape)


def _segment_power(X, segment_length, overlap, taper_frac):
    """
    Space-time power for one (time, lat, lon) field, averaged over segments and latitude.

    Each segment has its linear trend removed and is tapered (as NCL's
    ``wkSpaceTime`` does) before transforming.

    Sign convention: forward FFT in longitude, *inverse* FFT in time. With this
    pairing a disturbance going as cos(kx - wt) with k, w > 0 -- i.e. eastward --
    lands at positive wavenumber and positive frequency, which is the convention
    every published Wheeler-Kiladis diagram uses. Using a forward transform in
    both dimensions silently mirrors the diagram east-west.
    """
    n_time, n_lat, n_lon = X.shape
    step = segment_length - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than segment_length.")
    starts = np.arange(0, n_time - segment_length + 1, step)
    if starts.size == 0:
        raise ValueError(
            f"Record of {n_time} samples is shorter than one {segment_length}-sample segment.")

    taper = _taper(segment_length, taper_frac).reshape(-1, 1, 1)
    acc = np.zeros((segment_length, n_lon))

    for s in starts:
        seg = _detrend_linear(X[s:s + segment_length].astype(float)) * taper
        F = np.fft.fft(seg, axis=2) / n_lon          # -> zonal wavenumber
        F = np.fft.ifft(F, axis=0)                   # -> frequency (see docstring)
        acc += (np.abs(F) ** 2).mean(axis=1)         # average over latitude

    power = acc / starts.size
    power = np.fft.fftshift(power, axes=(0, 1))

    freq = np.fft.fftshift(np.fft.fftfreq(segment_length))
    wavenumber = np.fft.fftshift(np.fft.fftfreq(n_lon) * n_lon)
    return power, freq, wavenumber, starts.size


def _smooth_121(a, axis, passes):
    """
    Repeated 1-2-1 smoothing. End points get weights (3, 1)/4, i.e. the edge
    value is held, which is the end treatment of NCL's ``wk_smooth121``.
    """
    out = np.asarray(a, dtype=np.float64).copy()
    if out.shape[axis] < 2:
        return out
    for _ in range(int(passes)):
        pad = np.take(out, [0], axis=axis), np.take(out, [-1], axis=axis)
        ext = np.concatenate([pad[0], out, pad[1]], axis=axis)
        lo = np.take(ext, np.arange(0, out.shape[axis]), axis=axis)
        mid = np.take(ext, np.arange(1, out.shape[axis] + 1), axis=axis)
        hi = np.take(ext, np.arange(2, out.shape[axis] + 2), axis=axis)
        out = 0.25 * lo + 0.5 * mid + 0.25 * hi
    return out


def background_spectrum(power_sym, power_asym, freq, wavenumber,
                        samples_per_day=1.0, wavenumber_limit=27,
                        frequency_passes=10, frequency_limit_cpd=0.8):
    """
    Smooth red background against which the raw spectrum is normalised,
    following Wheeler and Kiladis (1999) as implemented in NCL's ``wkSpaceTime``.

    The background is the mean of the symmetric and antisymmetric power,
    computed on positive frequencies only and then:

    1. smoothed along **wavenumber** (|k| <= ``wavenumber_limit``) with a
       frequency-dependent number of 1-2-1 passes: 5 below 0.1 cpd, 10 for
       0.1-0.2, 20 for 0.2-0.3 and 40 above 0.3 cpd;
    2. smoothed along **frequency** with ``frequency_passes`` 1-2-1 passes, for
       each of those wavenumbers, over the positive frequencies up to
       ``frequency_limit_cpd``.

    Wavenumbers beyond the limit are left unsmoothed, as in NCL. The
    negative-frequency half is filled by the symmetry of a real field's
    spectrum, P(-f, -k) = P(f, k); the zero-frequency row and any row without a
    mirror image are NaN.

    Parameters
    ----------
    freq : array
        Frequencies in cycles per *sample* (as returned by ``wheeler_kiladis``).
    samples_per_day : float
        Converts ``freq`` to cycles per day for the smoothing schedule (1 for
        daily data, 8 for 3-hourly).
    """
    bg = 0.5 * (np.asarray(power_sym, dtype=float) + np.asarray(power_asym, dtype=float))
    freq = np.asarray(freq, dtype=float)
    wn = np.asarray(wavenumber, dtype=float)
    out = np.full_like(bg, np.nan)

    pos = np.where(freq > 0)[0]
    kcols = np.where(np.abs(wn) <= wavenumber_limit)[0]
    half = bg[pos].copy()                                  # (n_pos, n_wn)
    f_cpd = freq[pos] * samples_per_day

    # 1. frequency-dependent passes along wavenumber
    schedule = ((0.0, 0.1, 5), (0.1, 0.2, 10), (0.2, 0.3, 20), (0.3, np.inf, 40))
    for r, f in enumerate(f_cpd):
        passes = next(p for lo, hi, p in schedule if lo <= f < hi)
        half[r, kcols] = _smooth_121(half[r, kcols], axis=0, passes=passes)

    # 2. fixed passes along frequency, up to the frequency limit
    rows = np.where(f_cpd <= frequency_limit_cpd)[0]
    if rows.size:
        last = rows.max() + 1
        half[:last][:, kcols] = _smooth_121(half[:last][:, kcols], axis=0,
                                            passes=frequency_passes)
    out[pos] = half

    # 3. negative frequencies by symmetry
    f_index = {round(f, 12): i for i, f in enumerate(freq)}
    k_index = {round(k, 9): j for j, k in enumerate(wn)}
    for i in np.where(freq < 0)[0]:
        ip = f_index.get(round(-freq[i], 12))
        if ip is None:
            continue
        for j, k in enumerate(wn):
            jm = k_index.get(round(-k, 9))
            if jm is not None:
                out[i, j] = out[ip, jm]
    return out


def wheeler_kiladis(X, lat, segment_length=96, overlap=65, taper_fraction=0.1,
                    lat_axis=1, split=True, samples_per_day=1.0):
    """
    Zonal wavenumber-frequency spectrum after Wheeler and Kiladis (1999).

    Parameters
    ----------
    X : array (time, lat, lon)
        Anomalies with the seasonal cycle already removed (see
        ``preprocessing.Detrender(method='harmonic')``). Each segment is further
        linearly detrended and tapered here.
    lat : array
        Latitudes, used for the symmetric/antisymmetric split (must be symmetric
        about the equator).
    segment_length, overlap : int
        In samples. Defaults follow the original paper for daily data: 96-day
        segments overlapping by 65 days.
    samples_per_day : float
        Needed only to place the background-smoothing schedule (quoted in cpd).

    Returns
    -------
    dict with 'power_sym', 'power_asym', 'background', 'ratio_sym', 'ratio_asym',
    'frequency' (cycles per sample) and 'wavenumber' (positive = eastward).
    Plot the positive-frequency half.

    The MJO signature is a broad peak in ``ratio_sym`` at eastward wavenumbers
    1-3 and frequencies near 0.02 cycles/day (roughly 30-60 days), sitting clearly
    off the Kelvin dispersion line because it propagates far too slowly to be a
    dry Kelvin wave.
    """
    X = np.asarray(X)
    if X.ndim != 3:
        raise ValueError("X must be (time, lat, lon).")
    if lat_axis != 1:
        X = np.moveaxis(X, lat_axis, 1)

    if split:
        sym, asym = split_symmetric(X, lat, lat_axis=1)
    else:
        sym, asym = X, X

    p_sym, freq, wn, n_seg = _segment_power(sym, segment_length, overlap, taper_fraction)
    p_asym, _, _, _ = _segment_power(asym, segment_length, overlap, taper_fraction)
    bg = background_spectrum(p_sym, p_asym, freq, wn, samples_per_day=samples_per_day)

    with np.errstate(invalid='ignore', divide='ignore'):
        return {
            "power_sym": p_sym,
            "power_asym": p_asym,
            "background": bg,
            "ratio_sym": p_sym / bg,
            "ratio_asym": p_asym / bg,
            "frequency": freq,
            "wavenumber": wn,
            "n_segments": n_seg,
        }


# ---------------------------------------------------------------------------
# Equatorial wave dispersion curves
# ---------------------------------------------------------------------------

def dispersion_curves(equivalent_depths=(12.0, 25.0, 50.0), wavenumbers=None,
                      wave_types=('kelvin', 'er', 'mrg', 'ig0', 'ig1')):
    """
    Matsuno shallow-water dispersion curves for overplotting on a WK diagram.

    Returns ``{wave_type: {h: (wavenumber, frequency_cpd)}}`` with frequency in
    cycles per day and zonal wavenumber dimensionless (positive eastward).
    Each curve is defined only on the side of k = 0 where that wave exists, with
    NaN elsewhere: Kelvin k >= 0; equatorial Rossby and mixed Rossby-gravity
    k <= 0; n = 0 eastward inertio-gravity k >= 0; n = 1 inertio-gravity both.

    In nondimensional units the n = 0 branch is the positive root
    w = k/2 + sqrt(k^2/4 + 1): the MRG wave for k < 0 and the EIG wave for k > 0.
    The n = 1 Rossby and inertio-gravity curves use the usual low- and
    high-frequency approximations, w = -k / (k^2 + 3) and w = sqrt(k^2 + 3).

    Equivalent depths of 12, 25 and 50 m bracket the observed convectively
    coupled waves. Power lying on a curve is a convectively coupled equatorial
    wave, and power lying well off every curve at low eastward wavenumber is the
    MJO.
    """
    if wavenumbers is None:
        wavenumbers = np.arange(-15, 16, dtype=float)
    s = np.asarray(wavenumbers, dtype=float)
    out = {}

    for wt in wave_types:
        out[wt] = {}
        for h in equivalent_depths:
            c = np.sqrt(_G * h)                        # gravity wave speed, m/s
            k = s / _A                                 # rad/m
            kstar = k * np.sqrt(c / _BETA)             # nondimensional
            scale = np.sqrt(_BETA * c)                 # rad/s per nondimensional unit
            n0 = 0.5 * kstar + np.sqrt(0.25 * kstar ** 2 + 1.0)

            if wt == 'kelvin':
                om = np.where(s >= 0, kstar, np.nan)
            elif wt == 'er':                           # n = 1 equatorial Rossby
                om = np.where(s <= 0, -kstar / (kstar ** 2 + 3.0), np.nan)
            elif wt == 'mrg':                          # n = 0, westward branch
                om = np.where(s <= 0, n0, np.nan)
            elif wt == 'ig0':                          # n = 0, eastward branch
                om = np.where(s >= 0, n0, np.nan)
            elif wt == 'ig1':                          # n = 1 inertio-gravity
                om = np.sqrt(kstar ** 2 + 3.0)
            else:
                raise ValueError(f"Unknown wave type {wt!r}")

            freq_cpd = om * scale / (2.0 * np.pi) * _SEC_PER_DAY
            out[wt][h] = (s, freq_cpd)

    return out


# ---------------------------------------------------------------------------
# Univariate and bivariate spectra
# ---------------------------------------------------------------------------

def _welch_setup(n, segment_length, overlap_fraction):
    segment_length = int(segment_length or max(8, n // 8 * 2))
    if segment_length > n:
        segment_length = n
    step = max(1, int(segment_length * (1.0 - overlap_fraction)))
    starts = np.arange(0, n - segment_length + 1, step)
    return segment_length, step, starts


def welch_dof(segment_length, step, n_segments, taper_fraction=0.1):
    """
    Equivalent degrees of freedom of a Welch (WOSA) spectral estimate.

    Percival and Walden (1993, eq. 292b): with taper h normalised to unit energy,

        nu = 2 N_B / (1 + 2 sum_{m=1}^{N_B-1} (1 - m/N_B) |sum_t h_t h_{t+mS}|^2)

    which reduces to 2 N_B for non-overlapping segments and accounts for the
    correlation between overlapping ones.
    """
    h = _taper(segment_length, taper_fraction)
    h = h / np.sqrt(np.sum(h ** 2))
    corr = 0.0
    for m in range(1, int(n_segments)):
        lag = m * step
        if lag >= segment_length:
            break
        corr += (1.0 - m / n_segments) * np.sum(h[:segment_length - lag] * h[lag:]) ** 2
    return float(2.0 * n_segments / (1.0 + 2.0 * corr))


def power_spectrum(x, segment_length=None, overlap_fraction=0.5, taper_fraction=0.1,
                   sample_spacing=1.0, return_dof=False):
    """
    Segment-averaged (Welch) power spectrum of a 1-D series.

    Normalised so that, for white noise of variance s^2, the expected value is
    s^2 at every frequency (the scale ``red_noise_spectrum`` uses). With
    ``return_dof=True`` also returns the equivalent degrees of freedom
    (``welch_dof``) to pass to ``red_noise_spectrum``.
    """
    x = np.asarray(x, dtype=float)
    segment_length, step, starts = _welch_setup(x.size, segment_length, overlap_fraction)

    taper = _taper(segment_length, taper_fraction)
    norm = (taper ** 2).sum()
    acc = np.zeros(segment_length // 2 + 1)
    for s in starts:
        seg = x[s:s + segment_length]
        seg = (seg - seg.mean()) * taper
        acc += np.abs(np.fft.rfft(seg)) ** 2 / norm

    psd = acc / starts.size
    freq = np.fft.rfftfreq(segment_length, d=sample_spacing)
    if return_dof:
        return freq, psd, welch_dof(segment_length, step, starts.size, taper_fraction)
    return freq, psd


def red_noise_spectrum(x, freq, confidence=0.95, dof=None, sample_spacing=1.0):
    """
    Theoretical AR(1) null spectrum and its upper confidence bound.

    Geophysical time series are red, so a peak has to be tested against a red
    background rather than against white noise -- otherwise every low-frequency
    wiggle looks significant. The AR(1) coefficient is estimated from the lag-1
    autocorrelation of the series itself.

    Parameters
    ----------
    freq : array
        Frequencies in the units returned by ``power_spectrum`` with the same
        ``sample_spacing`` (cycles per unit time).
    dof : float, optional
        Degrees of freedom of the spectral estimate being tested. Take it from
        ``power_spectrum(..., return_dof=True)``. The default of 2 is correct
        only for a single raw periodogram and makes the bound far too high for a
        segment-averaged spectrum.
    sample_spacing : float
        Time between samples, matching ``power_spectrum``.
    """
    from scipy import stats

    x = np.asarray(x, dtype=float)
    xa = x - x.mean()
    r1 = float(np.corrcoef(xa[:-1], xa[1:])[0, 1])
    var = float(xa.var())

    f = np.asarray(freq) * float(sample_spacing)          # cycles per sample
    denom = 1.0 - 2.0 * r1 * np.cos(2.0 * np.pi * f) + r1 ** 2
    null = var * (1.0 - r1 ** 2) / denom

    dof = 2.0 if dof is None else float(dof)
    upper = null * stats.chi2.ppf(confidence, dof) / dof
    return null, upper, r1


def cross_spectrum(x, y, segment_length=None, overlap_fraction=0.5, taper_fraction=0.1,
                   sample_spacing=1.0, confidence=0.95):
    """
    Welch cross-spectrum, squared coherence and phase of two series.

    Uses the same segmentation, taper and normalisation as ``power_spectrum``.

    Returns
    -------
    dict with
        'frequency'
        'pxx', 'pyy'          -- auto-spectra
        'pxy'                 -- complex cross-spectrum, mean of conj(X) * Y
        'coherence'           -- squared coherence |pxy|^2 / (pxx pyy), in [0, 1]
        'phase'               -- angle(pxy) in radians. Negative phase at
                                 frequency f means y lags x; for a pure delay d,
                                 phase = -2 pi f d.
        'dof'                 -- equivalent degrees of freedom (``welch_dof``)
        'coherence_threshold' -- squared coherence exceeded by chance with
                                 probability 1 - confidence, using nu/2
                                 effective segments: 1 - (1-confidence)^(1/(nu/2-1))
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D and the same length.")
    segment_length, step, starts = _welch_setup(x.size, segment_length, overlap_fraction)

    taper = _taper(segment_length, taper_fraction)
    norm = (taper ** 2).sum()
    nf = segment_length // 2 + 1
    pxx, pyy = np.zeros(nf), np.zeros(nf)
    pxy = np.zeros(nf, dtype=complex)
    for s in starts:
        X = np.fft.rfft((x[s:s + segment_length] - x[s:s + segment_length].mean()) * taper)
        Y = np.fft.rfft((y[s:s + segment_length] - y[s:s + segment_length].mean()) * taper)
        pxx += np.abs(X) ** 2 / norm
        pyy += np.abs(Y) ** 2 / norm
        pxy += np.conj(X) * Y / norm
    k = starts.size
    pxx, pyy, pxy = pxx / k, pyy / k, pxy / k

    with np.errstate(invalid='ignore', divide='ignore'):
        coh = np.abs(pxy) ** 2 / (pxx * pyy)
    dof = welch_dof(segment_length, step, k, taper_fraction)
    k_eff = dof / 2.0
    thr = 1.0 - (1.0 - confidence) ** (1.0 / (k_eff - 1.0)) if k_eff > 1 else np.nan
    return {
        "frequency": np.fft.rfftfreq(segment_length, d=sample_spacing),
        "pxx": pxx, "pyy": pyy, "pxy": pxy,
        "coherence": coh, "phase": np.angle(pxy),
        "dof": dof, "coherence_threshold": float(thr),
    }


__all__ = [
    "split_symmetric", "wheeler_kiladis", "background_spectrum",
    "dispersion_curves", "power_spectrum", "red_noise_spectrum",
    "welch_dof", "cross_spectrum",
]
