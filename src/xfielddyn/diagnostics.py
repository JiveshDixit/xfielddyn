# xFieldDyn
# Author: Jivesh Dixit
"""
Composed field diagnostics.

Everything here is a thin composition of pieces that already exist elsewhere in
the package -- area weighting, detrending, filtering. The value is in getting the
composition right, because the individual choices interact: the weighting
exponent depends on whether you are averaging or decomposing, the filter cutoff
has to be expressed in samples rather than days, and the climatology has to come
off before filtering rather than after.

These functions return labelled ``xarray`` objects and never plot. Plotting
depends on matplotlib and cartopy, which are not dependencies of this package.
"""

import warnings

import numpy as np

try:
    import xarray as xr
except ImportError:                                         # pragma: no cover
    xr = None

from .preprocessing import Detrender, cosine_latitude_weights

__all__ = ["hovmoller", "band_mean", "seasonal_anomaly", "filter_time"]


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def band_mean(da, dim="lat", bounds=(-5.0, 5.0), weighted=True):
    """
    Average a field over a latitude band with cos(phi) weighting.

    cos(phi) -- not sqrt(cos(phi)) -- is the correct weight for an area *mean*.
    The square root belongs in front of a decomposition, where the weight is
    applied to the field itself and then squared by the covariance. Using the
    wrong one here biases the mean toward whichever end of the band has more grid
    points.

    ``bounds`` is given as (south, north) and reordered automatically to match a
    descending latitude coordinate.
    """
    if xr is None:                                          # pragma: no cover
        raise ImportError("band_mean requires xarray.")

    lo, hi = sorted(bounds)
    coord = da[dim]
    sel = slice(lo, hi) if float(coord[0]) < float(coord[-1]) else slice(hi, lo)
    band = da.sel({dim: sel})

    if band.sizes[dim] == 0:
        raise ValueError(
            f"No {dim} points in [{lo}, {hi}]; the coordinate runs "
            f"{float(coord[0])} to {float(coord[-1])}.")

    if not weighted:
        return band.mean(dim)

    w = xr.DataArray(cosine_latitude_weights(band[dim].values, power=1.0),
                     dims=[dim], coords={dim: band[dim]})
    return band.weighted(w).mean(dim)


def seasonal_anomaly(da, period=365.25, n_harmonics=3, detrend=True, time_dim="time"):
    """
    Remove the climatological cycle by harmonic regression, optionally with a
    linear trend.

    Harmonic regression rather than a day-of-year groupby: it handles leap days
    and records that do not end on a year boundary, neither of which a groupby
    manages gracefully on a multi-decade daily series. Fitting the trend in the
    same least-squares solve matters too -- doing it sequentially lets an
    incomplete final year alias part of the seasonal cycle into the trend.

    ``period`` is in **samples**: 365.25 for daily data, 12 for monthly.

    NaNs are preserved. Grid points that are missing for part of the record are
    fitted on their finite values only (``Detrender`` handles the masking), and
    a point with fewer finite values than regression coefficients is NaN
    throughout.

    When the time coordinate is datetime-like (or numeric), each sample is
    placed at its true position on the time axis (``wrappers.TimeAxis``), so a
    record with missing dates keeps the right phase of the cycle.
    """
    if xr is None:                                          # pragma: no cover
        raise ImportError("seasonal_anomaly requires xarray.")

    da_t = da.transpose(time_dim, ...)
    values = np.asarray(da_t.values, dtype=float)

    steps = None
    if time_dim in da_t.coords and da_t.sizes[time_dim] > 1:
        try:
            from .wrappers.xarray_utils import TimeAxis
            tvals = np.asarray(da_t[time_dim].values)
            steps = TimeAxis().fit(tvals).steps(tvals)
        except (ValueError, TypeError):
            steps = None

    det = Detrender(method="harmonic", period=period, n_harmonics=n_harmonics,
                    include_trend=detrend)
    anom = np.asarray(det.fit_transform(values, time_steps=steps))

    out = xr.DataArray(anom, coords=da.transpose(time_dim, ...).coords,
                       dims=da.transpose(time_dim, ...).dims,
                       name=(da.name or "anomaly"))
    out.attrs.update(da.attrs)
    out.attrs["climatology_removed"] = (
        f"mean + {n_harmonics} harmonics of period {period}"
        + (" + linear trend" if detrend else ""))
    return out


def filter_time(da, kind="gaussian", periods=None, sigma=None, btype="low",
                n_weights=None, order=4, edge="reflect", time_dim="time",
                sample_spacing=None, fill_gaps=False):
    """
    Band-limit along the time axis.

    Parameters
    ----------
    kind : {'gaussian', 'lanczos', 'butterworth', 'running', None}
    periods : float or (float, float)
        Cutoff in the **same units as the time coordinate** -- days for daily
        data. Converted to samples internally using the median timestep, so a
        record with an irregular calendar still gets the band you asked for.
    sigma : float
        Gaussian width, also in coordinate units.
    btype : {'low', 'high', 'band'}

    fill_gaps : bool
        Missing values. By default NaNs are passed to the FIR filters, which
        propagate them: every output whose window touches a gap is NaN, the
        honest result (a single missing day costs ``n_weights - 1`` filtered
        days). With ``fill_gaps=True`` interior gaps are linearly interpolated
        before filtering and the original NaNs are restored afterwards. The
        Butterworth filter cannot run across a NaN at all, so for it gaps are
        always interpolated (with a warning). Grid points missing throughout
        stay NaN.

    Returns the filtered field with the same coordinates.
    """
    if xr is None:                                          # pragma: no cover
        raise ImportError("filter_time requires xarray.")
    if kind is None:
        return da

    from .filters import (LanczosFilter, GaussianFilter, ButterworthFilter,
                          RunningMeanFilter)

    da_t = da.transpose(time_dim, ...)
    n_time = da_t.sizes[time_dim]

    if sample_spacing is not None:
        dt = float(sample_spacing)
    else:
        coord = da_t[time_dim].values
        if np.issubdtype(coord.dtype, np.datetime64):
            dt = float(np.median(np.diff(coord)) / np.timedelta64(1, "D"))
        else:
            dt = float(np.median(np.diff(coord))) if n_time > 1 else 1.0

    def to_samples(p):
        return None if p is None else float(p) / dt

    if periods is None:
        lo_s = hi_s = None
    elif np.ndim(periods) == 0:
        lo_s, hi_s = to_samples(periods), None
    else:
        a, b = sorted(np.atleast_1d(periods))
        lo_s, hi_s = to_samples(a), to_samples(b)

    values = np.asarray(da_t.values, dtype=float)
    missing = ~np.isfinite(values)
    if missing.any() and (fill_gaps or kind == "butterworth"):
        if kind == "butterworth" and not fill_gaps:
            warnings.warn("Butterworth filtering cannot run across missing values; "
                          "interior gaps were linearly interpolated and the NaNs "
                          "restored afterwards.", RuntimeWarning, stacklevel=2)
        values = _interpolate_gaps(values)

    if kind == "gaussian":
        s = to_samples(sigma) if sigma else (lo_s or 90.0) / 4.0
        s = min(s, n_time / 8.0)
        if btype == "band":
            if hi_s is None:
                raise ValueError("btype='band' needs two periods.")
            filt = GaussianFilter((s, hi_s / 4.0), btype="band", edge=edge)
        else:
            filt = GaussianFilter(s, btype=btype, edge=edge)

    elif kind == "lanczos":
        if lo_s is None:
            raise ValueError("kind='lanczos' needs `periods`.")
        longest = hi_s or lo_s
        nw = int(n_weights or 2 * longest + 1)
        nw += (nw + 1) % 2
        if nw >= n_time // 2:
            nw = max(3, (n_time // 4) * 2 + 1)
            warnings.warn(
                f"FIR length capped at {nw} by the {n_time}-sample record; the "
                "transition band will be broader than requested.",
                RuntimeWarning, stacklevel=2)
        cutoff = (1 / hi_s, 1 / lo_s) if btype == "band" else 1 / lo_s
        filt = LanczosFilter(cutoff, nw, btype=btype, edge=edge)

    elif kind == "butterworth":
        if lo_s is None:
            raise ValueError("kind='butterworth' needs `periods`.")
        cutoff = (1 / hi_s, 1 / lo_s) if btype == "band" else 1 / lo_s
        filt = ButterworthFilter(cutoff, order=order, btype=btype)

    elif kind == "running":
        n = int(n_weights or (lo_s or 30))
        n += (n + 1) % 2
        filt = RunningMeanFilter(min(n, (n_time // 4) * 2 + 1), edge=edge)

    else:
        raise ValueError(
            "kind must be 'gaussian', 'lanczos', 'butterworth', 'running' or None")

    filtered = np.asarray(filt.apply(values), dtype=float)
    if missing.any():
        filtered = np.where(missing, np.nan, filtered)
    out = xr.DataArray(filtered, coords=da_t.coords, dims=da_t.dims, name=da.name)
    out.attrs.update(da.attrs)
    out.attrs["filter"] = f"{kind} {btype}, periods={periods}, sigma={sigma}"
    return out


def _interpolate_gaps(values):
    """
    Linear interpolation of NaNs along axis 0, per column. Leading and trailing
    gaps take the nearest finite value; all-NaN columns are set to zero (they
    are restored to NaN by the caller).
    """
    flat = values.reshape(values.shape[0], -1).copy()
    t = np.arange(flat.shape[0])
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = np.isfinite(col)
        if ok.all():
            continue
        flat[:, j] = np.interp(t, t[ok], col[ok]) if ok.any() else 0.0
    return flat.reshape(values.shape)


# ---------------------------------------------------------------------------
# Hovmoller
# ---------------------------------------------------------------------------

def hovmoller(da, lat_bounds=(-5.0, 5.0), lon_range=None, time_range=None,
              remove_climatology=True, period=365.25, n_harmonics=3, detrend=True,
              filter_kind="gaussian", periods=None, sigma=None, btype="low",
              n_weights=None, order=4, edge="reflect",
              resample=None, average_dim="lat", lon_dim="lon", time_dim="time",
              weighted=True, sample_spacing=None):
    """
    Longitude-time (Hovmoller) array from a ``(time, lat, lon)`` field.

    Composes the standard sequence -- band average, climatology removal,
    temporal filtering -- in the order that matters. The climatology comes off
    *before* filtering: a low-pass applied to data that still contains the
    annual cycle leaks that cycle into the interannual band, which on an ENSO
    diagram looks like a spurious biennial oscillation.

    Parameters
    ----------
    da : DataArray
        Must have time, latitude and longitude dimensions.
    lat_bounds : (south, north)
        Band to average. The default (-5, 5) is the equatorial band used for
        ENSO and for MJO convection diagnostics.
    lon_range : (west, east), optional
        Longitude window in degrees east.
    time_range : (start, end), optional
        Anything ``.sel(time=slice(...))`` accepts.
    remove_climatology, period, n_harmonics, detrend
        Passed to ``seasonal_anomaly``. ``period`` is in samples.
    filter_kind, periods, sigma, btype, n_weights, order, edge
        Passed to ``filter_time``. ``periods`` is in coordinate units (days for
        daily data).
    resample : str, optional
        Resample after filtering, e.g. ``'5D'`` or ``'MS'``. Worth doing before
        plotting a multi-decade daily record -- 16000 rows of contourf is slow
        and the extra rows are not resolvable on the page anyway.

    Returns
    -------
    DataArray with dims ``(time, lon)``, carrying the input's attributes plus a
    record of what was done.

    Examples
    --------
    ENSO from daily OLR::

        hov = xf.hovmoller(olr, lat_bounds=(-5, 5), lon_range=(40, 300),
                           sigma=91, resample='5D')

    MJO band instead::

        hov = xf.hovmoller(olr, lat_bounds=(-15, 15), filter_kind='lanczos',
                           periods=(20, 100), btype='band')

    Notes
    -----
    Mask missing data before calling. Some products (the NOAA OLR CDR among
    them) use 0.0 as a fill value, which is inside no physical range and will
    otherwise be averaged in as real data::

        olr = olr.where((olr >= 50) & (olr <= 500))
    """
    if xr is None:                                          # pragma: no cover
        raise ImportError("hovmoller requires xarray.")

    if time_range is not None:
        da = da.sel({time_dim: slice(*time_range)})

    if lon_range is not None:
        west, east = lon_range
        if west < 0 <= float(da[lon_dim].min()):
            da = da.assign_coords({lon_dim: (da[lon_dim] % 360)}).sortby(lon_dim)
        da = da.sel({lon_dim: slice(west, east)})
        if da.sizes[lon_dim] == 0:
            raise ValueError(f"No {lon_dim} points in {lon_range}.")

    series = band_mean(da, dim=average_dim, bounds=lat_bounds, weighted=weighted)

    if remove_climatology:
        series = seasonal_anomaly(series, period=period, n_harmonics=n_harmonics,
                                  detrend=detrend, time_dim=time_dim)

    series = filter_time(series, kind=filter_kind, periods=periods, sigma=sigma,
                         btype=btype, n_weights=n_weights, order=order, edge=edge,
                         time_dim=time_dim, sample_spacing=sample_spacing)

    if resample:
        series = series.resample({time_dim: resample}).mean()

    out = series.transpose(time_dim, lon_dim)
    out.attrs["hovmoller_band"] = f"{lat_bounds[0]} to {lat_bounds[1]} {average_dim}"
    return out
