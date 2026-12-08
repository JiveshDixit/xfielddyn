# xFieldDyn
# Author: Jivesh Dixit
"""
Regression and correlation maps of a field on one or more indices.

The most common linear diagnostic in climate science: how does every grid
point co-vary with an index (Nino-3.4, the PDO, the MJO's RMM1), at what lag,
and is it significant once autocorrelation and multiplicity are accounted for?

All functions take the field as ``(time, *spatial)`` and the index as
``(time,)``. NaNs are allowed; each grid point uses the times at which both it
and the index are finite.
"""

import numpy as np

__all__ = ["regression_map", "multiple_regression_map"]


def _lagged(field, index, lag):
    """Align so that row t pairs index[t] with field[t + lag]."""
    if lag > 0:
        return field[lag:], index[:-lag]
    if lag < 0:
        return field[:lag], index[-lag:]
    return field, index


def regression_map(field, index, lag=0, n_eff='bretherton', standardize_index=False,
                   two_sided=True):
    """
    Least-squares regression and correlation of every grid point on an index.

    Parameters
    ----------
    field : array (time, ...)
    index : array (time,)
    lag : int
        In samples. Positive means the field *lags* the index: index at t is
        paired with the field at t + lag (the field's response to the index).
    n_eff : {'bretherton', 'none'} or float
        Sample size used for the significance test. 'bretherton' (default)
        applies the Bretherton et al. (1999) adjustment at each grid point,
        N (1 - r1x r1y) / (1 + r1x r1y), with r1 the lag-1 autocorrelations of
        the index and of that point's series. 'none' uses the raw count, which
        is badly over-confident for red series. A number is used as given.
    standardize_index : bool
        Regress on the index divided by its standard deviation, so the slope is
        the anomaly per one standard deviation of the index (how most
        published regression maps are drawn).

    Returns
    -------
    dict with arrays shaped like one map:
        'slope', 'intercept', 'correlation', 'p_value', 'n', 'n_eff'

    Notes
    -----
    Point-wise p-values say nothing about whether the *map* is significant:
    with thousands of grid points, 5% of them pass at p < 0.05 by chance. Use
    ``validation.fdr_significance`` on the p-value map.
    """
    from scipy import stats

    F = np.asarray(field, dtype=float)
    x = np.asarray(index, dtype=float).ravel()
    if F.shape[0] != x.size:
        raise ValueError(f"field has {F.shape[0]} times but index has {x.size}.")
    F, x = _lagged(F, x, int(lag))
    shape = F.shape[1:]
    F = F.reshape(F.shape[0], -1)

    if standardize_index:
        x = x / np.nanstd(x)

    M = np.isfinite(F) & np.isfinite(x)[:, None]
    Mf = M.astype(float)
    n = Mf.sum(axis=0)
    X = np.where(M, x[:, None], 0.0)
    Y = np.where(M, F, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        mx, my = X.sum(0) / n, Y.sum(0) / n
        xa = np.where(M, X - mx, 0.0)
        ya = np.where(M, Y - my, 0.0)
        sxx, syy, sxy = (xa ** 2).sum(0), (ya ** 2).sum(0), (xa * ya).sum(0)
        slope = sxy / sxx
        intercept = my - slope * mx
        r = sxy / np.sqrt(sxx * syy)

        if isinstance(n_eff, str):
            if n_eff == 'none':
                neff = n.copy()
            elif n_eff == 'bretherton':
                pair = M[:-1] & M[1:]
                r1x = (np.where(pair, xa[:-1] * xa[1:], 0.0)).sum(0) / sxx
                r1y = (np.where(pair, ya[:-1] * ya[1:], 0.0)).sum(0) / syy
                prod = np.clip(r1x * r1y, -0.999, 0.999)
                neff = n * (1.0 - prod) / (1.0 + prod)
            else:
                raise ValueError("n_eff must be 'bretherton', 'none' or a number.")
        else:
            neff = np.full_like(n, float(n_eff))
        neff = np.clip(neff, 3.0, None)

        rc = np.clip(r, -0.9999999, 0.9999999)
        t = rc * np.sqrt((neff - 2.0) / (1.0 - rc ** 2))
        p = stats.t.sf(np.abs(t), df=neff - 2.0)
        p = 2.0 * p if two_sided else p
    p = np.where(np.isfinite(r), p, np.nan)

    def back(a):
        return np.asarray(a).reshape(shape)

    return {"slope": back(slope), "intercept": back(intercept), "correlation": back(r),
            "p_value": back(p), "n": back(n), "n_eff": back(neff)}


def multiple_regression_map(field, indices, lag=0, dof=None):
    """
    Ordinary least squares of every grid point on several indices at once.

    Each coefficient is the partial regression on that index with the others
    held fixed, e.g. the IOD signal with ENSO removed. Solved per grid point on
    its finite samples, through the normal equations in float64.

    Parameters
    ----------
    field : array (time, ...)
    indices : array (time, k)
    lag : int
        As in ``regression_map`` (positive: field lags the indices).
    dof : float, optional
        Residual degrees of freedom for the t-tests. Default n - k - 1, which
        assumes independent residuals; for red data pass something smaller
        (e.g. an effective sample size minus k + 1).

    Returns
    -------
    dict with 'coefficients' (k, ...), 'intercept', 'std_error' (k, ...),
    'p_value' (k, ...), 'r_squared', 'n'.
    """
    from scipy import stats

    F = np.asarray(field, dtype=float)
    Z = np.asarray(indices, dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    if F.shape[0] != Z.shape[0]:
        raise ValueError("field and indices must share the time axis.")
    lag = int(lag)
    if lag > 0:
        F, Z = F[lag:], Z[:-lag]
    elif lag < 0:
        F, Z = F[:lag], Z[-lag:]
    shape = F.shape[1:]
    F = F.reshape(F.shape[0], -1)
    T, k = Z.shape

    A = np.column_stack([np.ones(T), Z])                      # (T, k+1)
    rows_ok = np.all(np.isfinite(Z), axis=1)
    M = np.isfinite(F) & rows_ok[:, None]
    A0 = np.where(rows_ok[:, None], A, 0.0)
    Y0 = np.where(M, F, 0.0)
    p1 = k + 1

    outer = (A0[:, :, None] * A0[:, None, :]).reshape(T, p1 * p1)
    AtMA = (outer.T @ M.astype(float)).T.reshape(-1, p1, p1)
    AtMy = (A0.T @ Y0).T
    inv = np.linalg.pinv(AtMA)
    beta = np.einsum('fij,fj->fi', inv, AtMy)                 # (f, k+1)

    n = M.sum(axis=0).astype(float)
    resid = np.where(M, Y0 - A0 @ beta.T, 0.0)
    rss = (resid ** 2).sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        ymean = Y0.sum(0) / n
        tss = (np.where(M, Y0 - ymean, 0.0) ** 2).sum(0)
        r2 = 1.0 - rss / tss
        df = (n - p1) if dof is None else np.full_like(n, float(dof))
        sigma2 = rss / df
        se = np.sqrt(np.einsum('fii->fi', inv) * sigma2[:, None])  # (f, k+1)
        tval = beta / se
        pval = 2.0 * stats.t.sf(np.abs(tval), df=df[:, None])
    bad = n < p1
    beta[bad] = np.nan
    se[bad] = np.nan
    pval[bad] = np.nan

    def back(a):
        a = np.asarray(a)
        return a.reshape(shape) if a.ndim == 1 else a.T.reshape((a.shape[1],) + shape)

    return {"coefficients": back(beta[:, 1:]), "intercept": back(beta[:, 0]),
            "std_error": back(se[:, 1:]), "p_value": back(pval[:, 1:]),
            "r_squared": back(np.where(bad, np.nan, r2)), "n": back(n)}
