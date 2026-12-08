# xFieldDyn
# Author: Jivesh Dixit
import warnings

import jax.numpy as jnp
import numpy as np

from ..base import BaseIdentification


class CyclostationaryLIM(BaseIdentification):
    """
    Cyclostationary Linear Inverse Model: one propagator per phase of a cycle.

    A stationary LIM assumes the dynamics and noise are the same in every
    season. For ENSO, the monsoon and most tropical variability they are not:
    growth rates, coupling and noise all follow the annual cycle, which is what
    produces seasonal phase-locking and the spring predictability barrier. The
    cyclostationary LIM (Shin et al. 2021, J. Climate; Vimont et al. 2022)
    estimates a separate one-step propagator for each phase j of the cycle,

        G_j = C_j(tau) C_j(0)^-1,     L_j = log(G_j) / tau,

    from the training pairs whose initial state falls in phase j, and forecasts
    by chaining them: from phase j over n steps,
    G = G_{j+n-1} ... G_{j+1} G_j.

    Parameters
    ----------
    period : int
        Number of phases in the cycle (12 for monthly data, 73 for pentads).
    tau : float
        Training lag, in the same time units as the lead times. One step of the
        chained forecast covers ``tau``; lead times must be multiples of it.
    window : int
        Odd number of neighbouring phases pooled when estimating each G_j
        (3 = a running three-month window for monthly data). Pooling trades
        seasonal resolution for sampling error, which matters for short
        records: each phase sees only 1/period of the data.
    center : bool
        Remove the overall training mean (anomalies should already be free of
        the seasonal cycle).

    Attributes
    ----------
    G_ : (period, n, n)     one-step propagators
    L_ : (period, n, n)     their logarithms / tau (real part)
    C0_ : (period, n, n)    covariance of the states at each phase
    noise_covariance_ : (period, n, n)
        One-step forecast error covariance from each phase,
        C0_{j+1} - G_j C0_j G_j^T, the discrete counterpart of Q.

    Notes
    -----
    Fit on area-weighted, PCA-truncated anomalies, as for ``LinearInverseModel``,
    and keep the truncation modest: each G_j is estimated from roughly
    window/period of the pairs.
    """

    def __init__(self, period=12, tau=1.0, window=1, center=True):
        if window < 1 or window % 2 == 0:
            raise ValueError("window must be a positive odd integer.")
        self.period = int(period)
        self.tau = float(tau)
        self.window = int(window)
        self.center = center
        self.G_ = self.L_ = self.C0_ = None

    # -- fitting ------------------------------------------------------------

    def fit(self, X_t0, X_t1, phases=None):
        """
        Parameters
        ----------
        X_t0, X_t1 : (pairs, features)
        phases : (pairs,) int
            Phase (0..period-1) of each *initial* state.
        """
        if phases is None:
            raise ValueError("CyclostationaryLIM.fit needs the phase of each initial state.")
        X0 = np.asarray(X_t0, dtype=float)
        X1 = np.asarray(X_t1, dtype=float)
        ph = np.mod(np.asarray(phases).astype(int), self.period)
        if ph.shape != (X0.shape[0],):
            raise ValueError("phases must have one entry per pair.")

        self.mean_ = (np.vstack([X0, X1]).mean(axis=0) if self.center
                      else np.zeros(X0.shape[1]))
        A0, A1 = X0 - self.mean_, X1 - self.mean_
        P, n, h = self.period, X0.shape[1], self.window // 2

        G = np.empty((P, n, n))
        L = np.empty((P, n, n))
        C0 = np.empty((P, n, n))
        self.nyquist_ok_ = np.ones(P, dtype=bool)
        for j in range(P):
            sel = np.isin(ph, [(j + d) % P for d in range(-h, h + 1)])
            m = int(sel.sum())
            if m <= n:
                raise ValueError(f"Phase {j} has {m} pairs for {n} features; "
                                 "increase window or reduce the truncation.")
            c0 = A0[sel].T @ A0[sel] / (m - 1)
            c1 = A1[sel].T @ A0[sel] / (m - 1)
            G[j] = c1 @ np.linalg.inv(c0)
            w, V = np.linalg.eig(G[j])
            if np.any((w.real < 0) & (np.abs(w.imag) < 1e-8)):
                self.nyquist_ok_[j] = False
            L[j] = np.real(V @ np.diag(np.log(w.astype(complex))) @ np.linalg.inv(V)) / self.tau
            own = ph == j
            C0[j] = (A0[own].T @ A0[own] / max(1, own.sum() - 1)) if own.sum() > 1 else c0

        if not self.nyquist_ok_.all():
            warnings.warn(f"Phases {np.where(~self.nyquist_ok_)[0].tolist()} have a "
                          "negative real propagator eigenvalue; their L_j is ambiguous. "
                          "Forecasts use G_j directly and are unaffected.",
                          RuntimeWarning, stacklevel=2)

        self.G_, self.L_, self.C0_ = G, L, C0
        self.noise_covariance_ = np.stack(
            [C0[(j + 1) % P] - G[j] @ C0[j] @ G[j].T for j in range(P)])
        return self

    def fit_series(self, X, start_phase=0, lag=None, segment_ids=None, time_steps=None):
        """
        Fit from a continuous record whose first sample is in ``start_phase``.

        ``lag`` is in samples (default: ``tau`` when it is a whole number) and
        the phase of sample i is ``(start_phase + time_step_i) mod period``.
        Pairs never straddle a segment boundary or a gap
        (``pipeline.make_lagged_pairs``).
        """
        from ..pipeline import make_lagged_pairs
        if lag is None:
            if self.tau != int(self.tau):
                raise ValueError("tau is not a whole number of samples; pass lag=.")
            lag = int(self.tau)
        X0, X1, s0, _ = make_lagged_pairs(X, lag, segment_ids, time_steps)
        return self.fit(np.asarray(X0), np.asarray(X1),
                        phases=(int(start_phase) + s0.astype(int)) % self.period)

    # -- forecasting --------------------------------------------------------

    def _n_steps(self, lead_time):
        n = float(lead_time) / self.tau
        if abs(n - round(n)) > 1e-9 or n < 0:
            raise ValueError("lead_time must be a non-negative multiple of tau.")
        return int(round(n))

    def propagator(self, phase, lead_time):
        """Chained propagator from ``phase`` over ``lead_time``."""
        n = self._n_steps(lead_time)
        G = np.eye(self.G_.shape[1])
        for i in range(n):
            G = self.G_[(int(phase) + i) % self.period] @ G
        return G

    def predict(self, X_init, lead_time, phase=None):
        """
        Forecast each row of ``X_init`` from its phase (scalar or one per row).
        """
        if phase is None:
            raise ValueError("CyclostationaryLIM.predict needs the phase of the initial state.")
        X = np.atleast_2d(np.asarray(X_init, dtype=float))
        ph = np.broadcast_to(np.asarray(phase).astype(int), (X.shape[0],))
        out = np.empty_like(X)
        for p in np.unique(ph):
            rows = ph == p
            out[rows] = (X[rows] - self.mean_) @ self.propagator(p, lead_time).T + self.mean_
        return jnp.asarray(out)

    def forecast_error_covariance(self, phase, lead_time):
        """Expected error covariance by recursion E_{k+1} = G E_k G^T + N."""
        E = np.zeros_like(self.G_[0])
        for i in range(self._n_steps(lead_time)):
            j = (int(phase) + i) % self.period
            E = self.G_[j] @ E @ self.G_[j].T + self.noise_covariance_[j]
        return E

    def growth_curve(self, phase, lead_times):
        """Maximum (Euclidean) amplification from ``phase`` at each lead time."""
        return np.array([np.linalg.svd(self.propagator(phase, t), compute_uv=False)[0] ** 2
                         for t in lead_times])


CSLIM = CyclostationaryLIM
