# xFieldDyn
# Author: Jivesh Dixit
import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.numpy.linalg import pinv, eig, inv
from jax.scipy.linalg import expm

from ..base import BaseIdentification


def _sym_sqrt(M, inverse=False, clip=True):
    """Symmetric square root (or inverse square root) of a symmetric matrix."""
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    if inverse:
        if np.any(w <= 0):
            raise ValueError("initial_norm must be positive definite.")
        return (V / np.sqrt(w)) @ V.T
    w = np.clip(w, 0.0, None) if clip else w
    return (V * np.sqrt(w)) @ V.T


@jax.jit
def _lim_operators(X_t0, X_t1, tau):
    """
    Core LIM estimation. Inputs are (features, samples) column-vector convention.

    Returns L, Q, C0 and the eigenvalues of the propagator G, which the caller
    inspects for Nyquist violations outside of JIT.
    """
    N = X_t0.shape[1]
    C0 = (X_t0 @ X_t0.T) / (N - 1)
    C1 = (X_t1 @ X_t0.T) / (N - 1)

    G = C1 @ pinv(C0)
    eigenvalues, V = eig(G)

    L = jnp.real(V @ jnp.diag(jnp.log(eigenvalues)) @ inv(V) / tau)
    Q = -(L @ C0 + C0 @ L.T)
    return L, Q, C0, eigenvalues


@jax.jit
def _matrix_sqrt_psd(Q):
    """
    Symmetric PSD square root, with negative eigenvalues clipped to zero.

    The sampled noise covariance Q = -(L C0 + C0 L^T) is frequently not quite
    positive semi-definite: sampling error and any genuine departure from linear
    dynamics push a few small eigenvalues below zero. Clipping is the standard
    remedy, but a *large* negative eigenvalue means the linear model is a poor
    description of the system, so the magnitude is reported rather than hidden.
    """
    Qs = 0.5 * (Q + Q.T)
    w, V = jnp.linalg.eigh(Qs)
    w_clipped = jnp.clip(w, 0.0, None)
    return V @ jnp.diag(jnp.sqrt(w_clipped)) @ V.T, jnp.min(w)


class LinearInverseModel(BaseIdentification):
    """
    Classical Linear Inverse Model: dx/dt = L x + noise, forecast by exp(L*tau).

    Beyond forecasting, a fitted LIM is a compact description of the system's
    dynamics, and most of the interesting content is in ``L`` and ``Q`` rather
    than in the forecasts. See ``eigenmodes``, ``optimal_initial_condition``,
    ``growth_curve``, ``tau_test`` and ``integrate_stochastic``.

    Parameters
    ----------
    tau : float
        Training lag, in the same time units as the forecast lead times.
    center : bool
        Remove the training mean before estimating the covariances and add it
        back to forecasts (``mean_ + G (x - mean_)``). LIM assumes zero-mean
        anomalies; PCs from a centred PCA are already close to zero mean, so
        this matters mainly for raw input (e.g. through ``DirectPipeline``).

    Notes
    -----
    Fit on data that has been area-weighted and, in practice, PCA-truncated:
    ``L`` is (features x features), so the eigen-decomposition is the bottleneck
    and an untruncated grid will also make ``C0`` badly conditioned.

    ``jnp.linalg.eig`` is CPU-only in JAX. On a GPU backend this step will
    transfer to host; everything else in the class stays on the accelerator.
    """

    def __init__(self, tau=1.0, center=True):
        self.tau = tau
        self.center = center
        self.L, self.Q = None, None
        self.C0 = None
        self.mean_ = None
        self.propagator_eigenvalues_ = None
        self.nyquist_ok_ = None

    # -- fitting ------------------------------------------------------------

    def fit(self, X_t0, X_t1):
        X_t0, X_t1 = jnp.asarray(X_t0), jnp.asarray(X_t1)
        if self.center:
            self.mean_ = jnp.mean(jnp.vstack([X_t0, X_t1]), axis=0)
        else:
            self.mean_ = jnp.zeros(X_t0.shape[1], dtype=X_t0.dtype)
        # Transpose on ingest to satisfy classical (features, samples) math
        L, Q, C0, g_eigs = _lim_operators(
            (X_t0 - self.mean_).T, (X_t1 - self.mean_).T, self.tau)
        self.L, self.Q, self.C0 = L, Q, C0
        self.propagator_eigenvalues_ = g_eigs
        self._check_nyquist(g_eigs)
        return self

    def fit_series(self, X, lag=None, segment_ids=None, time_steps=None):
        """
        Fit from a continuous record, or several segments of one.

        Pairs (x(t), x(t + lag)) are formed only inside a segment (an ensemble
        member, one season of each year, ...) and, with ``time_steps``, only
        between samples exactly ``lag`` steps apart. See
        ``pipeline.make_lagged_pairs``.

        ``lag`` is in samples and defaults to ``tau`` when ``tau`` is a whole
        number; the operator is always scaled by ``tau``.
        """
        from ..pipeline import make_lagged_pairs
        if lag is None:
            if float(self.tau) != int(self.tau):
                raise ValueError("tau is not a whole number of samples; pass lag=.")
            lag = int(self.tau)
        X0, X1, _, _ = make_lagged_pairs(X, lag, segment_ids, time_steps)
        return self.fit(X0, X1)

    def _check_nyquist(self, g_eigs):
        """
        Validate the matrix logarithm.

        L = log(G)/tau is only well defined if G has no eigenvalue on the
        negative real axis: such an eigenvalue forces a branch choice and injects
        a spurious oscillation at exactly the Nyquist frequency of the training
        lag. Eigenvalues with modulus above one are also flagged -- they imply an
        unstable operator whose forecasts grow without bound, which almost always
        means the training lag or the truncation is wrong rather than that the
        system is genuinely unstable.
        """
        g = np.asarray(g_eigs)
        negative_real = np.any((g.real < 0) & (np.abs(g.imag) < 1e-8))
        unstable = np.any(np.abs(g) >= 1.0)
        self.nyquist_ok_ = not (negative_real or unstable)

        if negative_real:
            warnings.warn(
                "Propagator has a negative real eigenvalue: log(G) is ambiguous and "
                "the fitted L contains a spurious Nyquist-frequency oscillation. "
                "Increase the truncation, lengthen the record, or change tau.",
                RuntimeWarning, stacklevel=3)
        if unstable:
            warnings.warn(
                f"Propagator has eigenvalue modulus {np.abs(g).max():.4f} >= 1: "
                "the fitted operator is unstable and forecasts will grow without bound.",
                RuntimeWarning, stacklevel=3)

    # -- forecasting --------------------------------------------------------

    @staticmethod
    @jax.jit
    def _predict_core(L, X_init, lead_time):
        return expm(L * lead_time) @ X_init

    def predict(self, X_init, lead_time):
        # Transpose in, calculate, transpose out
        anom = (jnp.asarray(X_init) - self.mean_).T
        return self._predict_core(self.L, anom, lead_time).T + self.mean_

    def propagator(self, lead_time):
        """Green's function G(tau) = exp(L*tau)."""
        return expm(self.L * lead_time)

    # -- eigenmode / POP analysis ------------------------------------------

    def eigenmodes(self):
        """
        Eigen-decomposition of L -- the Principal Oscillation Patterns.

        Each eigenvalue lambda = -1/T_decay + i*omega gives a mode's e-folding
        decay time and, if complex, its oscillation period. The eigenvectors are
        the spatial patterns; because L is generally non-normal they are *not*
        orthogonal, so a mode's amplitude cannot be read off by projection --
        that is what the adjoint (left) eigenvectors are for, and it is also the
        reason transient growth is possible in a system where every mode decays.

        Returns
        -------
        dict with 'eigenvalues', 'modes' (columns are patterns), 'adjoint_modes',
        'decay_time', 'period' (inf for non-oscillatory modes) and 'order'
        (indices sorting modes by decay time, slowest first).
        """
        vals, V = eig(self.L)
        vals_np = np.asarray(vals)

        decay = np.where(vals_np.real < 0, -1.0 / vals_np.real, np.inf)
        with np.errstate(divide='ignore'):
            period = np.where(np.abs(vals_np.imag) > 1e-12,
                              2.0 * np.pi / np.abs(vals_np.imag), np.inf)

        order = np.argsort(-decay)
        return {
            "eigenvalues": vals_np,
            "modes": np.asarray(V),
            "adjoint_modes": np.asarray(inv(V)).conj().T,
            "decay_time": decay,
            "period": period,
            "order": order,
        }

    # -- optimal growth -----------------------------------------------------

    def optimal_initial_condition(self, lead_time, n_singular=1, initial_norm=None,
                                  final_norm=None):
        """
        Singular vectors of the propagator: the fastest-amplifying initial states.

        This is the classic LIM precursor diagnostic. Because L is non-normal,
        an initial pattern can grow by a large factor even though every
        eigenmode decays, through constructive interference between
        non-orthogonal modes. The optimal initial condition maximises

            (G x)^T N (G x) / (x^T M x),     G = exp(L * lead_time)

        with M the ``initial_norm`` and N the ``final_norm`` (both identity by
        default, i.e. growth of the Euclidean norm of the fitted coordinates).
        The "evolved" pattern G x is typically the mature phase of the event
        you are trying to predict.

        Parameters
        ----------
        initial_norm : (features, features), optional
            Symmetric positive definite. E.g. the inverse of C0 to measure the
            initial state in units of its own climatological likelihood.
        final_norm : (features, features), optional
            Symmetric positive semi-definite. A rank-one N = w w^T, with w the
            projection of a Nino-3.4 average (or any index) onto the fitted
            coordinates, finds the initial state that most amplifies that index
            (Penland and Sardeshmukh 1995).

        Returns
        -------
        dict with 'amplification' (the maximised ratio), 'singular_values',
        'initial' (columns, normalised so x^T M x = 1) and 'evolved' (G x).

        Notes
        -----
        Fit in a variance-normalized PC space, or pass norms, if you want
        "growth" to mean growth of something physical rather than of raw
        coordinate units.
        """
        G = np.asarray(self.propagator(lead_time), dtype=float)
        n = G.shape[0]
        M = np.eye(n) if initial_norm is None else np.asarray(initial_norm, dtype=float)
        N = np.eye(n) if final_norm is None else np.asarray(final_norm, dtype=float)
        Mi = _sym_sqrt(M, inverse=True)
        F = _sym_sqrt(N)
        U, S, Vh = np.linalg.svd(F @ G @ Mi)
        X0 = Mi @ Vh[:n_singular, :].T
        return {
            "amplification": S[:n_singular] ** 2,
            "singular_values": S[:n_singular],
            "initial": X0,
            "evolved": G @ X0,
        }

    def growth_curve(self, lead_times, initial_norm=None, final_norm=None):
        """
        Maximum amplification as a function of lead time.

        The peak of this curve identifies the optimal growth time of the system
        -- for tropical Pacific LIMs it typically lands near the observed ENSO
        development timescale, which is one of the standard sanity checks that
        the fitted operator is physical rather than an artefact of the fit.
        Norms as in ``optimal_initial_condition``.
        """
        return np.array([
            float(self.optimal_initial_condition(t, 1, initial_norm, final_norm)
                  ["amplification"][0])
            for t in lead_times
        ])

    # -- validation ---------------------------------------------------------

    def forecast_error_covariance(self, lead_time):
        """
        C_err(tau) = C0 - G(tau) C0 G(tau)^T, the expected error covariance.

        Available in closed form, so LIM skill can be predicted analytically
        before running a single cross-validated forecast -- and a large gap
        between this and the realised skill is direct evidence that the linear
        assumption is failing.
        """
        G = self.propagator(lead_time)
        return self.C0 - G @ self.C0 @ G.T

    def theoretical_skill(self, lead_time):
        """Per-feature correlation skill implied by the fitted operator."""
        G = self.propagator(lead_time)
        signal = jnp.diag(G @ self.C0 @ G.T)
        total = jnp.diag(self.C0)
        return jnp.sqrt(jnp.clip(signal / (total + 1e-12), 0.0, 1.0))

    @staticmethod
    def tau_test(X, lags, tau_reference=None, n_report=5):
        """
        Refit the operator at several training lags and compare.

        The central assumption of LIM is that the dynamics are linear and
        Markovian, which implies L must not depend on the lag used to estimate
        it. Fitting at several lags and finding drifting eigenvalues -- decay
        times shortening as the lag grows is the usual signature -- means the
        system has memory the model is not representing, and forecast skill
        beyond the training lag should not be trusted.

        Parameters
        ----------
        X : array (samples, features)
            A single contiguous trajectory.
        lags : sequence of int
        tau_reference : int, optional
            Lag whose eigenvalues serve as the comparison baseline; defaults to
            the first entry of `lags`.

        Returns
        -------
        dict mapping each lag to its decay times and periods, plus
        'max_decay_drift', the largest fractional change in the leading decay
        times relative to the reference. Below roughly 0.1 the fit is stable.
        """
        X = jnp.asarray(X)
        results, decays = {}, {}

        for lag in lags:
            model = LinearInverseModel(tau=float(lag))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                model.fit(X[:-lag], X[lag:])
            modes = model.eigenmodes()
            order = modes["order"][:n_report]
            results[lag] = {
                "decay_time": modes["decay_time"][order],
                "period": modes["period"][order],
                "eigenvalues": modes["eigenvalues"][order],
                "nyquist_ok": model.nyquist_ok_,
            }
            decays[lag] = results[lag]["decay_time"]

        ref = tau_reference if tau_reference is not None else list(lags)[0]
        base = decays[ref]
        drift = 0.0
        for lag, d in decays.items():
            finite = np.isfinite(d) & np.isfinite(base)
            if finite.any():
                drift = max(drift, float(
                    np.max(np.abs(d[finite] - base[finite]) / np.abs(base[finite]))))

        results["max_decay_drift"] = drift
        results["reference_lag"] = ref
        return results

    # -- stochastic integration --------------------------------------------

    def integrate_stochastic(self, x0, n_steps, dt=0.1, n_ensemble=1, seed=0,
                             return_trajectory=True):
        """
        Euler-Maruyama integration of dx = L x dt + B dW, with B B^T = Q.

        Running the fitted system forward under its own noise generates long
        synthetic realisations that share the model's dynamics. Two uses:
        building a null distribution for any statistic (so significance testing
        does not depend on an assumed AR(1) null), and generating training data
        or initial-condition ensembles far longer than the observational record.

        Parameters
        ----------
        x0 : array (features,) or (n_ensemble, features)
        dt : float
            Integration step. Must be well below the shortest decay time in the
            system -- check ``eigenmodes()['decay_time'].min()``; Euler-Maruyama
            is only first-order accurate and will go unstable otherwise.

        Returns
        -------
        (n_steps, n_ensemble, features) if return_trajectory -- the states
        x(dt), x(2 dt), ..., x(n_steps dt), so the last entry is the final state
        -- else the final state (n_ensemble, features). ``x0`` and the output
        are in the original coordinates; the integration runs on anomalies
        about ``mean_``.
        """
        B, min_eig = _matrix_sqrt_psd(self.Q)
        min_eig = float(min_eig)
        scale = float(jnp.max(jnp.abs(jnp.diag(self.Q))))
        if scale > 0 and min_eig < -1e-6 * scale:
            warnings.warn(
                f"Q has a negative eigenvalue ({min_eig:.3e}) that is not negligible "
                f"relative to its diagonal ({scale:.3e}); it has been clipped to zero. "
                "This indicates the linear model fits the data poorly.",
                RuntimeWarning, stacklevel=2)

        x0 = jnp.atleast_2d(jnp.asarray(x0)) - self.mean_
        if x0.shape[0] == 1 and n_ensemble > 1:
            x0 = jnp.repeat(x0, n_ensemble, axis=0)
        n_ensemble = x0.shape[0]
        n_feat = x0.shape[1]

        L, sqrt_dt = self.L, jnp.sqrt(dt)
        key = jax.random.PRNGKey(seed)

        def step(x, noise):
            x_new = x + (x @ L.T) * dt + (noise @ B.T) * sqrt_dt
            return x_new, x_new

        noise = jax.random.normal(key, (n_steps, n_ensemble, n_feat), dtype=x0.dtype)
        final, traj = jax.lax.scan(step, x0, noise)
        return (traj + self.mean_) if return_trajectory else (final + self.mean_)


POP = LinearInverseModel   # Principal Oscillation Pattern analysis is the same fit
