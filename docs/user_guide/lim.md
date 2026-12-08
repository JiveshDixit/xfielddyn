<!-- xFieldDyn | Author: Jivesh Dixit -->

# Linear inverse models

A linear inverse model (Penland 1989; Penland and Sardeshmukh 1995) treats the
evolution of a reduced state x as

$$
\frac{dx}{dt} = L\,x + \xi, \qquad \langle \xi \xi^T \rangle = Q\,dt,
$$

with L a stable, generally non-normal operator and xi white noise. Both are
estimated from the lag-tau and lag-0 covariances,

$$
G(\tau) = C(\tau)\,C(0)^{-1}, \qquad L = \frac{\log G(\tau)}{\tau}, \qquad
Q = -\left(L\,C(0) + C(0)\,L^T\right),
$$

and the forecast at lead t is exp(L t) x(0). Beyond forecasting, the fitted L
and Q describe the system: its modes, their periods and decay times, and the
initial states that grow most.

## Fitting

The example system is a three-variable non-normal process with a damped
oscillation, simulated in discrete monthly steps:

```python
import numpy as np
import scipy.linalg
import jax
import xfielddyn as xf

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(7)

L_true = np.array([[-0.25, 0.6, 0.0],
                   [-0.1, -0.25, 0.8],
                   [0.0, 0.0, -0.4]])
G_true = scipy.linalg.expm(L_true)
x = np.zeros((2000, 3))
for t in range(1, 2000):
    x[t] = G_true @ x[t - 1] + rng.standard_normal(3) * np.array([0.3, 0.3, 1.0])

train, test = x[:1500], x[1500:]
lim = xf.LinearInverseModel(tau=1.0).fit_series(train)
print(np.round(np.asarray(lim.L), 2))
```

`fit_series` builds the lag-tau pairs (see
[Conventions](conventions.md#training-pairs-never-straddle-a-gap)); `fit(X_t0,
X_t1)` takes them directly. The fitted operator, noise covariance and lag-0
covariance are in `lim.L`, `lim.Q` and `lim.C0`.

In practice the state is a set of principal components of area-weighted
anomalies, and {class}`~xfielddyn.LIMPipeline` does the reduction and
reconstruction for you, as in the [quick start](../quickstart.md).

If the propagator G has a negative real eigenvalue, log(G) is ambiguous and
the fit warns about a spurious oscillation at the Nyquist frequency. This
usually means the truncation includes modes that are mostly noise.

## Forecasts and their expected skill

```python
forecast = np.asarray(lim.predict(test[:-3], lead_time=3))
rmse = np.sqrt(((forecast - test[3:]) ** 2).mean(axis=0))
print("RMSE at lead 3:", np.round(rmse, 2))

print("expected correlation skill:", np.round(np.asarray(lim.theoretical_skill(3)), 2))
print("error covariance shape:   ", np.asarray(lim.forecast_error_covariance(3)).shape)
```

`theoretical_skill` and `forecast_error_covariance` are what the fitted model
implies about its own skill, from L and Q alone. Comparing them with the
verified skill is a standard check of whether the system behaves linearly.

## Eigenmodes

The eigenvectors of L are the principal oscillation patterns. Each eigenvalue
-1/T + i omega gives a mode's e-folding time T and, if complex, its period
2 pi / omega.

```python
modes = lim.eigenmodes()
order = modes["order"]
print("decay time:", np.round(np.asarray(modes["decay_time"])[order], 2))
print("period:    ", np.round(np.asarray(modes["period"])[order], 1))
```

The true system has an oscillation with a 25.6-month period decaying in 4
months, and a mode decaying in 2.5 months. The estimates are within about 20%
of these with 1500 samples: eigenvalues of a non-normal operator are sensitive
to small errors in its entries, so treat fitted decay times as approximate and
check how stable they are (next section). Because L is non-normal, its
eigenvectors are not orthogonal: a mode's amplitude is found by projecting on
the adjoint eigenvectors (`modes["adjoint_modes"]`), not on the modes
themselves.

## The tau test

If the system really is linear and Markovian, L does not depend on the lag
used to estimate it. {meth}`~xfielddyn.LinearInverseModel.tau_test` refits at
several lags and reports how the decay times move.

```python
check = xf.LinearInverseModel.tau_test(train, lags=[1, 2, 3, 4])
for lag in (1, 2, 3, 4):
    print(lag, np.round(check[lag]["decay_time"], 2))
```

Decay times that shorten steadily as the lag grows are the usual sign of
memory the model does not represent, and skill beyond the training lag should
then not be trusted. Fast modes are estimated less well at long lags, since
their lagged covariance is nearly zero, so judge the test mainly on the slow
modes.

## Optimal growth

Every mode of a stable L decays, yet a non-normal L lets some initial states
grow for a while through interference between non-orthogonal modes. The
growth curve is the largest possible amplification as a function of lead, and
the optimal initial condition is the state that achieves it.

```python
leads = np.arange(1, 13)
growth = np.asarray(lim.growth_curve(leads))
peak = int(leads[np.argmax(growth)])
print("max amplification:", np.round(growth, 2))

opt = lim.optimal_initial_condition(lead_time=peak)
print("peak at lead", peak, "amplification", np.round(np.asarray(opt["amplification"]), 2))
print("optimal initial state:", np.round(np.asarray(opt["initial"])[:, 0], 2))
```

By default growth is measured in the Euclidean norm of the state. Norm kernels
change what "growth" means. A rank-one final norm N = w w^T, with w an index
expressed in the model's coordinates (for example a Nino-3.4 average projected
onto the PCs), finds the initial state that most amplifies that index:

```python
w = np.array([1.0, 0.0, 0.0])                     # growth of the first variable only
opt_index = lim.optimal_initial_condition(lead_time=4, final_norm=np.outer(w, w))
print(np.round(np.asarray(opt_index["initial"])[:, 0], 2))
```

An `initial_norm` such as the inverse of `lim.C0` measures the initial state
in units of its own climatological likelihood.

## Stochastic integration

Running the fitted system forward under its own noise gives synthetic records
as long as you like, for building null distributions or large ensembles.

```python
traj = np.asarray(lim.integrate_stochastic(np.zeros(3), n_steps=6000, dt=0.1,
                                           n_ensemble=4, seed=1))
print(traj.shape)                                  # (steps, members, features)
print(np.round(traj[1000:, 0].std(axis=0), 2), np.round(train.std(axis=0), 2))
```

The step `dt` must be well below the shortest decay time
(`modes["decay_time"].min()`), since Euler-Maruyama is only first-order
accurate.

## Cyclostationary LIM

A stationary LIM assumes the same dynamics in every season. For ENSO, the
monsoon and most tropical variability that is not true, which is what
produces seasonal phase locking and spring predictability barriers. The
cyclostationary LIM (Shin et al. 2021; Vimont et al. 2022) fits a separate
propagator G_j for each phase j of the annual cycle and forecasts by chaining
them.

```python
n_years = 150
months = np.arange(12 * n_years) % 12
persistence = 0.75 + 0.2 * np.cos(2 * np.pi * (np.arange(12) - 1) / 12)
coupling = np.array([[1.0, 0.3], [0.0, 1.0]])

y = np.zeros((12 * n_years, 2))
for t in range(1, y.shape[0]):
    m = months[t - 1]
    y[t] = persistence[m] * (coupling @ y[t - 1]) * np.array([1.0, 0.6]) \
        + 0.5 * rng.standard_normal(2)

cslim = xf.CyclostationaryLIM(period=12, tau=1.0, window=3).fit_series(y[:1500], start_phase=0)
stationary = xf.LinearInverseModel(tau=1.0).fit_series(y[:1500])
print(np.asarray(cslim.G_).shape)                  # one propagator per calendar month
```

`start_phase` is the calendar phase of the first row (0 for January here), and
`window=3` pools neighbouring months when estimating each G_j. Forecasts need
the phase of each initial state:

```python
lead = 3
for name, model in [("stationary", stationary), ("cyclostationary", cslim)]:
    errors = []
    for m in range(12):
        idx = np.arange(1500 + m, y.shape[0] - lead, 12)
        if model is cslim:
            pred = model.predict(y[idx], lead, phase=np.full(idx.size, m))
        else:
            pred = model.predict(y[idx], lead)
        errors.append(np.sqrt(((np.asarray(pred) - y[idx + lead]) ** 2).mean()))
    print(f"{name:16s}", np.round(errors, 2))
```

The cyclostationary model's errors follow the seasonal cycle of the true
persistence, and its growth curve depends on the initial month
(`cslim.growth_curve(phase, leads)`).
