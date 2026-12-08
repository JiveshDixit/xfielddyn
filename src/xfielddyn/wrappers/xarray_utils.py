# xFieldDyn
# Author: Jivesh Dixit
import inspect

import numpy as np
import xarray as xr
import jax.numpy as jnp

from ..preprocessing import AreaWeighter, cosine_latitude_weights


def _accepts(fn, name):
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):             # pragma: no cover
        return False


class TimeAxis:
    """
    Map time coordinate values to integer sample positions ("time steps").

    The pipelines need every sample's position on the original time axis to
    evaluate a fitted trend or seasonal cycle. This class infers the sampling
    from the training coordinate and keeps the origin, so that an initial state
    met at predict time lands on the same axis.

    * datetime64 / cftime with ~monthly spacing -> months since the origin
      (so February and March are one step apart despite unequal lengths)
    * ~3-monthly -> seasons (3-month steps); ~yearly -> years
    * anything finer (daily, pentad, 6-hourly) -> elapsed time / median spacing
    * numeric coordinates -> (t - origin) / median spacing
    """

    def __init__(self):
        self.kind_ = None
        self.origin_ = None
        self.spacing_ = None

    @staticmethod
    def _is_datetime(t):
        return np.issubdtype(t.dtype, np.datetime64) or (
            t.dtype == object and t.size and hasattr(t.flat[0], 'year'))

    @staticmethod
    def _ym(t):
        if np.issubdtype(t.dtype, np.datetime64):
            m = t.astype('datetime64[M]').astype(np.int64)
            return m // 12, m % 12
        return (np.array([x.year for x in t.ravel()]),
                np.array([x.month - 1 for x in t.ravel()]))

    @staticmethod
    def _days(t, origin):
        if np.issubdtype(t.dtype, np.datetime64):
            return (t - origin) / np.timedelta64(1, 'D')
        return np.array([(x - origin).total_seconds() / 86400.0 for x in t.ravel()])

    def fit(self, times):
        t = np.unique(np.asarray(times).ravel())
        if t.size < 2:
            raise ValueError("Need at least two distinct times to infer the sampling.")
        if self._is_datetime(t):
            self.origin_ = t.min()
            dt = float(np.median(np.diff(self._days(t, self.origin_))))
            if 27.0 <= dt <= 32.0:
                self.kind_, self.spacing_ = 'months', 1
            elif 85.0 <= dt <= 95.0:
                self.kind_, self.spacing_ = 'months', 3
            elif 360.0 <= dt <= 370.0:
                self.kind_, self.spacing_ = 'months', 12
            else:
                self.kind_, self.spacing_ = 'days', dt
        else:
            t = t.astype(float)
            self.origin_ = float(t.min())
            self.kind_, self.spacing_ = 'numeric', float(np.median(np.diff(t)))
        return self

    def steps(self, times):
        t = np.asarray(times).ravel()
        if self.kind_ == 'months':
            y, m = self._ym(t)
            y0, m0 = self._ym(np.asarray([self.origin_]))
            s = ((y - y0[0]) * 12 + (m - m0[0])) / self.spacing_
        elif self.kind_ == 'days':
            s = self._days(t, self.origin_) / self.spacing_
        else:
            s = (t.astype(float) - self.origin_) / self.spacing_
        s = np.asarray(s, dtype=float)
        r = np.round(s)
        return np.where(np.abs(s - r) < 1e-6, r, s)


class XarrayLIMPipeline:
    """
    Bridge between labelled xarray data and the raw JAX pipelines.

    Handles stacking, ensemble pooling, missing-value removal, area weighting,
    time bookkeeping and metadata restoration.

    Parameters of note
    ------------------
    latitude_weighting : bool
        Multiply by sqrt(cos(phi)) before decomposition and divide it out of the
        forecasts. Defaults to True in flattened mode, where the weighting is
        needed to stop the leading EOFs drifting poleward, and to False in
        spatial mode, where the input to a CNN should be the physical field and
        the weighting belongs in the loss instead (``nn.losses.make_loss``).

    Missing values
    --------------
    In flattened mode a grid point is used only if it is finite at every time
    (and member) of *both* ``da_t0`` and ``da_t1``. At predict time the initial
    field is selected on exactly those points; a NaN among them raises by
    default, or is set to zero anomaly with ``nan_policy='zero'``.

    Time
    ----
    When the time coordinate is datetime-like or numeric, every training sample
    and every initial state is given its position on the time axis (see
    ``TimeAxis``), which time-dependent preprocessors such as a harmonic
    ``Detrender`` need. Ensemble members at the same date share a time step.
    """

    def __init__(self, pipeline):
        self.pipeline = pipeline
        self._spatial_coords = None
        self._spatial_dims = None
        self._ensemble_dim = None
        self._time_dim = "time"
        self._flatten = True
        self._weighter = None
        self._lat_name = "lat"
        self.time_axis_ = None

    # -- weighting ----------------------------------------------------------

    def _build_weighter_flat(self, stacked, lat_name):
        if lat_name not in stacked.coords:
            raise KeyError(
                f"latitude_weighting=True but no coordinate {lat_name!r} survives "
                f"stacking; pass lat_name= or latitude_weighting=False.")
        lats = np.asarray(stacked.coords[lat_name].values, dtype=float)
        return AreaWeighter(weights=cosine_latitude_weights(lats, power=0.5))

    def _apply(self, arr):
        return arr if self._weighter is None else self._weighter.transform(arr)

    def _unapply(self, arr):
        return arr if self._weighter is None else self._weighter.inverse_transform(arr)

    # -- time ---------------------------------------------------------------

    def _fit_time_axis(self, da_t0, da_t1, time_dim):
        try:
            times = np.concatenate([np.asarray(da_t0[time_dim].values).ravel(),
                                    np.asarray(da_t1[time_dim].values).ravel()])
            self.time_axis_ = TimeAxis().fit(times)
        except (KeyError, ValueError, TypeError):
            self.time_axis_ = None

    def _sample_steps(self, stacked, time_dim):
        if self.time_axis_ is None:
            return None
        if "samples" in stacked.dims and time_dim in stacked.coords:
            return self.time_axis_.steps(stacked.coords[time_dim].values)
        return None

    # -- fitting ------------------------------------------------------------

    def _stack_samples(self, da, time_dim, ensemble_dim, trailing):
        if ensemble_dim and ensemble_dim in da.dims:
            return da.stack(samples=(time_dim, ensemble_dim)).transpose("samples", *trailing)
        out = da.rename({time_dim: "samples"})
        out = out.assign_coords({time_dim: ("samples", np.asarray(out["samples"].values))})
        return out.transpose("samples", *trailing)

    def fit(self, da_t0: xr.DataArray, da_t1: xr.DataArray, spatial_dims=("lat", "lon"),
            ensemble_dim=None, time_dim="time", compute_significance=False,
            flatten_spatial=True, latitude_weighting=None, lat_name="lat",
            effective_dof=None):

        spatial_dims = list(spatial_dims)
        self._spatial_dims, self._ensemble_dim, self._flatten = \
            spatial_dims, ensemble_dim, flatten_spatial
        self._lat_name, self._time_dim = lat_name, time_dim

        if latitude_weighting is None:
            latitude_weighting = flatten_spatial
        self._fit_time_axis(da_t0, da_t1, time_dim)

        if self._flatten:
            st0 = da_t0.stack(features=spatial_dims)
            st1 = da_t1.stack(features=spatial_dims)
            other0 = [d for d in st0.dims if d != "features"]
            other1 = [d for d in st1.dims if d != "features"]
            valid = (st0.notnull().all(dim=other0).values &
                     st1.notnull().all(dim=other1).values)
            if not valid.any():
                raise ValueError("No grid point is finite throughout da_t0 and da_t1.")
            st0, st1 = st0.isel(features=valid), st1.isel(features=valid)
            self._spatial_coords = st0.coords["features"]

            self._weighter = (self._build_weighter_flat(st0, lat_name)
                              if latitude_weighting else None)

            st0 = self._stack_samples(st0, time_dim, ensemble_dim, ["features"])
            st1 = self._stack_samples(st1, time_dim, ensemble_dim, ["features"])
            X0 = self._apply(jnp.asarray(st0.data))
            X1 = self._apply(jnp.asarray(st1.data))

        else:
            st0 = self._stack_samples(da_t0, time_dim, ensemble_dim, spatial_dims)
            st1 = self._stack_samples(da_t1, time_dim, ensemble_dim, spatial_dims)

            # Add channel dimension required by CNNs: (samples, lat, lon, 1)
            X0 = jnp.expand_dims(jnp.asarray(st0.data), axis=-1)
            X1 = jnp.expand_dims(jnp.asarray(st1.data), axis=-1)

            if latitude_weighting:
                lat_axis = 1 + list(spatial_dims).index(lat_name)
                self._weighter = AreaWeighter(
                    lat=np.asarray(da_t0.coords[lat_name].values, dtype=float),
                    lat_axis=lat_axis, power=0.5).fit(X0)
            else:
                self._weighter = None
            X0, X1 = self._apply(X0), self._apply(X1)

        kwargs = {"compute_significance": compute_significance}
        if _accepts(self.pipeline.fit, "effective_dof"):
            kwargs["effective_dof"] = effective_dof
        s0, s1 = self._sample_steps(st0, time_dim), self._sample_steps(st1, time_dim)
        if s0 is not None and _accepts(self.pipeline.fit, "t0_steps"):
            kwargs.update(t0_steps=s0, t1_steps=s1)
        self.pipeline.fit(X0, X1, **kwargs)
        return self

    # -- prediction ---------------------------------------------------------

    def _init_time_steps(self, da_init, time_steps):
        if time_steps is not None:
            return np.asarray(time_steps, dtype=float)
        if self.time_axis_ is not None and self._time_dim in da_init.coords:
            t = np.asarray(da_init[self._time_dim].values).ravel()
            if t.size == 1:
                return self.time_axis_.steps(t)
        return None

    def _predict_kwargs(self, steps):
        if steps is not None and _accepts(self.pipeline.predict, "time_steps"):
            return {"time_steps": steps}
        return {}

    def predict(self, da_init: xr.DataArray, lead_times: list, time_steps=None,
                nan_policy="raise"):
        """
        Forecast from one initial field (optionally with an ensemble dimension).

        The initial time is read from a scalar ``time`` coordinate on
        ``da_init`` (as left by ``.isel(time=i)``) or given as ``time_steps``.

        nan_policy : {'raise', 'zero'}
            What to do if the initial field is missing at a grid point that was
            used in training. 'zero' sets it to zero (climatology, if the
            pipeline works on anomalies).
        """
        steps = self._init_time_steps(da_init, time_steps)
        kw = self._predict_kwargs(steps)

        if self._flatten:
            st_init = da_init.stack(features=self._spatial_dims)
            st_init = st_init.sel(features=self._spatial_coords.values)
            has_ens = bool(self._ensemble_dim) and self._ensemble_dim in st_init.dims

            if has_ens:
                st_init = st_init.transpose(self._ensemble_dim, "features")
                ens_coords = st_init.coords[self._ensemble_dim]
            else:
                st_init = st_init.transpose("features")
                st_init = st_init.expand_dims("dummy")

            vals = np.asarray(st_init.values)
            n_bad = int(np.isnan(vals).sum())
            if n_bad:
                if nan_policy == "zero":
                    vals = np.nan_to_num(vals, nan=0.0)
                else:
                    raise ValueError(
                        f"The initial field is missing at {n_bad} grid point(s) that "
                        "were used in training. Fill them, or pass nan_policy='zero'.")

            X_init = self._apply(jnp.asarray(vals))
            predictions = jnp.stack([self.pipeline.predict(X_init, tau, **kw)
                                     for tau in lead_times])
            predictions = self._unapply(predictions)

            if has_ens:
                dims = ["lead_time", self._ensemble_dim, "features"]
                coords = {"lead_time": lead_times, self._ensemble_dim: ens_coords,
                          "features": self._spatial_coords}
            else:
                predictions = predictions.squeeze(axis=1)
                dims, coords = ["lead_time", "features"], \
                    {"lead_time": lead_times, "features": self._spatial_coords}

            da_pred = xr.DataArray(np.asarray(predictions), dims=dims, coords=coords,
                                   name=da_init.name).unstack("features")

        else:
            has_ens = bool(self._ensemble_dim) and self._ensemble_dim in da_init.dims
            if has_ens:
                st_init = da_init.transpose(self._ensemble_dim, *self._spatial_dims)
                ens_coords = st_init.coords[self._ensemble_dim]
            else:
                st_init = da_init.transpose(*self._spatial_dims).expand_dims("dummy")

            X_init = self._apply(jnp.expand_dims(jnp.asarray(st_init.data), axis=-1))
            predictions = jnp.stack([self.pipeline.predict(X_init, tau, **kw)
                                     for tau in lead_times])
            predictions = self._unapply(predictions)

            # Remove channel dimension after prediction
            predictions = predictions.squeeze(axis=-1)

            if has_ens:
                dims = ["lead_time", self._ensemble_dim, *self._spatial_dims]
                coords = {"lead_time": lead_times, self._ensemble_dim: ens_coords}
            else:
                predictions = predictions.squeeze(axis=1)
                dims = ["lead_time", *self._spatial_dims]
                coords = {"lead_time": lead_times}

            for d in self._spatial_dims:
                coords[d] = da_init.coords[d]

            da_pred = xr.DataArray(np.asarray(predictions), dims=dims, coords=coords,
                                   name=da_init.name)

        da_pred.attrs = dict(da_init.attrs)
        return da_pred


# ---------------------------------------------------------------------------
# Multi-field support
# ---------------------------------------------------------------------------

class FieldStacker:
    """
    Reusable stack/unstack for one DataArray.

    Factored out of the pipeline so the multi-field wrappers below can share the
    same missing-value handling, weighting and metadata restoration rather than
    reimplementing it.
    """

    def __init__(self, spatial_dims=("lat", "lon"), time_dim="time",
                 latitude_weighting=True, lat_name="lat"):
        self.spatial_dims = list(spatial_dims)
        self.time_dim = time_dim
        self.latitude_weighting = latitude_weighting
        self.lat_name = lat_name
        self.features_ = None
        self.weighter_ = None
        self.name_ = None
        self.attrs_ = None

    def fit_transform(self, da):
        st = da.stack(features=self.spatial_dims).dropna(dim="features")
        self.features_ = st.coords["features"]
        self.name_, self.attrs_ = da.name, da.attrs

        if self.latitude_weighting:
            lats = np.asarray(st.coords[self.lat_name].values, dtype=float)
            self.weighter_ = AreaWeighter(weights=cosine_latitude_weights(lats, 0.5))

        st = st.transpose(self.time_dim, "features")
        X = jnp.asarray(st.data)
        return X if self.weighter_ is None else self.weighter_.transform(X)

    def transform(self, da):
        st = (da.stack(features=self.spatial_dims)
                .sel(features=self.features_)
                .transpose(self.time_dim, "features"))
        X = jnp.asarray(st.data)
        return X if self.weighter_ is None else self.weighter_.transform(X)

    def to_dataarray(self, arr, lead_dim=None, lead_values=None):
        """Turn a (n, features) or (n_modes, features) array back into a labelled field."""
        arr = np.asarray(arr)
        if self.weighter_ is not None:
            arr = np.asarray(self.weighter_.inverse_transform(jnp.asarray(arr)))
        dim0 = lead_dim or "mode"
        vals = lead_values if lead_values is not None else np.arange(arr.shape[0])
        da = xr.DataArray(arr, dims=[dim0, "features"],
                          coords={dim0: vals, "features": self.features_},
                          name=self.name_)
        return da.unstack("features")


class XarrayMultiField:
    """
    Route several labelled fields into a multi-field estimator.

    Wraps ``CombinedEOF`` (pass a list of variable names and get RMM-style joint
    modes) or ``MaximumCovarianceAnalysis`` (pass exactly two).

    Examples
    --------
    ::

        ceof = XarrayMultiField(CombinedEOF(n_components=4))
        ceof.fit(ds, ["olr", "u850", "u200"])
        rmm = ceof.normalized_pcs(ds)            # (time, 4)
        maps = ceof.patterns()                   # list of DataArrays, one per field
    """

    def __init__(self, estimator, spatial_dims=("lat", "lon"), time_dim="time",
                 latitude_weighting=True, lat_name="lat"):
        self.estimator = estimator
        self._stacker_kwargs = dict(spatial_dims=spatial_dims, time_dim=time_dim,
                                    latitude_weighting=latitude_weighting,
                                    lat_name=lat_name)
        self.stackers_ = []
        self.variables_ = None

    def _as_list(self, data, variables):
        if isinstance(data, xr.Dataset):
            self.variables_ = list(variables or data.data_vars)
            return [data[v] for v in self.variables_]
        das = list(data)
        self.variables_ = list(variables or [d.name for d in das])
        return das

    def fit(self, data, variables=None, **kwargs):
        das = self._as_list(data, variables)
        self.stackers_ = [FieldStacker(**self._stacker_kwargs) for _ in das]
        Xs = [s.fit_transform(d) for s, d in zip(self.stackers_, das)]

        if len(Xs) == 2 and hasattr(self.estimator, "left_patterns_"):
            self.estimator.fit(Xs[0], Xs[1], **kwargs)      # cross-decomposition
        else:
            self.estimator.fit(Xs, **kwargs)                # combined decomposition
        return self

    def _stack_existing(self, data):
        das = self._as_list(data, self.variables_)
        return [s.transform(d) for s, d in zip(self.stackers_, das)]

    def transform(self, data):
        Xs = self._stack_existing(data)
        if len(Xs) == 2 and hasattr(self.estimator, "left_patterns_"):
            return self.estimator.transform(Xs[0], Xs[1])
        return self.estimator.transform(Xs)

    def normalized_pcs(self, data):
        Xs = self._stack_existing(data)
        return self.estimator.normalized_pcs(Xs)

    def patterns(self):
        """Spatial patterns as labelled DataArrays, one per input field."""
        if hasattr(self.estimator, "left_patterns_"):
            mats = [np.asarray(self.estimator.left_patterns_).T,
                    np.asarray(self.estimator.right_patterns_).T]
        else:
            mats = [np.asarray(p) for p in self.estimator.patterns_per_field()]
            mats = [m.reshape(m.shape[0], -1) for m in mats]
        return [s.to_dataarray(m) for s, m in zip(self.stackers_, mats)]


__all__ = ["XarrayLIMPipeline", "FieldStacker", "XarrayMultiField", "TimeAxis"]
