<!-- xFieldDyn | Author: Jivesh Dixit -->

# Machine-learning forecasters

Any learner can stand in for the LIM, from a random forest to a U-Net,
because every model in xFieldDyn has the same `fit` / `predict(X, lead)`
interface. That is what makes the comparisons on the
[evaluation](evaluation.md) page possible.

This page needs scikit-learn, and for the later sections XGBoost, LightGBM,
Flax and Optax:

```bash
pip install "xfielddyn[ml,boost,nn]"
```

The examples use a three-variable linear system whose true forecasts are
known:

```python
import numpy as np
import xfielddyn as xf

rng = np.random.default_rng(0)
A = np.array([[0.8, 0.3, 0.0],
              [-0.3, 0.8, 0.0],
              [0.0, 0.0, 0.6]])
Z = np.zeros((1500, 3))
for t in range(1, 1500):
    Z[t] = A @ Z[t - 1] + 0.5 * rng.standard_normal(3)

train, test = Z[:1200], Z[1200:]

def rmse(model, lead):
    pred = np.asarray(model.predict(test[:-lead], lead))
    return float(np.sqrt(((pred - test[lead:]) ** 2).mean()))
```

## Any regressor, any shape

{class}`~xfielddyn.RegressorAdapter` makes a scikit-learn-style regressor
accept N-dimensional inputs and outputs. Estimators with native multi-output
support (random forests, XGBoost) are used as they are; others get one clone
per output.

```python
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

for est in [RandomForestRegressor(n_estimators=100, random_state=0),
            GradientBoostingRegressor(random_state=0),
            XGBRegressor(n_estimators=100, verbosity=0),
            LGBMRegressor(n_estimators=100, verbose=-1)]:
    adapter = xf.RegressorAdapter(est).fit(train[:-1], train[1:])
    print(f"{type(est).__name__:27s} {adapter.mode_}")
```

## Recursive and direct forecasting

There are two ways to forecast several steps ahead with a regressor.

{class}`~xfielddyn.RecursiveForecaster` learns one step and feeds its own
output back in. One model serves all leads, but errors compound.

{class}`~xfielddyn.DirectForecaster` trains a separate model for every lead
on pairs (x(t), x(t + lead)). Nothing compounds, but each lead needs its own
model and only the leads it was trained for can be forecast.

```python
recursive = xf.RecursiveForecaster(
    XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, verbosity=0)
).fit_series(train)

direct = xf.DirectForecaster(
    LGBMRegressor(n_estimators=200, verbose=-1), leads=[1, 3, 6]
).fit_series(train)

for lead in (1, 3, 6):
    truth = np.sqrt(((test[:-lead] @ np.linalg.matrix_power(A, lead).T - test[lead:]) ** 2).mean())
    print(f"lead {lead}: recursive {rmse(recursive, lead):.3f}  "
          f"direct {rmse(direct, lead):.3f}  true model {truth:.3f}")
```

Both forecasters fit inside a {class}`~xfielddyn.LIMPipeline` in place of the
LIM, so a tree ensemble can work on the leading PCs of a field:

```python
field = Z @ rng.standard_normal((3, 50))                 # a 50-point "field"
pipe = xf.LIMPipeline(
    xf.PCA(n_components=3),
    xf.DirectForecaster(RandomForestRegressor(n_estimators=100, random_state=0), leads=[1, 3]),
)
pipe.fit_series(field[:1200])
print(np.asarray(pipe.predict(field[1200:1210], 3)).shape)
```

## Baselines

Every skill claim should be measured against these. They have the same
interface, so they enter a comparison like any other model.

```python
baselines = {
    "persistence": xf.PersistenceForecaster(),
    "climatology": xf.ClimatologyForecaster().fit_series(train),
    "damped persistence": xf.DampedPersistenceForecaster().fit_series(train),
}
for name, model in baselines.items():
    print(f"{name:20s}", [round(rmse(model, lead), 3) for lead in (1, 3, 6)])
```

## Neural networks: bring your own architecture

{class}`~xfielddyn.NeuralInverseModel` wraps any `flax.linen.Module` whose
output has the same shape as its input, and forecasts by feeding the output
back in. The network below predicts the increment (a residual connection), and
uses dropout. A `train` argument on the module is detected and set to `True`
during training and `False` at inference.

```python
import flax.linen as nn
import optax

class ResidualMLP(nn.Module):
    hidden: int = 64

    @nn.compact
    def __call__(self, x, train: bool = False):
        h = nn.relu(nn.Dense(self.hidden)(x))
        h = nn.Dropout(0.1, deterministic=not train)(h)
        return x + nn.Dense(x.shape[-1])(h)

net = xf.NeuralInverseModel(
    ResidualMLP(),
    optax.adam(1e-3),
    epochs=200,
    batch_size=64,
    rollout=2,                  # train through two unrolled steps
    validation_fraction=0.2,    # hold out the most recent 20% of pairs
    validation_gap=10,          # discard 10 pairs between training and validation
    patience=20,                # stop after 20 epochs without improvement
)
net.fit_series(train)

print("epochs run:", len(net.history_), " best epoch:", net.best_epoch_)
print("RMSE:", [round(rmse(net, lead), 3) for lead in (1, 3, 6)])
```

With `rollout=1` the network never sees its own output during training, so a
small one-step bias can compound freely in a long forecast. Training through a
few unrolled steps usually makes forecasts more stable; it is worth measuring
for your problem. The best epoch's parameters are restored after early
stopping (`restore_best=True` by default).

Learning-rate schedules, weight decay and gradient clipping go in the Optax
optimizer, for example
`optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(1e-3, weight_decay=1e-4))`.

Save and reload a trained model:

```python
import os, tempfile

path = os.path.join(tempfile.mkdtemp(), "mlp.msgpack")
net.save(path)
reloaded = xf.NeuralInverseModel(ResidualMLP(), optax.adam(1e-3)).load(path, train[:1])
print(np.allclose(np.asarray(net.predict(test[:5], 3)), np.asarray(reloaded.predict(test[:5], 3))))
```

## Spatial architectures

`xfielddyn.nn` provides building blocks for gridded fields:
{class}`~xfielddyn.nn.CircularConv` (periodic in longitude),
{class}`~xfielddyn.nn.SpatialUNet`, {class}`~xfielddyn.nn.ConvLSTMNet`,
{class}`~xfielddyn.nn.ResidualWrapper` and latitude-weighted losses from
{func}`~xfielddyn.nn.make_loss`. Inputs are `(batch, lat, lon, channels)`.

The example field is an eastward-travelling wave on a small grid:

```python
import xfielddyn.nn as xnn

n_t, n_lat, n_lon = 400, 8, 16
lat = np.linspace(-20, 20, n_lat)
jj, ii = np.meshgrid(np.arange(n_lat), np.arange(n_lon), indexing="ij")
F = np.stack([np.sin(2 * np.pi * (ii / n_lon - t / 40)) * np.exp(-((jj - n_lat / 2) / 3) ** 2)
              for t in range(n_t)])[..., None]
F = (F + 0.1 * rng.standard_normal(F.shape)).astype(np.float32)
```

A U-Net that predicts the increment, trained with an area-weighted loss
(unweighted MSE gives the poles as much weight as the tropics):

```python
unet = xf.NeuralInverseModel(
    xnn.ResidualWrapper(xnn.SpatialUNet(features=(8, 16), out_channels=1, circular_lon=True)),
    optax.adam(1e-3),
    loss_fn=xnn.make_loss("mse", lat=lat),
    epochs=5,
)
unet.fit_series(F[:300])
print(np.asarray(unet.predict(F[300:302], 3)).shape)       # (2, 8, 16, 1)
```

The grid does not need to be divisible by powers of two; the U-Net resizes
back to each skip connection's exact shape.

Architectures that need history, such as an LSTM or ConvLSTM, use
{class}`~xfielddyn.WindowedNeuralInverseModel`. It maps the last `window`
states, `(batch, window, lat, lon, channels)`, to the next one and keeps a
sliding window during autoregression.

```python
convlstm = xf.WindowedNeuralInverseModel(
    xnn.ConvLSTMNet(features=(8,), out_channels=1),
    optax.adam(3e-3),
    window=4,
    epochs=5,
)
convlstm.fit_trajectory(F[:300])
print(np.asarray(convlstm.predict(F[296:300][None], 5)).shape)   # one 5-step forecast
```

Epoch counts here are kept tiny so the page runs quickly; real training needs
far more, and a GPU.

## Networks as regressors

When the predictors differ from the target (SST in, rainfall out; a coarse
grid in, a fine grid out; a field in, an index out), use
{class}`~xfielddyn.NeuralRegressor`. It has scikit-learn-style `fit(X, Y)` and
`predict(X)`, so it also works inside {class}`~xfielddyn.DirectForecaster`
and the [evaluation](evaluation.md) functions.

```python
class FieldToIndex(nn.Module):
    @nn.compact
    def __call__(self, x):
        h = nn.relu(nn.Conv(8, (3, 3))(x))
        return nn.Dense(1)(h.mean(axis=(1, 2)))

index = F[:, :, :4, 0].mean(axis=(1, 2))[:, None]      # western-box average
reg = xf.NeuralRegressor(FieldToIndex(), optax.adam(3e-3), epochs=20).fit(F[:300], index[:300])
print(np.asarray(reg.predict(F[300:])).shape)
```
