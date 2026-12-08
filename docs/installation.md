<!-- xFieldDyn | Author: Jivesh Dixit -->

# Installation

xFieldDyn needs Python 3.11 or newer and runs on Linux and macOS.

## From PyPI

```bash
pip install xfielddyn
```

This installs the core: NumPy, SciPy, JAX (CPU), xarray and pandas. The
optional parts load their libraries only when you use them, so install the ones
you need:

```bash
pip install "xfielddyn[nn]"       # Flax and Optax, for the neural models and xfielddyn.nn
pip install "xfielddyn[ml]"       # scikit-learn and Optuna, for regressors and tuning
pip install "xfielddyn[boost]"    # XGBoost and LightGBM
pip install "xfielddyn[all]"      # everything above, plus cftime
```

## From conda-forge

```bash
conda install -c conda-forge xfielddyn
```

The conda package has the same core dependencies. Install Flax, Optax,
scikit-learn, XGBoost or LightGBM from conda-forge alongside it as needed.

## GPU

xFieldDyn uses whatever JAX backend is installed. For an NVIDIA GPU, install
the CUDA build of JAX following the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html),
for example:

```bash
pip install -U "jax[cuda12]"
```

Then check that JAX sees the device:

```python
import jax
print(jax.devices())
```

## Windows

JAX on native Windows is experimental and conda-forge does not build `jaxlib`
for Windows. Use WSL2, where the Linux instructions above apply unchanged.

## From source

```bash
git clone https://github.com/JiveshDixit/xfielddyn
cd xfielddyn
pip install -e ".[test,nn,ml]"
pytest
```

The test suite compares each method against an independent reference (SciPy,
scikit-learn, a published algorithm) or a synthetic system with a known answer.

## Double precision

JAX computes in single precision by default. Covariance estimates and matrix
logarithms in the linear methods are more accurate in double precision, which
you can switch on at the start of a session:

```python
import jax
jax.config.update("jax_enable_x64", True)
```
