# xFieldDyn
# Author: Jivesh Dixit
"""
Dynamical operators: learn the map from state(t) to state(t + tau).

``LinearInverseModel`` and ``CyclostationaryLIM`` are always importable. ``NeuralInverseModel`` and
``WindowedNeuralInverseModel`` need Flax and Optax, so they load lazily -- a
missing optional dependency raises a clear message instead of breaking
``import xfielddyn.identification`` for people doing purely classical work.
"""

import importlib

from .lim import LinearInverseModel, POP
from .cslim import CyclostationaryLIM, CSLIM
from .forecasters import (RegressorAdapter, as_regressor, RecursiveForecaster, DirectForecaster,
                          PersistenceForecaster, ClimatologyForecaster,
                          DampedPersistenceForecaster)

_LAZY_ATTRS = {
    "NeuralInverseModel": ".neural",
    "WindowedNeuralInverseModel": ".neural",
    "NeuralRegressor": ".neural",
    "default_loss": ".neural",
}

_HINT = (
    "{name} requires Flax and Optax, which are not installed. Run:\n"
    "    pip install flax optax"
)


def __getattr__(name):
    if name in _LAZY_ATTRS:
        try:
            module = importlib.import_module(_LAZY_ATTRS[name], __name__)
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(_HINT.format(name=name)) from exc
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | set(globals()))


__all__ = [
    "LinearInverseModel", "POP", "CyclostationaryLIM", "CSLIM",
    "RegressorAdapter", "as_regressor", "RecursiveForecaster", "DirectForecaster",
    "PersistenceForecaster", "ClimatologyForecaster", "DampedPersistenceForecaster",
    "NeuralInverseModel", "WindowedNeuralInverseModel", "NeuralRegressor", "default_loss",
]
