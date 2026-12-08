# xFieldDyn
# Author: Jivesh Dixit
"""
Flax building blocks for spatial climate architectures.

Requires Flax and Optax (``pip install flax optax``).

``CircularConv`` and the latitude-weighted losses are the climate-specific parts
-- a lat-lon grid is a cylinder, and a loss should be an area average. The
finished architectures (``ConvLSTMNet``, ``SpatialUNet``) are provided as working
starting points; the wrapper in ``identification.neural`` accepts any
``flax.linen.Module`` whose output shape matches its input, so bringing your own
is the expected workflow.
"""

try:
    import flax as _flax  # noqa: F401
    import optax as _optax  # noqa: F401
except ImportError as exc:  # pragma: no cover - environment dependent
    raise ImportError(
        "xfielddyn.nn requires Flax and Optax, which are not installed. Run:\n"
        "    pip install flax optax"
    ) from exc

from .layers import (
    CircularConv,
    ConvBlock,
    ConvLSTMCell,
    ConvLSTMNet,
    SpatialUNet,
    ResidualWrapper,
)
from .losses import (
    latitude_weights,
    weighted_mse,
    weighted_mae,
    weighted_huber,
    variance_penalised_mse,
    make_loss,
)

__all__ = [
    # layers
    "CircularConv", "ConvBlock", "ConvLSTMCell", "ConvLSTMNet",
    "SpatialUNet", "ResidualWrapper",
    # losses
    "latitude_weights", "weighted_mse", "weighted_mae", "weighted_huber",
    "variance_penalised_mse", "make_loss",
]
