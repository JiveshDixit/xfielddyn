# xFieldDyn
# Author: Jivesh Dixit
"""
Flax building blocks for spatial climate architectures.

The one non-negotiable idea here is that a latitude-longitude grid is a cylinder,
not a rectangle. A standard ``padding='SAME'`` convolution zero-pads at the
dateline, so the model is told that the atmosphere ends at 180E and that there is
a wall of zeros beyond it. Every convolution then learns a spurious discontinuity
there, which is fatal for anything zonally propagating -- an MJO envelope
crossing the Pacific will visibly break as it reaches the seam. ``CircularConv``
wraps in longitude and replicates at the poles, which is the correct topology.
"""

from typing import Sequence

import jax
import jax.numpy as jnp
import flax.linen as nn


class CircularConv(nn.Module):
    """
    2D convolution with longitude-periodic and latitude-replicated padding.

    Input and output are (batch, lat, lon, channels) and the spatial shape is
    preserved. Use this in place of ``nn.Conv(..., padding='SAME')`` anywhere the
    longitude axis spans the globe.

    Set ``circular_lon=False`` for a regional domain that does not wrap.
    """
    features: int
    kernel_size: Sequence[int] = (3, 3)
    strides: Sequence[int] = (1, 1)
    circular_lon: bool = True
    lat_mode: str = 'edge'
    use_bias: bool = True

    @nn.compact
    def __call__(self, x):
        ph = self.kernel_size[0] // 2
        pw = self.kernel_size[1] // 2

        if ph > 0:
            # Latitude does not wrap: the pole is a boundary, not a seam.
            x = jnp.pad(x, ((0, 0), (ph, ph), (0, 0), (0, 0)), mode=self.lat_mode)
        if pw > 0:
            mode = 'wrap' if self.circular_lon else 'edge'
            x = jnp.pad(x, ((0, 0), (0, 0), (pw, pw), (0, 0)), mode=mode)

        return nn.Conv(features=self.features,
                       kernel_size=tuple(self.kernel_size),
                       strides=tuple(self.strides),
                       padding='VALID',
                       use_bias=self.use_bias)(x)


class ConvBlock(nn.Module):
    """Two circular convolutions with optional group normalisation."""
    features: int
    kernel_size: Sequence[int] = (3, 3)
    circular_lon: bool = True
    use_norm: bool = True

    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = CircularConv(self.features, self.kernel_size,
                             circular_lon=self.circular_lon)(x)
            if self.use_norm:
                groups = min(8, self.features)
                x = nn.GroupNorm(num_groups=groups)(x)
            x = nn.gelu(x)
        return x


class ConvLSTMCell(nn.Module):
    """
    Convolutional LSTM cell over a (batch, lat, lon, channels) state.

    Gates are computed with a circular convolution on the concatenated input and
    hidden state, so memory propagates across the dateline as it should.
    """
    features: int
    kernel_size: Sequence[int] = (3, 3)
    circular_lon: bool = True
    forget_bias: float = 1.0

    @nn.compact
    def __call__(self, carry, x):
        h, c = carry
        z = CircularConv(4 * self.features, self.kernel_size,
                         circular_lon=self.circular_lon)(
            jnp.concatenate([x, h], axis=-1))
        i, f, g, o = jnp.split(z, 4, axis=-1)

        i = nn.sigmoid(i)
        # The forget-gate bias keeps the cell state alive early in training,
        # which matters when the signal you want spans dozens of timesteps.
        f = nn.sigmoid(f + self.forget_bias)
        c = f * c + i * jnp.tanh(g)
        h = nn.sigmoid(o) * jnp.tanh(c)
        return (h, c), h

    @staticmethod
    def init_carry(batch, lat, lon, features, dtype=jnp.float32):
        zeros = jnp.zeros((batch, lat, lon, features), dtype=dtype)
        return (zeros, zeros)


class ConvLSTMNet(nn.Module):
    """
    Stacked ConvLSTM that maps a sequence of maps to the next map.

    Input  : (batch, time, lat, lon, channels)
    Output : (batch, lat, lon, out_channels)

    Pair with ``identification.neural.WindowedNeuralInverseModel``, which keeps a
    sliding window of past states as the autoregressive carry. A plain
    ``NeuralInverseModel`` will not work with this network, because its carry is
    a single state and this architecture needs history -- which is the whole
    reason to use it over a CNN.
    """
    features: Sequence[int] = (32, 32)
    kernel_size: Sequence[int] = (3, 3)
    out_channels: int = 1
    circular_lon: bool = True

    @nn.compact
    def __call__(self, x):
        batch, n_time, n_lat, n_lon, _ = x.shape

        cells = [ConvLSTMCell(f, self.kernel_size, circular_lon=self.circular_lon)
                 for f in self.features]
        carries = [ConvLSTMCell.init_carry(batch, n_lat, n_lon, f, x.dtype)
                   for f in self.features]

        for t in range(n_time):
            inp = x[:, t]
            for li, cell in enumerate(cells):
                carries[li], inp = cell(carries[li], inp)

        h = carries[-1][0]
        return CircularConv(self.out_channels, (1, 1),
                            circular_lon=self.circular_lon)(h)


class SpatialUNet(nn.Module):
    """
    Shape-preserving U-Net over (batch, lat, lon, channels).

    Downsampling is average pooling with 'SAME' padding and upsampling is an
    explicit resize back to each skip connection's exact shape, so the grid
    dimensions do not have to be divisible by 2**depth -- real climate grids
    rarely are, and cropping to make them divisible throws away the domain edges.

    The multi-scale receptive field is the point: a plain stack of 3x3
    convolutions needs impractical depth before a grid point can see a
    planetary-scale circulation anomaly, whereas the coarsest U-Net level sees
    the whole basin in a single kernel.
    """
    features: Sequence[int] = (32, 64, 128)
    out_channels: int = 1
    kernel_size: Sequence[int] = (3, 3)
    circular_lon: bool = True
    use_norm: bool = True

    @nn.compact
    def __call__(self, x):
        skips = []

        for f in self.features[:-1]:
            x = ConvBlock(f, self.kernel_size, self.circular_lon, self.use_norm)(x)
            skips.append(x)
            x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2), padding='SAME')

        x = ConvBlock(self.features[-1], self.kernel_size,
                      self.circular_lon, self.use_norm)(x)

        for f, skip in zip(reversed(self.features[:-1]), reversed(skips)):
            x = jax.image.resize(
                x, (x.shape[0], skip.shape[1], skip.shape[2], x.shape[3]),
                method='bilinear')
            x = jnp.concatenate([x, skip], axis=-1)
            x = ConvBlock(f, self.kernel_size, self.circular_lon, self.use_norm)(x)

        return CircularConv(self.out_channels, (1, 1),
                            circular_lon=self.circular_lon)(x)


class ResidualWrapper(nn.Module):
    """
    Learn the tendency rather than the next state: out = x + net(x).

    For short forecast lags the next state is overwhelmingly the current state,
    so a network predicting it directly spends most of its capacity learning the
    identity map. Predicting the increment makes persistence the free baseline
    and devotes the parameters to the part that is actually hard. It also keeps
    autoregressive rollouts far more stable.
    """
    network: nn.Module

    @nn.compact
    def __call__(self, x):
        delta = self.network(x)
        if delta.shape != x.shape:
            raise ValueError(
                f"ResidualWrapper needs matching shapes; network returned "
                f"{delta.shape} for input {x.shape}.")
        return x + delta


__all__ = ["CircularConv", "ConvBlock", "ConvLSTMCell", "ConvLSTMNet",
           "SpatialUNet", "ResidualWrapper"]
