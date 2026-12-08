.. xFieldDyn | Author: Jivesh Dixit

Preprocessing
=============

Seasonal-cycle and trend removal, area weighting, scaling and lagged embedding. Every transformer flattens N-dimensional input to 2-D internally and restores the shape on return.

.. currentmodule:: xfielddyn

.. autosummary::
   :toctree: generated
   :nosignatures:

   Detrender
   HindcastClimatology
   AreaWeighter
   cosine_latitude_weights
   LaggedEmbedder
   StandardScaler
   MinMaxScaler
   PercentileScaler
   RobustScaler
   BaseScaler
   make_scaler
