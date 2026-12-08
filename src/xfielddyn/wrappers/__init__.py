# xFieldDyn
# Author: Jivesh Dixit
"""
Bridges between labelled xarray data and the raw JAX pipelines.

``XarrayLIMPipeline`` handles a single field: stacking, ensemble pooling,
missing-value removal, area weighting and metadata restoration.
``XarrayMultiField`` routes a Dataset into ``CombinedEOF`` or ``MCA``.
``FieldStacker`` is the reusable stack/unstack primitive underneath.
"""

from .xarray_utils import XarrayLIMPipeline, FieldStacker, XarrayMultiField, TimeAxis

__all__ = ["XarrayLIMPipeline", "FieldStacker", "XarrayMultiField", "TimeAxis"]
