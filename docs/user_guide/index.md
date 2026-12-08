<!-- xFieldDyn | Author: Jivesh Dixit -->

# User guide

The guide walks through the package by task. Every code block runs as written
on synthetic data defined on the same page, so you can copy a page into a
notebook and run it top to bottom.

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} Conventions
:link: conventions
:link-type: doc

Array layout, time steps, precision and fitted attributes.
:::

:::{grid-item-card} Preprocessing
:link: preprocessing
:link-type: doc

Seasonal cycle, trends, area weights, scalers and hindcast climatology.
:::

:::{grid-item-card} Decompositions
:link: decomposition
:link-type: doc

EOFs with North's rule, rotated, combined and complex EOFs, MCA and CCA.
:::

:::{grid-item-card} Linear inverse models
:link: lim
:link-type: doc

Eigenmodes, optimal growth, the tau test and the cyclostationary LIM.
:::

:::{grid-item-card} Machine-learning forecasters
:link: machine_learning
:link-type: doc

Tree ensembles and Flax networks, recursive and direct forecasting.
:::

:::{grid-item-card} Evaluation
:link: evaluation
:link-type: doc

Leak-free splits, model comparison, ablation, tuning and significance.
:::

:::{grid-item-card} Working with xarray
:link: xarray
:link-type: doc

Labelled fields, ensembles, missing values and multi-field analysis.
:::

:::{grid-item-card} Diagnostics
:link: diagnostics
:link-type: doc

Filters, spectra, regression maps with field significance, NLLE.
:::
::::

```{toctree}
:hidden:

conventions
preprocessing
decomposition
lim
machine_learning
evaluation
xarray
diagnostics
```
