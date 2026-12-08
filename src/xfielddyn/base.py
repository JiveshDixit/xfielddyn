# xFieldDyn
# Author: Jivesh Dixit
from abc import ABC, abstractmethod


class BaseEstimator(ABC):
    """Root of the estimator hierarchy. Fitted attributes end with a trailing underscore."""
    pass


class BaseDecomposition(BaseEstimator):
    """Single-field decomposition: (samples, features) -> (samples, n_components)."""

    @abstractmethod
    def fit(self, X): pass

    @abstractmethod
    def transform(self, X): pass

    @abstractmethod
    def inverse_transform(self, X_reduced): pass

    def fit_transform(self, X, **kwargs):
        return self.fit(X, **kwargs).transform(X)


class BaseCrossDecomposition(BaseEstimator):
    """
    Two-field decomposition (MCA, CCA-like methods).

    Unlike BaseDecomposition these consume a *pair* of fields sharing a sample
    axis and produce a pair of pattern sets. They are deliberately NOT drop-in
    replacements for the decomposition slot of LIMPipeline, which expects a
    single-field interface.
    """

    @abstractmethod
    def fit(self, X, Y): pass

    @abstractmethod
    def transform(self, X, Y): pass


class BaseIdentification(BaseEstimator):
    """Dynamical operator: learns the map from state(t) to state(t+tau)."""

    @abstractmethod
    def fit(self, X_t0, X_t1): pass

    @abstractmethod
    def predict(self, X_init, lead_time): pass


class BaseFilter(BaseEstimator):
    """
    Temporal filter applied along axis 0 (the sample/time axis).

    Implementations expose `.weights_` when they are FIR (and therefore
    XLA-compilable) or set `.is_fir = False` when they are recursive and must
    run on host via SciPy.
    """
    is_fir = True

    @abstractmethod
    def apply(self, X): pass

    def __call__(self, X):
        return self.apply(X)
