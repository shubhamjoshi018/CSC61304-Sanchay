"""Reusable, leakage-safe transformers for the term-deposit lead-scoring pipeline.

They live in a module (not in notebook cells) so that the pickled pipeline can be
loaded by the web application as well as by the notebook.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, OneToOneFeatureMixin, TransformerMixin, clone
from sklearn.neighbors import NearestNeighbors

# Removed before modelling:
#   duration     - only known after the call has ended (target leakage)
#   pdays        - 96% sentinel value 999; replaced by `prev_contacted`
#   emp.var.rate - r = 0.97 with euribor3m (redundant)
#   campaign     - right-skewed count; replaced by its log, `contact_fatigue`
DROPPED = ["duration", "pdays", "emp.var.rate", "campaign"]


class DomainFeatures(TransformerMixin, BaseEstimator):
    """Add banking-domain features and drop leaking or redundant columns.

    Stateless: every value is computed from its own row only.
    """

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.copy()
        X["prev_contacted"] = (X["pdays"] != 999).astype(int)
        X["life_stage"] = pd.cut(
            X["age"], [0, 25, 59, 200], labels=["youth", "working", "senior"]
        ).astype(object)
        X["loan_burden"] = (X["housing"] == "yes").astype(int) + (X["loan"] == "yes").astype(int)
        X["contact_fatigue"] = np.log1p(X["campaign"])
        return X.drop(columns=[c for c in DROPPED if c in X.columns])


class IQRClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Winsorise numeric columns at Q1 - k*IQR and Q3 + k*IQR learned on the training fold."""

    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        self.low_, self.high_ = q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


class SMOTEClassifier(ClassifierMixin, BaseEstimator):
    """Oversample the minority class with SMOTE inside `fit` only, then fit `estimator`.

    Validation and test rows never pass through the resampler, so no synthetic
    neighbour of a held-out customer can leak into training.
    """

    def __init__(self, estimator, k=5, random_state=42):
        self.estimator, self.k, self.random_state = estimator, k, random_state

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        minority = X[y == 1]
        n_new = int((y == 0).sum() - len(minority))
        neighbours = NearestNeighbors(n_neighbors=self.k + 1).fit(minority)
        idx = neighbours.kneighbors(minority, return_distance=False)[:, 1:]
        base = rng.integers(0, len(minority), n_new)
        mate = idx[base, rng.integers(0, self.k, n_new)]
        synthetic = minority[base] + rng.random((n_new, 1)) * (minority[mate] - minority[base])
        self.estimator_ = clone(self.estimator).fit(
            np.vstack([X, synthetic]), np.concatenate([y, np.ones(n_new, dtype=int)])
        )
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X, dtype=float))
