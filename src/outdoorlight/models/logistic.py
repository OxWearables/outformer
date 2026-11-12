from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class LogisticOutdoor:
    """
    Assumes that light values come from distinct clusters, which arise from being indoors
    or outdoors. Tries to find a threshold that separates the two clusters, which makes the assumption
    that this boundary applies to all participants.
    """

    def __init__(
        self,
        standard_scaler: bool = True,
        decision_threshold: float | None = None,
        interactions: bool = False,
        penalty: str = "l2",
        dual: bool = False,
        tol: float = 1e-4,
        C: float = 1.0,
        fit_intercept: bool = True,
        intercept_scaling: float = 1,
        solver: str = "lbfgs",
        max_iter: int = 100,
        l1_ratio: float | None = None,
    ):
        self.decision_threshold = decision_threshold
        self.interactions = interactions
        self.penalty = penalty
        self.dual = dual
        self.tol = tol
        self.C = C
        self.fit_intercept = fit_intercept
        self.intercept_scaling = intercept_scaling
        self.solver = solver
        self.max_iter = max_iter
        self.l1_ratio = l1_ratio

        self.model = LogisticRegression(
            penalty=self.penalty,
            dual=self.dual,
            tol=self.tol,
            C=self.C,
            fit_intercept=self.fit_intercept,
            intercept_scaling=self.intercept_scaling,
            solver=self.solver,
            max_iter=self.max_iter,
            l1_ratio=self.l1_ratio,
        )

        self.standard_scaler = None
        if standard_scaler:
            self.standard_scaler = StandardScaler()

        if self.interactions:
            self.poly_feats = PolynomialFeatures(
                interaction_only=True, include_bias=False
            )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ):
        """
        Fit the logistic regression model to X features predicting a binary outcome y.

        X is either a 2D array, (N, F) or 1D array, (N,) in,which case we will add a dimension, (N, 1).
        """
        assert (
            np.unique(y).size == 2
        ), "Y must be binary - maybe you have not dropped missing labels"

        assert X.ndim <= 2, "X must be 1 or 2 dimensional"

        # If features are 1D, expand dims
        if X.ndim == 1:
            X = X[:, None]

        if self.standard_scaler:
            X = self.standard_scaler.fit_transform(X)

        if self.interactions:
            X = self.poly_feats.fit_transform(X)

        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray):
        """
        Predict the binary outcome.
        """
        assert X.ndim <= 2, "X must be 1 or 2 dimensional"

        if X.ndim == 1:
            X = X[:, None]

        if self.standard_scaler:
            X = self.standard_scaler.transform(X)

        if self.interactions:
            X = self.poly_feats.fit_transform(X)

        y_pred = self.model.predict(X)

        return y_pred
