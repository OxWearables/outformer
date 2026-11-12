import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


class RFOutdoor:
    """
    Random forest classifier for outdoor/indoor classification.
    Normalises each input channel independently, and then applies a random forest classifier.
    """

    def __init__(
        self,
        standard_scaler: bool = True,
        n_estimators: int = 100,
        criterion: str = "gini",
        max_depth: int = 20,  # Limit the depth of the tree
        min_samples_leaf: (
            float | int
        ) = 0.05,  # Each leaf should have at least 5% of the samples
        max_features: str = "sqrt",
        class_weight: str | None = "balanced_subsample",
        n_jobs: int = 20,
    ):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.class_weight = class_weight
        self.n_jobs = n_jobs

        self.standard_scaler = None
        if standard_scaler:
            self.standard_scaler = StandardScaler()

        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            criterion=self.criterion,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            class_weight=self.class_weight,
            n_jobs=self.n_jobs,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ):
        assert (
            np.unique(y).size == 2
        ), "Y must be binary - maybe you have not dropped missing labels"

        assert X.ndim <= 2, "X must be 1 or 2 dimensional"

        # If features are 1D, expand dims
        if X.ndim == 1:
            X = X[:, None]

        if self.standard_scaler:
            X = self.standard_scaler.fit_transform(X)

        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray):
        assert X.ndim <= 2, "X must be 1 or 2 dimensional"

        if X.ndim == 1:
            X = X[:, None]

        if self.standard_scaler:
            X = self.standard_scaler.transform(X)

        y_pred = self.model.predict(X)

        return y_pred
