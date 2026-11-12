import numpy as np
from sklearn.cluster import KMeans


class KMeansOutdoor:
    """
    Assumes that light values come from distinct clusters, which arise from being indoors
    or outdoors. Either fits a model per participant, which assumes that clusters are relative
    to each participant, or fits a single model to all participants, which assumes that clusters
    are independent of the participant.

    A failure case of the per participant model is that if you test it on a small amount of data from
    a new participant which does not have enough data, then the model will not be properly calibrated.

    We assume that the cluster with the highest mean light value is the outdoor cluster.
    """

    def __init__(
        self,
        n_clusters: int = 4,
        per_participant: bool = False,
        mode_window_size: int | None = 5,
        n_init: int = 10,
        tol: float = 1e-4,
        max_iter: int = 300,
        algorithm: str = "lloyd",
    ):
        self.n_clusters = n_clusters
        self.per_participant = per_participant
        self.mode_window_size = mode_window_size
        self.n_init = n_init
        self.tol = tol
        self.max_iter = max_iter
        self.algorithm = algorithm

        self.global_kmeans = None

    def _init_kmeans(self):
        return KMeans(
            n_clusters=self.n_clusters,
            n_init=self.n_init,
            tol=self.tol,
            max_iter=self.max_iter,
            algorithm=self.algorithm,
        )

    def fit(
        self,
        light: np.ndarray,
    ):
        # check that light is 1D
        if light.ndim != 1:
            raise ValueError("Light values must be 1D.")

        if self.per_participant:
            return self
        # Fit a model to all participants
        self.global_kmeans = self._init_kmeans()
        # Expand dims
        light = light[:, None]
        self.global_kmeans.fit(light)
        return self

    def predict(self, light: np.ndarray, ids: np.ndarray):
        # check that light is 1D
        if light.ndim != 1:
            raise ValueError("Light values must be 1D.")

        if self.per_participant:
            y_pred = self.predict_per_partipant(light, ids)
        else:
            y_pred = self.predict_global(light)
        return y_pred

    def predict_global(self, light: np.ndarray):
        """
        Fit the k-means classifier to all the participants and then predict the outdoor label
        """
        if self.global_kmeans is None:
            raise ValueError("Model has not been trained yet.")

        light = light[:, None]
        yc = self.global_kmeans.predict(light)
        max_id = np.argmax(self.global_kmeans.cluster_centers_)
        y = (yc == max_id).astype("int")
        return y

    def predict_per_partipant(self, light: np.ndarray, ids: np.ndarray):
        """
        Fit a separate k-means classifier to each participant and then predict the outdoor label
        """
        uni_ids = np.unique(ids)
        y = np.zeros_like(light)

        for i, pid in enumerate(uni_ids):
            idx = ids == pid
            x = light[idx]
            kmeans = self._init_kmeans()
            x = x[:, None]
            yc = kmeans.fit_predict(x)
            max_id = np.argmax(kmeans.cluster_centers_)
            y[idx] = (yc == max_id).astype("int")
        return y
