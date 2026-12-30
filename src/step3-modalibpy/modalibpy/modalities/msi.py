from typing import Optional

import numpy as np

from .base import BaseModality, MultimodalData


class MSIModality(BaseModality):

    def __init__(self, *args, **kwargs) -> None:
        BaseModality.__init__(self, *args, kernel='rbf', **kwargs)
        self.mu: Optional[np.ndarray] = None
        self.sigma: Optional[np.ndarray] = None

    def preprocess(self, data: MultimodalData, fit: bool = True) -> None:
        pass

    def process(self, data: MultimodalData, y: Optional[np.ndarray] = None, fit: bool = True) -> np.ndarray:

        # The first column is the MSI score
        X = np.asarray(data['MSI features'], dtype=float)[:, :1]

        # 95th percentile and median absolute deviation of the training controls
        if fit:
            reference = (y == 0) if y is not None else np.ones(len(X), dtype=bool)
            X_ref = X[reference]
            self.mu = np.quantile(X_ref, 0.95, axis=0)
            self.sigma = 1.4826 * np.median(np.abs(X_ref - np.median(X_ref, axis=0)), axis=0) + 1e-9

        # MSS cancers have the same scores as controls: only keep the excess over the 95th percentile
        return np.clip((X - self.mu) / self.sigma, 0, None)
