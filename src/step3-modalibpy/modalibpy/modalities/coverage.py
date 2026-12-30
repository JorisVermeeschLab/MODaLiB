from typing import Optional

import numpy as np

from .base import BaseModality, MultimodalData
from ..pipeline.fs import FeatureSelector


class CoverageModality(BaseModality):

    def __init__(self, *args, caff: bool = False, **kwargs) -> None:
        BaseModality.__init__(self, *args, kernel='rbf', **kwargs)
        self.fs: FeatureSelector = FeatureSelector(n_min=50, n_max=500)
        self.use_caff: bool = caff

    @property
    def key(self) -> str:
        return 'CAFF (preprocessed)' if self.use_caff else 'Coverage profiles (preprocessed)'

    def preprocess(self, data: MultimodalData, fit: bool = True) -> None:

        if (self.key in data) and self.cache:
            return None

        X = np.array(data['CAFF'] if self.use_caff else data['Coverage'], dtype=float)

        # Smoothing using a moving average (window size = 20)
        winsize = 20
        mid_winsize = winsize // 2
        Y = np.cumsum(X, axis=1)
        X[:, mid_winsize:-mid_winsize] = (Y[:, winsize:] - Y[:, :-winsize]) / winsize

        # Correct for the sequencing depth using the median
        medians = np.median(X, axis=1)[:, np.newaxis]
        medians[medians == 0] = 1
        X = X / medians

        self.save(data, self.key, X)

    def process(self, data: MultimodalData, y: Optional[np.ndarray] = None, fit: bool = True) -> np.ndarray:

        X = self.load(data, self.key)

        # Feature selection
        if fit:
            X = self.fs.fit_transform(X, y)
        else:
            X = self.fs.transform(X)

        return X


class CAFFModality(CoverageModality):

    def __init__(self, *args, **kwargs) -> None:
        CoverageModality.__init__(self, *args, caff=True, **kwargs)
