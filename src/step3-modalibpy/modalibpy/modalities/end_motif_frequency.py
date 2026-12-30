from typing import Optional

import numpy as np
from sklearn.preprocessing import RobustScaler

from .base import BaseModality, MultimodalData
from ..end_motifs import *


class EndMotifFrequencyModality(BaseModality):

    # Features: SEMFaR score ("semfar"), or frequencies of the 256 motifs ("profile", more sensitive to batch effects)
    def __init__(self, *args, features: str = 'semfar', **kwargs) -> None:
        assert features in ('semfar', 'profile'), features
        kernel = 'rbf' if (features == 'semfar') else 'chi2'
        BaseModality.__init__(self, *args, kernel=kernel, **kwargs)
        self.features: str = features

        # No clipping of a single score, otherwise the most abnormal samples could not be distinguished
        if features == 'semfar':
            self.reference_clip = np.inf

        self.scaler: RobustScaler = RobustScaler()

    def preprocess(self, data: MultimodalData, fit: bool = True) -> None:

        if ('End motif frequencies (preprocessed)' in data) and self.cache:
            return None

        if 'End motifs (one strand)' in data:
            counts = data['End motifs (one strand)']
        else:
            counts = data['End-motif probability (5 prime)']
        counts = np.clip(counts, 0.1, None) 

        X = counts / np.sum(counts, axis=1)[:, np.newaxis]

        self.save(data, 'End motif frequencies (preprocessed)', X)

    def process(self, data: MultimodalData, y: Optional[np.ndarray] = None, fit: bool = True) -> np.ndarray:
        X = self.load(data, 'End motif frequencies (preprocessed)')

        # The score is 1 when the 256 motifs are equally frequent
        if self.features == 'semfar':
            return 256. * semfar_scores(X)[:, np.newaxis]

        return X
