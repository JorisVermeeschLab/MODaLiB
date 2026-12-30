from typing import Optional

import numpy as np
from sklearn.preprocessing import RobustScaler

from .base import BaseModality, MultimodalData
from ..preprocessing import BetaBinomialTransformer


class LongFragmentRatioModality(BaseModality):

    def __init__(self, *args, **kwargs) -> None:
        BaseModality.__init__(self, *args, **kwargs)
        self.scaler: RobustScaler = RobustScaler()
        self.bb_transformer: BetaBinomialTransformer = BetaBinomialTransformer(gamma=0.01)
        self.mask: Optional[np.ndarray] = None

    def preprocess(self, data: MultimodalData, fit: bool = True) -> None:

        if ('Fragment size index (preprocessed)' in data) and self.cache:
            return None

        if 'Fragment size index' in data:
            X = data['Fragment size index']
        else:
            X = data['Proportion of long fragments']
        X = np.asarray(X, dtype=float)

        # Beta-binomial model with one prior per bin, to shrink poorly covered bins towards the population average
        if self.probabilistic:
            n = np.clip(np.asarray(data['Coverage'], dtype=float), 1.0, None)
            k = np.clip(np.nan_to_num(X) * n, 0, n)
            if fit or (self.bb_transformer.a is None):
                self.bb_transformer.fit(n, k)
            X = self.bb_transformer.transform(n, k)

        self.save(data, 'Fragment size index (preprocessed)', X)

    def process(self, data: MultimodalData, y: Optional[np.ndarray] = None, fit: bool = True) -> np.ndarray:
        return self.load(data, 'Fragment size index (preprocessed)')
