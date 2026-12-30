from typing import Optional

import numpy as np

from .base import BaseModality, MultimodalData


class FragLengthCountModality(BaseModality):

    def __init__(self, *args, **kwargs) -> None:
        BaseModality.__init__(self, *args, kernel='rbf', **kwargs)

    def preprocess(self, data: MultimodalData, fit: bool = True) -> None:

        if ('Fragment length counts (preprocessed)' in data) and self.cache:
            return None

        counts = data['Fragment length counts']
        X = counts / np.sum(counts, axis=1)[:, np.newaxis]

        self.save(data, 'Fragment length counts (preprocessed)', X)

    def process(self, data: MultimodalData, y: Optional[np.ndarray] = None, fit: bool = True) -> np.ndarray:
        return self.load(data, 'Fragment length counts (preprocessed)')
