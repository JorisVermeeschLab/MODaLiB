from typing import Dict, Optional
from abc import abstractmethod

import numpy as np

from ..kernels.base import Kernel
from ..kernels.rbf import RBFKernel
from ..kernels.chi_squared import ChiSquaredKernel


MultimodalData = Dict[str, np.ndarray]

# Kernel of the modality on its own features, or RBF kernel on z-scores relative to the training controls
REPRESENTATIONS = ('native', 'reference')

# Gamma of the RBF kernel on z-scores, times the mean squared distance between training samples (None: inferred)
REFERENCE_BANDWIDTH: Optional[float] = 0.3

# Maximum absolute z-score, so that a few extreme features do not dominate the distances
REFERENCE_CLIP: float = 3.0


class BaseModality(object):

    def __init__(self, use_kernel: bool = True, kernel: str = 'rbf', probabilistic: bool = False, cache: bool = False,
                 harmonize: bool = False, representation: str = 'native', **kwargs) -> None:
        self.kernel_type: str = kernel
        if self.kernel_type == 'rbf':
            self.kernel = RBFKernel()
        elif self.kernel_type == 'chi2':
            self.kernel = ChiSquaredKernel()
        else:
            raise NotImplementedError(f'Unknown kernel "{self.kernel_type}"')
        self.use_kernel: bool = use_kernel

        self.probabilistic: bool = probabilistic
        self.cache: bool = cache

        # Correction for the library preparation protocol
        self.harmonize: bool = harmonize
        self.protocol_offsets: Optional[Dict[int, np.ndarray]] = None
        self.global_reference: Optional[np.ndarray] = None

        # Representation of the features in the kernel
        assert representation in REPRESENTATIONS, representation
        self.representation: str = representation
        self.reference_clip: float = REFERENCE_CLIP
        self.ref_mu: Optional[np.ndarray] = None
        self.ref_sigma: Optional[np.ndarray] = None
        self.ref_gamma: float = 1.0
        self.Z_train: Optional[np.ndarray] = None

        self._preprocessing_fitted: bool = False

    def reference_kernel(self, X: np.ndarray, y: Optional[np.ndarray] = None, fit: bool = True) -> np.ndarray:
        X = np.asarray(X, dtype=float)

        # Z-scores relative to the training controls. The lower bound on the standard deviations prevents
        # near-constant features from dominating the distances
        if fit:
            reference = (y == 0) if y is not None else np.ones(len(X), dtype=bool)
            self.ref_mu = np.mean(X[reference], axis=0)
            sigma = np.std(X[reference], axis=0)
            self.ref_sigma = np.maximum(sigma, 0.1 * np.median(sigma) + 1e-12)
        Z = (X - self.ref_mu) / self.ref_sigma
        Z = np.clip(Z, -self.reference_clip, self.reference_clip)
        if fit:
            self.Z_train = Z

        # Squared Euclidean distances
        sq = np.sum(Z ** 2, axis=1)[:, np.newaxis]
        sq_train = np.sum(self.Z_train ** 2, axis=1)[np.newaxis, :]
        D2 = np.maximum(sq + sq_train - 2. * Z @ self.Z_train.T, 0.)

        # RBF kernel
        if fit:
            if REFERENCE_BANDWIDTH is None:
                self.ref_gamma = Kernel.infer_bandwidth(D2)
            else:
                self.ref_gamma = REFERENCE_BANDWIDTH / np.mean(D2)
        return np.exp(-self.ref_gamma * D2)

    def harmonize_features(self, X: np.ndarray, data: MultimodalData, y: Optional[np.ndarray] = None,
                           fit: bool = True) -> np.ndarray:
        if (not self.harmonize) or ('Protocol' not in data):
            return X
        X = np.asarray(X, dtype=float)
        protocols = np.asarray(data['Protocol'])

        # Average features of the controls of each protocol (at least 5 controls). Cancers are not used, otherwise
        # part of the cancer signal would be removed
        if fit:
            reference = (y == 0) if y is not None else np.ones(len(X), dtype=bool)
            self.global_reference = np.mean(X[reference], axis=0)
            self.protocol_offsets = {}
            for protocol in np.unique(protocols):
                mask = reference & (protocols == protocol)
                if np.sum(mask) >= 5:
                    self.protocol_offsets[protocol] = np.mean(X[mask], axis=0)

        # Map them onto the average features of all controls. Features compared with a chi-squared kernel must remain
        # non-negative, hence the multiplicative correction
        X = X.copy()
        for protocol, mu in self.protocol_offsets.items():
            mask = (protocols == protocol)
            if self.kernel_type == 'chi2':
                X[mask] = X[mask] * (self.global_reference + 1e-9) / (mu + 1e-9)
            else:
                X[mask] = X[mask] - mu + self.global_reference
        return X

    def fit(self, data: MultimodalData, y: Optional[np.ndarray] = None) -> 'BaseModality':
        self.fit_transform(data, y=y)
        return self

    def transform(self, data: MultimodalData) -> np.ndarray:
        X = self.process(data, fit=False)
        X = self.harmonize_features(X, data, fit=False)
        if self.use_kernel:
            if self.representation == 'reference':
                X = self.reference_kernel(X, fit=False)
            else:
                X = self.kernel.transform(X)
        return X

    def fit_transform(self, data: MultimodalData, y: Optional[np.ndarray] = None) -> np.ndarray:
        X = self.process(data, y=y, fit=True)
        X = self.harmonize_features(X, data, y=y, fit=True)
        if self.use_kernel:
            if self.representation == 'reference':
                X = self.reference_kernel(X, y=y, fit=True)
            else:
                X = self.kernel.fit_transform(X)
        return X

    @abstractmethod
    def preprocess(self, data: MultimodalData, fit: bool = True) -> None:
        pass

    @abstractmethod
    def process(self, data: MultimodalData, y: Optional[np.ndarray] = None, fit: bool = True) -> np.ndarray:
        pass

    def load(self, data: MultimodalData, key: str) -> Optional[np.ndarray]:
        if key not in data:
            # Fit the preprocessing parameters on the training set only (first data seen)
            self.preprocess(data, fit=(not self._preprocessing_fitted))
            self._preprocessing_fitted = True
        return data[key]

    def save(self, data: MultimodalData, key: str, X: np.ndarray) -> None:
        data[key] = X
