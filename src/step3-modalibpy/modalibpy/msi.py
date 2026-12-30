import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tqdm
from scipy.optimize import minimize
from scipy.special import expit, logit


# Pseudo-counts towards the average rate of the repeats of same period and same reference length
PRIOR_STRENGTH = 2.0

# Loci with fewer fragments in the panel of normals are ignored
MIN_PON_FRAGMENTS = 30

MAX_HOMOPOLYMER_LENGTH = 22
THETA_OFFSET = 1e-3


def _sum_by_key(keys: List[np.ndarray], values: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    keys = np.concatenate(keys)
    values = np.concatenate(values)
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    sums = []
    for c in range(values.shape[1]):
        sums.append(np.bincount(inverse, weights=values[:, c], minlength=len(unique_keys)))
    sums = np.stack(sums, axis=1)
    return unique_keys, sums.astype(np.int64)


# Counts of a sample for each repeat locus: identifier (key), length in the reference genome (ref), number of fragments
# (n), fragments with any deletion (d1) and with a deletion of at least 3 repeat units (d3)
class PanelOfNormals:

    def __init__(self) -> None:
        self.key: Optional[np.ndarray] = None
        self.N: Optional[np.ndarray] = None
        self.D1: Optional[np.ndarray] = None
        self.D3: Optional[np.ndarray] = None
        self.ref: Optional[np.ndarray] = None
        self.period: Optional[np.ndarray] = None
        self.prior1: Optional[np.ndarray] = None
        self.prior3: Optional[np.ndarray] = None
        self.n_samples: int = 0

    def fit(self, samples: Sequence[Dict[str, np.ndarray]], batch_size: int = 15) -> 'PanelOfNormals':

        # Sum the counts over samples, a few samples at a time to save memory
        key = np.zeros(0, np.int64)
        counts = np.zeros((0, 3), np.int64)
        batch_keys, batch_counts = [], []
        for i, sample in enumerate(samples):
            batch_keys.append(sample['key'])
            batch_counts.append(np.stack([sample['n'], sample['d1'], sample['d3']], axis=1))
            if (len(batch_keys) == batch_size) or (i == len(samples) - 1):
                key, counts = _sum_by_key([key] + batch_keys, [counts] + batch_counts)
                batch_keys, batch_counts = [], []

        # Reference length of each locus
        ref = np.zeros(len(key), np.int16)
        for sample in samples:
            idx = np.searchsorted(key, sample['key'])
            np.maximum.at(ref, idx, sample['ref'].astype(np.int16))

        self.key = key
        self.N = counts[:, 0]
        self.D1 = counts[:, 1]
        self.D3 = counts[:, 2]
        self.ref = ref.astype(np.int32)
        self.n_samples = len(samples)

        # The lowest 15 bits of the key contain the length of the repeat unit (3 bits) and its sequence (12 bits)
        self.period = ((key & 0x7fff) >> 12).astype(np.int32)

        # Average rates per period and reference length, used as a weak prior for sparsely covered loci
        strata = pd.DataFrame({'period': self.period, 'ref': self.ref, 'N': self.N, 'D1': self.D1, 'D3': self.D3})
        strata = strata.groupby(['period', 'ref']).sum()
        p1 = strata['D1'] / strata['N']
        p3 = np.maximum(strata['D3'] / strata['N'], 1e-4)
        idx = pd.MultiIndex.from_arrays([self.period, self.ref])
        self.prior1 = p1.reindex(idx).to_numpy()
        self.prior3 = p3.reindex(idx).to_numpy()
        return self

    def __len__(self) -> int:
        return 0 if self.key is None else len(self.key)


# Maximum likelihood estimates of theta (somatic deletions) and beta (technical slippage), for k deletions out of n
# fragments: P(deletion) = theta + (1 - theta) * sigmoid(logit(p) + beta), p being the deletion rate in controls
def fit_mixture(k: np.ndarray, n: np.ndarray, logit_p: np.ndarray) -> Tuple[float, float]:

    def nll(params: np.ndarray) -> Tuple[float, np.ndarray]:
        theta, beta = params
        s = expit(logit_p + beta)
        q = np.clip(theta + (1 - theta) * s, 1e-6, 1 - 1e-6)
        loss = -np.sum(k * np.log(q) + (n - k) * np.log1p(-q))

        # Compute gradient
        g = k / q - (n - k) / (1 - q)
        theta_grad = np.sum(g * (1 - s))
        beta_grad = np.sum(g * (1 - theta) * s * (1 - s))
        return loss, -np.array([theta_grad, beta_grad])

    res = minimize(nll, [0.0, 0.0], jac=True, method='L-BFGS-B', bounds=[(-0.05, 0.95), (-3, 3)])
    return float(res.x[0]), float(res.x[1])


def sample_msi_features(z: Dict[str, np.ndarray], pon: PanelOfNormals, in_pon: bool) -> Dict[str, float]:

    # Keep only the loci of the panel of normals
    key = z['key']
    idx = np.clip(np.searchsorted(pon.key, key), 0, len(pon.key) - 1)
    known = (pon.key[idx] == key)
    idx = idx[known]
    n = z['n'][known].astype(float)
    d1 = z['d1'][known].astype(float)
    d3 = z['d3'][known].astype(float)
    period = pon.period[idx]
    ref = pon.ref[idx]

    # If the sample belongs to the panel, remove its own counts (leave-one-out)
    pon_n = pon.N[idx].astype(float)
    pon_d1 = pon.D1[idx].astype(float)
    pon_d3 = pon.D3[idx].astype(float)
    if in_pon:
        pon_n = pon_n - n
        pon_d1 = pon_d1 - d1
        pon_d3 = pon_d3 - d3

    # Deletion rates expected at each locus
    p1 = (pon_d1 + PRIOR_STRENGTH * pon.prior1[idx]) / (pon_n + PRIOR_STRENGTH)
    p1 = np.clip(p1, 1e-4, 1 - 1e-4)
    p3 = (pon_d3 + PRIOR_STRENGTH * pon.prior3[idx]) / (pon_n + PRIOR_STRENGTH)
    p3 = np.clip(p3, 1e-4, 1 - 1e-4)

    # MSI deletions are mostly long whereas technical slippage is mostly 1 bp: theta is estimated from the deletions of
    # at least 3 bp in homopolymers, and beta from all deletions in homopolymers and trinucleotide repeats
    covered = (pon_n >= MIN_PON_FRAGMENTS)
    homo = covered & (period == 1)
    informative = homo & (ref <= MAX_HOMOPOLYMER_LENGTH)
    tri = covered & (period == 3)
    theta, _ = fit_mixture(d3[informative], n[informative], logit(p3[informative]))
    _, beta_homo = fit_mixture(d1[homo], n[homo], logit(p1[homo]))
    _, beta_tri = fit_mixture(d1[tri], n[tri], logit(p1[tri]))

    # Observed over expected number of long deletions, for comparison
    n_expected = np.sum(n[informative] * p3[informative])
    raw_excess = float(np.sum(d3[informative]) / max(1., n_expected))

    return {
        'theta': theta,
        'beta_homo': beta_homo,
        'beta_tri': beta_tri,
        'raw_excess': raw_excess,
        'n_fragments': int(np.sum(n)),
        'n_informative': int(np.sum(n[informative]))
    }


class MSIScorer:

    def __init__(self, verbose: bool = True) -> None:
        self.pon: PanelOfNormals = PanelOfNormals()
        self.coef: Optional[np.ndarray] = None
        self.pon_ids: set = set()
        self.verbose: bool = verbose
        self._fitted_features: Optional[pd.DataFrame] = None

    def fit(self, msi_counts: Sequence[Dict[str, np.ndarray]], is_pon: np.ndarray,
            sample_ids: Optional[Sequence[str]] = None) -> 'MSIScorer':
        is_pon = np.asarray(is_pon, dtype=bool)
        sample_ids = list(range(len(msi_counts))) if sample_ids is None else list(sample_ids)

        # Panel of normals
        self.pon.fit([counts for counts, selected in zip(msi_counts, is_pon) if selected])
        self.pon_ids = {sample_id for sample_id, selected in zip(sample_ids, is_pon) if selected}

        # Regress log(theta) on the technical offsets, using only the controls of the panel
        features = self._features(msi_counts, sample_ids)
        X = MSIScorer._design_matrix(features)
        log_theta = features.loc[is_pon, 'log_theta'].to_numpy()
        self.coef = np.linalg.lstsq(X[is_pon], log_theta, rcond=None)[0]
        self._fitted_features = self._finalize(features)
        return self

    @staticmethod
    def _design_matrix(features: pd.DataFrame) -> np.ndarray:
        return np.column_stack([np.ones(len(features)), features[['beta_homo', 'beta_tri']].to_numpy()])

    def _features(self, msi_counts: Sequence[Dict[str, np.ndarray]], sample_ids: Sequence[str]) -> pd.DataFrame:
        iterator = zip(sample_ids, msi_counts)
        if self.verbose:
            iterator = tqdm.tqdm(iterator, total=len(sample_ids), desc='MSI mixture fits')
        rows = []
        for sample_id, counts in iterator:
            row = sample_msi_features(counts, self.pon, in_pon=(sample_id in self.pon_ids))
            row['sample_id'] = sample_id
            rows.append(row)
        features = pd.DataFrame(rows)
        theta = np.clip(features['theta'], -0.9 * THETA_OFFSET, None)
        features['log_theta'] = np.log(theta + THETA_OFFSET)
        return features

    def _finalize(self, features: pd.DataFrame) -> pd.DataFrame:

        # The MSI score is the part of log(theta) that is not explained by the technical offsets
        X = MSIScorer._design_matrix(features)
        features['msi_score'] = features['log_theta'] - X @ self.coef
        return features

    def transform(self, msi_counts: Sequence[Dict[str, np.ndarray]],
                  sample_ids: Optional[Sequence[str]] = None) -> pd.DataFrame:
        sample_ids = list(range(len(msi_counts))) if sample_ids is None else list(sample_ids)
        return self._finalize(self._features(msi_counts, sample_ids))

    def fit_transform(self, msi_counts, is_pon, sample_ids=None) -> pd.DataFrame:
        self.fit(msi_counts, is_pon, sample_ids=sample_ids)
        return self._fitted_features


def compute_msi_features(dataset, pon_mask: np.ndarray, cache_filepath: Optional[str] = None) -> pd.DataFrame:
    sample_ids = list(dataset.sample_ids)
    in_pon = np.asarray(pon_mask, dtype=bool)

    # The scores depend on the panel of normals: the cache is only valid for the same samples and the same panel
    if (cache_filepath is not None) and os.path.exists(cache_filepath):
        cached = pd.read_csv(cache_filepath)
        if (list(cached['sample_id']) == sample_ids) and ('in_pon' in cached):
            if np.array_equal(cached['in_pon'].to_numpy(dtype=bool), in_pon):
                return cached

    features = MSIScorer().fit_transform(dataset.data['MSI'], pon_mask, sample_ids=sample_ids)
    features['in_pon'] = in_pon
    if cache_filepath is not None:
        os.makedirs(os.path.dirname(cache_filepath), exist_ok=True)
        features.to_csv(cache_filepath, index=False)
    return features
