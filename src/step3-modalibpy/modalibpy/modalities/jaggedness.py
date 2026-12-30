from typing import Optional, Tuple, List

import numpy as np

from .base import BaseModality, MultimodalData
from ..preprocessing.beta_binomial import infer_beta_values
from ..end_motifs import semfar_scores


# Minimum and maximum fragment lengths for which the jag index is estimated
LB, UB = 70, 200


# Numbers of methylated CpGs and of CpGs near the ends of reads 1 and 2, samples x fragment lengths
def jag_counts(data: MultimodalData) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m1 = np.asarray(data['Jag R1 methylated'], dtype=float)
    t1 = np.asarray(data['Jag R1 total'], dtype=float)
    m2 = np.asarray(data['Jag R2 methylated'], dtype=float)
    t2 = np.asarray(data['Jag R2 total'], dtype=float)
    return m1, t1, m2, t2


# Pseudo-counts are used to shrink the methylation levels towards the average level of the sample
def _shrunk_methylation(m: np.ndarray, t: np.ndarray, pseudo: float) -> np.ndarray:
    average = np.sum(m, axis=1)[:, np.newaxis] / np.maximum(np.sum(t, axis=1)[:, np.newaxis], 1)
    return (m + pseudo * average) / (t + pseudo)


# Jag index (JI-U, %): 100 * (r1 - r2) / r1, where r1 and r2 are the methylation levels near the ends of reads 1 and 2.
# Overhangs at the 3' end of the fragments are filled in with unmethylated cytosines, which decreases r2
def jag_index_per_length(data: MultimodalData, lb: int = LB, ub: int = UB, pseudo: float = 1.0) -> np.ndarray:
    m1, t1, m2, t2 = jag_counts(data)
    r1 = _shrunk_methylation(m1[:, lb:ub], t1[:, lb:ub], pseudo)
    r2 = _shrunk_methylation(m2[:, lb:ub], t2[:, lb:ub], pseudo)
    return 100. * (r1 - r2) / np.clip(r1, 1e-6, None)


# Beta distributions (a, b) of the methylation levels near the ends of reads 1 and 2, for each fragment length
def fit_jag_priors(
        data: MultimodalData,
        lb: int = LB,
        ub: int = UB
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:

    m1, t1, m2, t2 = jag_counts(data)
    priors = []
    for m, t in [(m1, t1), (m2, t2)]:
        n = np.clip(t[:, lb:ub], 1, None)
        k = np.minimum(m[:, lb:ub], n)
        _, a, b = infer_beta_values(n, k)
        priors.append((a, b))
    return priors[0], priors[1]


# Same as jag_index_per_length, from the posterior means of the methylation levels
def jag_index_per_length_probabilistic(data: MultimodalData, priors, lb: int = LB, ub: int = UB) -> np.ndarray:
    m1, t1, m2, t2 = jag_counts(data)
    r = []
    for m, t, (a, b) in [(m1, t1, priors[0]), (m2, t2, priors[1])]:
        n = t[:, lb:ub]
        k = np.minimum(m[:, lb:ub], n)
        r.append((k + a[np.newaxis, :]) / (n + a[np.newaxis, :] + b[np.newaxis, :]))
    return 100. * (r[0] - r[1]) / np.clip(r[0], 1e-6, None)


# Genome-wide jag index from the M-bias curves
def overall_jag_index(data: MultimodalData) -> np.ndarray:
    r1 = 0.5 * (np.mean(data['OT-R1'][:, :30], axis=1) + np.mean(data['OB-R1'][:, -30:], axis=1))
    r2 = 0.5 * (np.mean(data['OT-R2'][:, :-30], axis=1) + np.mean(data['OB-R2'][:, :30], axis=1))
    r1 = np.where(r1 == 0, np.mean(r1[r1 != 0]), r1)
    return 100. * (r1 - r2) / r1


# Genome-wide jag index over all fragments, which depends on their lengths
def pooled_jag_index(data: MultimodalData, lb: int = LB, ub: int = UB) -> np.ndarray:
    m1, t1, m2, t2 = jag_counts(data)
    r1 = np.sum(m1[:, lb:ub], axis=1) / np.sum(t1[:, lb:ub], axis=1)
    r2 = np.sum(m2[:, lb:ub], axis=1) / np.sum(t2[:, lb:ub], axis=1)
    return 100. * (r1 - r2) / r1


# Fragment length distribution of the reference samples (default: all samples)
def length_weights(data: MultimodalData, reference: Optional[np.ndarray] = None, lb: int = LB,
                   ub: int = UB) -> np.ndarray:
    counts = np.asarray(data['Jag R1 total'], dtype=float)[:, lb:ub]
    if reference is not None:
        counts = counts[reference]
    weights = np.sum(counts, axis=0)
    return weights / np.sum(weights)


# Using the same length distribution for all samples removes the effect of the fragment lengths
def length_standardized_jag_index(data: MultimodalData, weights: np.ndarray, lb: int = LB,
                                  ub: int = UB) -> np.ndarray:
    return jag_index_per_length(data, lb=lb, ub=ub) @ weights


# Jag index divided by its prediction from the SEMFaR score. For comparison only: SEMFaR being associated with cancer,
# this correction removes part of the signal
def semfar_corrected_jag_index(jag: np.ndarray, semfar: np.ndarray,
                               reference: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    coef = np.polyfit(semfar[reference], jag[reference], 1)
    return jag / np.polyval(coef, semfar), coef


class JaggednessModality(BaseModality):

    LB = LB
    UB = UB

    # Correction: "none", or "semfar" to add the jag indices corrected for the SEMFaR score
    def __init__(self, *args, correction: str = 'none', **kwargs) -> None:
        BaseModality.__init__(self, *args, kernel='rbf', **kwargs)
        self.correction: str = correction
        self.mu: Optional[np.ndarray] = None
        self.sigma: Optional[np.ndarray] = None
        self.coefs: Optional[List[np.ndarray]] = None
        self.priors: Optional[Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = None

    @property
    def key(self) -> str:
        return 'Jag index per length (preprocessed)'

    def preprocess(self, data: MultimodalData, fit: bool = True) -> None:

        if (self.key in data) and self.cache:
            return None

        if self.probabilistic:
            if fit or (self.priors is None):
                self.priors = fit_jag_priors(data)
            jag = jag_index_per_length_probabilistic(data, self.priors)
        else:
            jag = jag_index_per_length(data)

        self.save(data, self.key, jag)

    def process(self, data: MultimodalData, y: Optional[np.ndarray] = None, fit: bool = True) -> np.ndarray:

        jag = self.load(data, self.key)

        # Correct for SEMFaR score
        if self.correction == 'semfar':
            c = semfar_scores(data['End-motif probability (5 prime)'])
            if fit:
                reference = (y == 0) if y is not None else np.ones(len(c), dtype=bool)
                self.coefs = [np.polyfit(c[reference], jag[reference, k], 1) for k in range(jag.shape[1])]
            jag_hat = np.stack([np.polyval(coef, c) for coef in self.coefs], axis=1)
            jag = np.concatenate([jag, 100. * jag / jag_hat], axis=1)

        # Standardization
        if fit:
            self.mu = np.mean(jag, axis=0)
            self.sigma = np.std(jag, axis=0) + 1e-9
        return (jag - self.mu) / self.sigma
