from typing import Optional, Tuple

import numpy as np
import scipy.optimize
from sklearn.svm import SVC


# The functions below return non-negative weights summing to 1. Sums over samples use `sample_weight`
# (typically protocol-balanced), so that a kernel is not rewarded for recognizing the protocol.


def _unit(w: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=float), 0, None)
    if np.sum(w) > 1e-12:
        return w / np.sum(w)
    return np.full(len(w), 1. / len(w))


def _distribution(n: int, sample_weight: Optional[np.ndarray]) -> np.ndarray:
    p = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    return p / np.sum(p)


# Centre each kernel in feature space and scale it to unit variance, using training statistics only
def normalize(
        Ks: np.ndarray,
        p: np.ndarray,
        Ks_test: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    out = []
    out_test = []
    for m, K in enumerate(Ks):
        mu = K @ p
        K_centred = K - mu[:, np.newaxis] - mu[np.newaxis, :] + p @ mu
        scale = max(p @ np.diag(K_centred), 1e-12)
        out.append(K_centred / scale)
        if Ks_test is not None:
            K_test = Ks_test[m]
            out_test.append((K_test - (K_test @ p)[:, np.newaxis] - mu[np.newaxis, :] + p @ mu) / scale)
    if Ks_test is None:
        return np.asarray(out), None
    return np.asarray(out), np.asarray(out_test)


# Centred alignment of each kernel with the target (Cortes et al. 2012, "align").
# `pair_mask`: pairs of samples taken into account, e.g. only pairs from different batches
def alignment_weights(
        Ks: np.ndarray,
        target: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        pair_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    p = _distribution(len(target), sample_weight)
    Ks, _ = normalize(Ks, p)
    t = target - p @ target
    W = np.outer(p, p) * (1. if pair_mask is None else pair_mask)
    weights = []
    for K in Ks:
        weights.append(np.sum(W * K * np.outer(t, t)) / np.sqrt(np.sum(W * K ** 2) + 1e-12))
    return _unit(weights)


# Weights maximizing the alignment of the combined kernel, which accounts for redundancy ("alignf")
def alignf_weights(Ks: np.ndarray, target: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> np.ndarray:
    p = _distribution(len(target), sample_weight)
    Ks, _ = normalize(Ks, p)
    q = np.sqrt(np.outer(p, p))
    F = np.asarray([(q * K).ravel() for K in Ks])
    norms = np.linalg.norm(F, axis=1) + 1e-12
    t = target - p @ target
    v, _ = scipy.optimize.nnls((F / norms[:, np.newaxis]).T, (q * np.outer(t, t)).ravel())
    return _unit(v / norms)


# lp-norm MKL (Kloft et al. 2011): weights maximizing the margin of the SVM itself
def lp_mkl_weights(
        Ks: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        C: float = 1.,
        norm: float = 2.,
        n_iter: int = 100,
        tol: float = 1e-4
) -> np.ndarray:
    Ks, _ = normalize(Ks, _distribution(len(y), sample_weight))
    if sample_weight is None:
        sample_weight = np.ones(len(y))
    else:
        sample_weight = np.asarray(sample_weight, dtype=float)

    n_kernels = len(Ks)
    eta = np.full(n_kernels, n_kernels ** (-1. / norm))
    for _ in range(n_iter):

        # Train an SVM on the current combination
        svm = SVC(kernel='precomputed', C=C)
        svm.fit(np.tensordot(eta, Ks, 1), y, sample_weight=sample_weight)
        support = svm.support_
        ay = svm.dual_coef_[0]

        # Update the weights
        norms2 = [ay @ K[np.ix_(support, support)] @ ay for K in Ks]
        w = eta * np.sqrt(np.clip(norms2, 1e-16, None))
        new_eta = w ** (2. / (norm + 1))
        new_eta /= np.sum(new_eta ** norm) ** (1. / norm)
        converged = np.max(np.abs(new_eta - eta)) < tol
        eta = new_eta
        if converged:
            break
    return _unit(eta)


def _class_constraint(g: np.ndarray, mask: np.ndarray) -> float:
    return np.sum(g[mask]) - 1


def _class_constraint_gradient(g: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return mask.astype(float)


# EasyMKL (Aiolli and Donini 2015): contribution of each kernel to the distance between the two classes, for the
# distributions of cases and controls that are the hardest to separate (`lam` = 1: class means)
def easymkl_weights(
        Ks: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        lam: float = 0.5
) -> np.ndarray:
    p = _distribution(len(y), sample_weight)
    Ks, _ = normalize(Ks, p)
    s = np.where(y == 1, 1., -1.)
    Q = (1 - lam) * np.mean(Ks, axis=0) * np.outer(s, s) + lam * np.diag(np.mean(p) / p)

    def objective(g: np.ndarray) -> Tuple[float, np.ndarray]:
        return g @ Q @ g, 2 * Q @ g

    # The distribution of each class sums to 1
    cases = (s > 0)
    controls = (s < 0)
    constraints = []
    for mask in (cases, controls):
        constraints.append({
            'type': 'eq',
            'fun': _class_constraint,
            'jac': _class_constraint_gradient,
            'args': (mask,)
        })

    g0 = np.where(cases, p / np.sum(p[cases]), p / np.sum(p[controls]))
    res = scipy.optimize.minimize(
        objective, g0, jac=True, bounds=[(0, 1)] * len(y), method='SLSQP',
        constraints=constraints, options={'maxiter': 200}
    )
    a = res.x * s
    return _unit([a @ K @ a for K in Ks])


# Weights maximizing the centred alignment of the geometric kernel exp(sum_m w_m log K_m) itself, minus `penalty`
# times the Kullback-Leibler divergence between w and equal weights
def product_alignment_weights(
        log_Ks: np.ndarray,
        target: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        penalty: float = 0.05
) -> np.ndarray:
    p = _distribution(len(target), sample_weight)
    t = target - p @ target
    W = np.outer(p, p)
    Y = np.outer(t, t)
    norm_y = np.sqrt(np.sum(W * Y ** 2))
    n_kernels = len(log_Ks)
    log_Ks_flat = log_Ks.reshape(n_kernels, -1)

    def objective(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        w = np.exp(theta - np.max(theta))
        w /= np.sum(w)

        # Combined kernel, centred
        K = np.exp(np.tensordot(w, log_Ks, 1))
        mu = K @ p
        K_centred = K - mu[:, np.newaxis] - mu[np.newaxis, :] + p @ mu

        # Penalized alignment
        num = np.sum(W * K_centred * Y)
        norm_k = np.sqrt(np.sum(W * K_centred ** 2))
        value = num / (norm_k * norm_y) - penalty * np.sum(w * np.log(w * n_kernels + 1e-300))

        # Y and K_centred are both centred: the derivative with respect to K needs no further centring
        G = W * (Y / (norm_k * norm_y) - num * K_centred / (norm_k ** 3 * norm_y)) * K
        gradient = log_Ks_flat @ G.ravel() - penalty * (np.log(w * n_kernels + 1e-300) + 1)
        return -value, -(w * (gradient - w @ gradient))

    res = scipy.optimize.minimize(objective, np.zeros(n_kernels), jac=True, method='L-BFGS-B')
    return _unit(_softmax(res.x))


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - np.max(x))
    return x / np.sum(x)
