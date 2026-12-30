from typing import Tuple, Optional

import time
import tqdm
import numpy as np
import scipy.special
from sklearn.preprocessing import StandardScaler


def beta_ll(p: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float = 1e-7) -> float:
    a = a[np.newaxis, :]
    b = b[np.newaxis, :]
    p = np.clip(p, eps, 1. - eps)
    return (a - 1) * np.log(p) + (b - 1) * np.log(1 - p) - scipy.special.betaln(a, b)


def binomial_ll(n: np.ndarray, k: np.ndarray, p: np.ndarray, eps: float = 1e-7) -> float:
    p = np.clip(p, eps, 1. - eps)
    return k * np.log(p) + (n - k) * np.log(1 - p)


def beta_binomial_ll(n: np.ndarray, k: np.ndarray, p: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float = 1e-7) -> float:
    binomial_pmf = binomial_ll(n, k, p, eps=eps)
    beta_pdf = beta_ll(p, a, b, eps=eps)
    return np.mean(binomial_pmf + beta_pdf)


def beta_parameters_from_beta_values(p: np.ndarray, eps: float = 1e-1) -> np.ndarray:
    mean = np.mean(p, axis=0)
    var = np.var(p, axis=0, ddof=1)
    var = np.clip(var, 1e-4, None)
    shared = mean * (1. - mean) / var - 1
    a = mean * shared
    b = (1. - mean) * shared
    a = np.clip(a, eps, None)
    b = np.clip(b, eps, None)
    return a, b


def beta_values_from_beta_parameters(n: np.ndarray, k: np.ndarray, a: np.ndarray, b: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    alpha = k + a
    beta = n - k + b
    p = alpha / (alpha + beta)
    return p


def infer_beta_values(n: np.ndarray, k: np.ndarray, tol: float = 1e-6, max_n_iter: int = 100) -> np.ndarray:
    
    p = k / n
    eps = 1e-7
    a, b = beta_parameters_from_beta_values(p)

    losses = []
    losses.append(-beta_binomial_ll(n, k, p, a, b, eps=eps))

    pbar = tqdm.tqdm(range(max_n_iter), desc='Infer beta values')
    for _ in pbar:

        p = beta_values_from_beta_parameters(n, k, a, b)
        a, b = beta_parameters_from_beta_values(p)
        loss = -beta_binomial_ll(n, k, p, a, b, eps=eps)
        pbar.set_description(f'Infer beta values (NLL={loss})')

        # Stopping criterion
        losses.append(loss)
        if abs((losses[-2] - losses[-1]) / losses[-1]) < tol:
            break

    return p, a, b


def solve_logistic_regressions_wrt_w(
        n: np.ndarray,
        k: np.ndarray,
        p: np.ndarray,
        y: np.ndarray,
        w0: np.ndarray,
        gamma: float = 1e-1
) -> np.ndarray:

    p_logit = scipy.special.logit(p)

    def f(w):
        pi = scipy.special.expit(p_logit + y * w[np.newaxis, :])
        return np.mean(y * (k - n * pi), axis=0) - 2 * gamma * w

    def fprime(w):
        pi = scipy.special.expit(p_logit + y * w[np.newaxis, :])
        return np.mean(-np.square(y) * n * pi * (1 - pi), axis=0) - 2 * gamma

    w = scipy.optimize.newton(f, w0, fprime=fprime)

    return w


def solve_bayesian_logistic_regressions_wrt_p(
        n: np.ndarray,
        k: np.ndarray,
        p0: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        max_n_iter: int = 10,
        eps: float = 1e-7,
        lr: float = 5 * 1e-7
) -> Tuple[np.ndarray, bool]:

    a = a[np.newaxis, :]
    b = b[np.newaxis, :]

    p_logit = scipy.special.logit(np.clip(p0, eps, 1 - eps))
    pi = scipy.special.expit(p_logit + y * w[np.newaxis, :])
    best_p_logit = p_logit

    losses = []
    loss = -np.mean(binomial_ll(n, k, pi, eps=eps) + beta_ll(p0, a, b, eps=eps))
    losses.append(loss)

    for _ in range(max_n_iter):

        # Compute gradient of the logarithm of the likelihood function + Beta prior + Jacobian
        p_logit_grad = k * (1 - pi) - (n - k) * pi
        p = scipy.special.expit(p_logit)
        p_logit_grad += a * (1 - p) - b * p

        # Update parameters
        p_logit += lr * p_logit_grad

        # Logistic regression predictions
        pi = scipy.special.expit(p_logit + y * w[np.newaxis, :])

        # Compute loss
        loss = -np.mean(binomial_ll(n, k, pi, eps=eps) + beta_ll(p, a, b, eps=eps))
        losses.append(loss)

        if losses[-1] < losses[-2]:
            best_p_logit = p_logit
        elif losses[-1] > losses[-2]:
            p_logit = best_p_logit
            lr *= 0.5

        # Methylation must differ between samples
        assert (len(p) < 2) or not np.all(p == p[0, np.newaxis, :])

    improving = (losses[-1] < losses[0])
    
    p = scipy.special.expit(best_p_logit)

    return p, improving


def infer_beta_values_with_confounders(
        n: np.ndarray, k: np.ndarray, Y: np.ndarray, tol: float = 1e-10, max_n_iter: int = 500,
        eps: float = 1e-7, gamma: float = 0.1, lr: float = 1e-5, timeout: float = 5 * 60,
        positive: bool = True
) -> np.ndarray:

    p = k / n
    p, a, b = infer_beta_values(n, k, tol=tol, max_n_iter=2000)
    pi = np.copy(p)
    w = np.zeros(n.shape[1])

    best_loss = np.inf
    best_p, best_a, best_b, best_w = p, a, b, w

    losses = []
    losses.append(np.mean(-beta_ll(p, a, b, eps=eps) - binomial_ll(n, k, pi, eps=eps)))

    t0 = time.time()
    pbar = tqdm.tqdm(range(max_n_iter), desc='Infer beta values')
    for _ in pbar:

        # Solve Bayesian logistic regressions w.r.t. p
        p_new, improving = solve_bayesian_logistic_regressions_wrt_p(n, k, p, Y, w, a, b, eps=eps, lr=lr)

        # Solve logistic regressions w.r.t. w
        w_new = solve_logistic_regressions_wrt_w(n, k, p, Y, w, gamma=gamma)
        p_logit = scipy.special.logit(np.clip(p, eps, 1. - eps))
        pi_new = scipy.special.expit(p_logit + Y * w[np.newaxis, :])

        # Update latent variables
        p = p_new
        pi = pi_new
        w = w_new

        # Ensure regression weights are positive
        if positive:
            w = np.clip(w, 0, None)

        # Update concentration parameters (prior Beta distribution)
        a, b = beta_parameters_from_beta_values(p)

        # Compute log-likelihood
        loss = np.mean(-beta_ll(p, a, b, eps=eps) - binomial_ll(n, k, pi, eps=eps))
        pbar.set_description(f'Infer beta values (NLL={loss})')

        # Keep track of best solution
        if loss < best_loss:
            best_loss = loss
            best_p = p
            best_a = a
            best_b = b
            best_w = w

        # Stopping criterion
        losses.append(loss)
        if losses[-2] == losses[-1]:
            break
        #if abs((losses[-2] - losses[-1]) / losses[-1]) < tol:
        #    break
        if time.time() - t0 > timeout:
            break

    return best_p, best_a, best_b, best_w


class BetaBinomialTransformer:

    def __init__(
            self, tol: float = 1e-6, max_n_iter: int = 100, gamma: float = 0.01, lr: float = 1e-6, timeout: float = 5 * 60,
            positive: bool = True
    ):
        self.tol: float = tol
        self.max_n_iter: int = max_n_iter
        self.gamma: float = gamma
        self.lr: float = lr
        self.scaler = StandardScaler()
        self.timeout: float = timeout
        self.a: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.w: Optional[np.ndarray] = None
        self.positive: bool = positive

    def fit(self, n: np.ndarray, k: np.ndarray, y: Optional[np.ndarray] = None) -> 'BetaBinomialTransformer':
        if y is not None:
            y = self.scaler.fit_transform(y)
            p, a, b, w = infer_beta_values_with_confounders(
                n, k, y, tol=self.tol, max_n_iter=self.max_n_iter, gamma=self.gamma, lr=self.lr, timeout=self.timeout,
                positive=self.positive
            )
            self.w = w
        else:
            p, a, b = infer_beta_values(n, k, tol=self.tol, max_n_iter=self.max_n_iter)
        self.a = a
        self.b = b
        return self

    def fit_transform(self, n: np.ndarray, k: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        # Training samples are transformed in the same way as new samples
        self.fit(n, k, y=y)
        return self.transform(n, k, y=y)

    def transform(self, n: np.ndarray, k: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        if y is not None:
            y = self.scaler.transform(y)
            return map_beta_values_with_confounder(n, k, self.a, self.b, y, self.w)
        else:
            return beta_values_from_beta_parameters(n, k, self.a, self.b)


# MAP estimate of the methylation levels p = sigmoid(z). Maximize the following (concave) function w.r.t. z:
# k log(pi) + (n - k) log(1 - pi) + a log(p) + b log(1 - p), where pi = sigmoid(z + y w)
def map_beta_values_with_confounder(
        n: np.ndarray,
        k: np.ndarray,
        a: np.ndarray,
        b: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        max_n_iter: int = 100,
        tol: float = 1e-8,
        eps: float = 1e-7
) -> np.ndarray:

    n = np.asarray(n, dtype=float)
    k = np.asarray(k, dtype=float)
    a = np.asarray(a, dtype=float)[np.newaxis, :]
    b = np.asarray(b, dtype=float)[np.newaxis, :]
    shift = y * np.asarray(w, dtype=float)[np.newaxis, :]

    # Initial solution: posterior mean without confounder
    p = np.clip((k + a) / (n + a + b), eps, 1 - eps)
    z = scipy.special.logit(p)

    for _ in range(max_n_iter):

        # Newton's method, with bounded steps
        p = scipy.special.expit(z)
        pi = scipy.special.expit(z + shift)
        grad = (k - n * pi) + a - (a + b) * p
        hess = -n * pi * (1 - pi) - (a + b) * p * (1 - p)
        step = np.clip(grad / hess, -2, 2)
        z = z - step

        # Stopping criterion
        if np.max(np.abs(step)) < tol:
            break

    return np.clip(scipy.special.expit(z), eps, 1 - eps)
