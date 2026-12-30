import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.optimize
import scipy.special
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import SVC

from modalibpy.stages.base import Annotation


def platt_scaling(y: np.ndarray, y_pred: np.ndarray, a0: float, b0: float, eps: float = 1e-7) -> Tuple[float, float]:

    def loss(a: float, b: float) -> float:
        y_proba = scipy.special.expit(a * y_pred + b)
        y_proba = np.clip(y_proba, eps, 1 - eps)
        return -np.mean(y * np.log(y_proba) + (1 - y) * np.log(1 - y_proba))

    a_bounds = (a0 * 0.5, a0 * 2)
    b_bounds = (b0 - abs(b0), b0 + abs(b0))

    a, b = a0, b0
    for _ in range(10):
        a = scipy.optimize.minimize_scalar(lambda a_: loss(a_, b), bounds=a_bounds).x
        b = scipy.optimize.minimize_scalar(lambda b_: loss(a, b_), bounds=b_bounds).x

    return a, b


def compute_intercept(y: np.ndarray, y_pred: np.ndarray, alpha: np.ndarray, C: np.ndarray, eps: float = 1e-7) -> float:
    sv_mask = np.logical_and(eps < alpha, alpha < C - eps)
    weights = sv_mask
    s_ = np.sum(weights)
    if s_ > 0:
        weights = weights / s_
    return np.sum(weights * (y - y_pred))


# Intercept b of an SVM sub-problem, given its decision values f without intercept. Samples with y = 0 are ignored
def kkt_intercept(y: np.ndarray, f: np.ndarray, alpha: np.ndarray, C: np.ndarray, rtol: float = 1e-5) -> float:
    known = (y != 0)
    tol = rtol * max(float(np.max(C[known])), 1e-12) if np.any(known) else 0.

    # Free support vectors satisfy y (f + b) = 1
    free = known & (alpha > tol) & (alpha < C - tol)
    if np.any(free):
        return float(np.mean(y[free] - f[free]))

    # Without free support vectors, b is only known to lie in an interval, whose midpoint is used:
    # y = +1: alpha = 0 => b >= 1 - f;  alpha = C => b <= 1 - f
    # y = -1: alpha = 0 => b <= -1 - f; alpha = C => b >= -1 - f
    at_zero = known & (alpha <= tol)
    at_c = known & (alpha >= C - tol)
    lower = np.concatenate([(1 - f)[at_zero & (y > 0)], (-1 - f)[at_c & (y < 0)]])
    upper = np.concatenate([(1 - f)[at_c & (y > 0)], (-1 - f)[at_zero & (y < 0)]])
    if len(lower) == 0 and len(upper) == 0:
        return 0.
    if len(lower) == 0:
        return float(np.min(upper))
    if len(upper) == 0:
        return float(np.max(lower))
    return float(0.5 * (np.max(lower) + np.min(upper)))


# Platt scaling P(y = 1 | s) = expit(a s + b), by maximum likelihood with Platt's smoothed targets
def fit_platt(scores: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    n_pos = np.sum(y > 0)
    n_neg = np.sum(y <= 0)
    t = np.where(y > 0, (n_pos + 1) / (n_pos + 2), 1 / (n_neg + 2))

    def loss(params: np.ndarray) -> float:
        z = params[0] * scores + params[1]
        return float(np.sum(np.logaddexp(0, z) - t * z))

    res = scipy.optimize.minimize(loss, np.array([1.0, 0.0]), method='L-BFGS-B')
    return float(res.x[0]), float(res.x[1])


def compute_sample_weights(y: np.ndarray) -> np.ndarray:
    y = (y > 0).astype(int)
    sample_weight = np.full(len(y), np.nan)
    n_classes = 2
    for c in range(n_classes):
        sample_weight[y == c] = len(y) / (n_classes * np.sum(y == c))
    assert not np.any(np.isnan(sample_weight))
    return sample_weight


def solve_qp(Q: np.ndarray, p: np.ndarray, A: np.ndarray, b: np.ndarray, lb: np.ndarray, ub: np.ndarray, x0: np.ndarray) -> np.ndarray:
    import qpsolvers
    return qpsolvers.solve_qp(
        Q, p, A=A, b=b, lb=lb, ub=ub, solver='cvxopt', initvals=x0,
        abstol=1e-7, reltol=1e-7
    )


# Weights making the library preparation protocol independent of the diagnosis: each (diagnosis, protocol) cell gets a
# total weight proportional to P(diagnosis) P(protocol), and each class sums to n / 2
def protocol_balanced_weights(y: np.ndarray, protocol: np.ndarray) -> np.ndarray:
    y = (np.asarray(y) > 0).astype(int)
    protocol = np.asarray(protocol)
    weights = np.ones(len(y))
    for p in np.unique(protocol):
        for c in (0, 1):
            cell = (protocol == p) & (y == c)
            if np.any(cell):
                weights[cell] = np.mean(protocol == p) * np.mean(y == c) / np.mean(cell)
    for c in (0, 1):
        if np.any(y == c):
            weights[y == c] *= 0.5 * len(y) / np.sum(weights[y == c])
    return weights


# Sequential minimal optimization of the joint dual of the multi-stage SVM (compiled with numba)
def _smo(
        K: np.ndarray,
        Y: np.ndarray,
        U: np.ndarray,
        sharing: float,
        tol: float,
        max_iter: int
) -> Tuple[np.ndarray, bool]:
    n, m = Y.shape
    a = np.zeros((n, m))

    # Decision values: all sub-problems together, and each one alone
    f = np.zeros(n)
    own = np.zeros((n, m))

    top = np.zeros(m)
    first = np.zeros(m, np.int64)
    for _ in range(max_iter):

        # Most violating sub-problem c, and its most violating sample i
        gap = tol
        c = -1
        for k in range(m):
            high = -1e300
            low = 1e300
            h = -1
            for i in range(n):
                if U[i, k] <= 0:
                    continue
                v = Y[i, k] - sharing * f[i] - (1 - sharing) * own[i, k]
                if Y[i, k] > 0:
                    can_increase = (a[i, k] < U[i, k])
                    can_decrease = (a[i, k] > 0)
                else:
                    can_increase = (a[i, k] > 0)
                    can_decrease = (a[i, k] < U[i, k])
                if can_increase and v > high:
                    high = v
                    h = i
                if can_decrease and v < low:
                    low = v
            if h >= 0 and high - low > gap:
                gap = high - low
                c = k
                first[k] = h
                top[k] = high
        if c < 0:
            return a, True

        # Second sample j: largest decrease of the objective
        i = first[c]
        j = -1
        best = -1.
        step = 0.
        for q in range(n):
            if U[q, c] <= 0:
                continue
            if Y[q, c] > 0:
                can_decrease = (a[q, c] > 0)
            else:
                can_decrease = (a[q, c] < U[q, c])
            if can_decrease:
                b = top[c] - (Y[q, c] - sharing * f[q] - (1 - sharing) * own[q, c])
                if b > 0:
                    eta = max(K[i, i] + K[q, q] - 2 * K[i, q], 1e-10)
                    if b * b / eta > best:
                        best = b * b / eta
                        j = q
                        step = b / eta

        # Largest step allowed by the bounds
        step = min(step, U[i, c] - a[i, c] if Y[i, c] > 0 else a[i, c])
        step = min(step, a[j, c] if Y[j, c] > 0 else U[j, c] - a[j, c])

        # Update both dual variables, then the decision values
        for q, sign in ((i, 1.), (j, -1.)):
            z = a[q, c] + sign * Y[q, c] * step
            if z < 1e-12 * U[q, c]:
                z = 0.
            if z > U[q, c] * (1 - 1e-12):
                z = U[q, c]
            a[q, c] = z
        for q in range(n):
            change = step * (K[i, q] - K[j, q])
            f[q] += change
            own[q, c] += change
    return a, False


# Compiled solvers
_compiled = {}


# Dual variables (samples x sub-problems) of the multi-stage SVM. `Y`: labels (0: unknown), `U`: upper bounds.
# Returns None if numba is missing or if there is no convergence (the QP solver is then used)
def solve_joint_dual(
        K: np.ndarray,
        Y: np.ndarray,
        U: np.ndarray,
        tol: float = 1e-5,
        max_iter: int = 2000000,
        sharing: float = 1.0
) -> Optional[np.ndarray]:
    if 'smo' not in _compiled:
        try:
            import numba
            _compiled['smo'] = numba.njit(cache=True)(_smo)
        except ImportError:
            _compiled['smo'] = None
    if _compiled['smo'] is None:
        return None
    K = np.ascontiguousarray(K, dtype=float)
    Y = np.ascontiguousarray(Y, dtype=float)
    U = np.ascontiguousarray(U, dtype=float)
    alpha, converged = _compiled['smo'](K, Y, U, float(sharing), tol, max_iter)
    return alpha if converged else None


class SVM(BaseEstimator, ClassifierMixin):

    def __init__(
            self,
            C: float = 1,
            platt_scaling: bool = True,
            random_state: int = 0
    ):
        self.C: float = C
        self.platt_scaling: bool = platt_scaling
        self.random_state: int = random_state

        self.alpha : Optional[np.ndarray] = None
        self.ay: Optional[np.ndarray] = None

        self.intercept: float = 0.
        self.a: float = 1.
        self.b: float = 0.

    def _fit(self, K: np.ndarray, y: np.ndarray, alpha0: Optional[np.ndarray] = None,
             sample_weight: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:

        # Encode labels as either 1 or -1
        y = 2 * ((y > 0).astype(float) - 0.5)

        n = len(K)

        def loss(alpha: np.ndarray) -> float:
            ay = alpha * y
            obj = np.sum(alpha)
            obj -= 0.5 * np.sum(np.outer(ay, ay) * K)
            return -float(obj)

        def gradient(alpha: np.ndarray) -> np.ndarray:
            ay = alpha * y
            grad_alpha = np.ones_like(alpha)
            grad_alpha -= np.sum(np.outer(y, ay) * K, axis=1)

            return -grad_alpha

        # Add equality constraints
        A = []
        A.append(y)
        A = np.asarray(A)
        constraints = [scipy.optimize.LinearConstraint(A, lb=0, ub=0)]

        # Add bounds on Lagrange multipliers
        sample_weight = compute_sample_weights(y) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        ub = self.C * sample_weight
        bounds = scipy.optimize.Bounds(lb=0, ub=ub, keep_feasible=True)

        # Compute initial solution
        if alpha0 is None:
            model = SVC(kernel='precomputed', C=self.C, probability=False, tol=1e-6, random_state=self.random_state)
            model.fit(K, y, sample_weight=sample_weight)
            alpha = np.zeros(n)
            alpha[model.support_] = np.abs(model.dual_coef_.flatten())
            x0 = alpha
            intercept = model.intercept_
        else:
            x0 = alpha0
            intercept = 0

        # Solve optimization problem
        #options = {'disp': False}
        #res = scipy.optimize.minimize(loss, x0, jac=gradient, constraints=constraints, bounds=bounds, method='SLSQP', options=options)
        #alpha = res.x
        alpha = x0
        #Q = K * np.outer(y, y)
        #p = -np.ones(len(y))
        #b = np.zeros(1)
        #alpha = solve_qp(Q, p, A, b, np.zeros(len(ub)), ub, x0)

        # Compute intercept
        ay = alpha * y
        y_pred = np.sum(ay[:, np.newaxis] * K, axis=0)
        intercept = compute_intercept(y, y_pred, alpha, ub)

        return ay, intercept

    def fit(self, K: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> 'SVM':

        # Fit model (default sample weights: balanced classes)
        ay, intercept = self._fit(K, y, sample_weight=sample_weight)
        self.ay = ay
        self.alpha = np.abs(ay)
        self.intercept = intercept

        # Platt scaling
        if self.platt_scaling:
            model = SVC(kernel='precomputed', C=self.C, probability=True, tol=1e-6, random_state=self.random_state)
            model.fit(K, y)
            a0, b0 = -model.probA_[0], -model.probB_[0]
            #a, b = platt_scaling(y, y_pred, a0, b0)
            a, b = a0, b0
            self.a = a
            self.b = b

        return self

    def _decision_function(self, K: np.ndarray, ay: np.ndarray, intercept: float) -> np.ndarray:
        y_pred = np.sum(ay[np.newaxis, :] * K, axis=1)
        return y_pred + intercept

    def decision_function(self, K: np.ndarray) -> np.ndarray:
        return self._decision_function(K, self.ay, self.intercept)

    def predict(self, K: np.ndarray) -> np.ndarray:
        return (self.predict_proba(K)[:, 1] > 0).astype(int)

    def predict_proba(self, K: np.ndarray) -> np.ndarray:
        y_proba = scipy.special.expit(self.a * self.decision_function(K) + self.b)
        return np.asarray([1 - y_proba, y_proba]).T


class MultiStageSVM(BaseEstimator, ClassifierMixin):

    # Regularization of the stage boundary k: C_k = C_aux * C * r_k ^ power, or C_aux with 'constant', where r_k is the
    # fraction of samples in the minority class, relative to the detection task. Boundaries supported by few samples
    # are thus regularized more. 'evidence': C_k is also multiplied by max(0, 2 AUC_k - 1), where AUC_k is the inner
    # cross-validated AUROC of the boundary. 'auto': C_aux is chosen among `stage_C_scales` by inner cross-validation
    STAGE_C_POWERS = {'constant': 0.0, 'sqrt': 0.5, 'proportional': 1.0, 'evidence': 1.0, 'auto': 1.0}

    # Weights of the samples: 1 / d ^ power, where d is the distance between the stage of the sample (0 for the
    # controls) and the boundary, in stages. 'adjacent': only the two neighbouring stages
    DISTANCE_POWERS = {'inverse': 1, 'inverse-square': 2, 'inverse-cube': 3}

    # `sharing`: the kernel between two sub-problems is multiplied by it. 1: parallel hyperplanes, 0: independent SVMs
    def __init__(
            self,
            C: float = 1,
            C_aux: float = 1,
            platt_scaling: bool = True,
            balanced: bool = True,
            random_state: int = 0,
            stage_C: str = 'constant',
            stage_C_scales: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0),
            n_inner_splits: int = 5,
            balanced_stages: bool = True,
            stage_samples: str = 'all',
            detection_samples: str = 'all',
            sharing: float = 1.0
    ):
        if not 0 <= sharing <= 1:
            raise ValueError(f'"sharing" must be between 0 and 1, not {sharing}')
        if stage_C not in MultiStageSVM.STAGE_C_POWERS:
            raise ValueError(f'Unknown stage regularization "{stage_C}"')
        valid_stage_samples = stage_samples in ('all', 'adjacent', 'inverse', 'inverse-square')
        valid_detection_samples = detection_samples in ('all', 'inverse', 'inverse-square', 'inverse-cube')
        if not (valid_stage_samples and valid_detection_samples):
            raise ValueError(f'Unknown stage samples "{stage_samples}" or detection samples "{detection_samples}"')
        self.C_detection: float = C
        self.C_aux: float = C_aux
        self.stage_C: str = stage_C
        self.stage_C_scales: Tuple[float, ...] = tuple(stage_C_scales)
        self.n_inner_splits: int = n_inner_splits
        self.stage_evidence_: Optional[np.ndarray] = None
        self.selected_scale_: Optional[float] = None
        self.inner_scores_: Optional[Dict[float, float]] = None
        self.protocol_: Optional[np.ndarray] = None
        self.sample_weight_: Optional[np.ndarray] = None
        self.stages: Tuple[..., int] = (0, 1, 2, 3, 4)
        self.C: np.ndarray = np.full(len(self.stages), C_aux)
        self.C[0] = C
        self.models = []
        self.alpha = None
        self.ay = None
        self.intercept = np.zeros(self.n_stages)
        self.a = np.ones(self.n_stages)
        self.b = np.zeros(self.n_stages)
        self.platt_scaling: bool = platt_scaling
        self.balanced: bool = balanced
        self.balanced_stages: bool = balanced_stages
        self.stage_samples: str = stage_samples
        self.detection_samples: str = detection_samples
        self.sharing: float = sharing
        self.random_state: int = random_state

    def encode_labels(self, annotations: List[Annotation]) -> np.ndarray:
        y = []
        for annot in annotations:
            grade = float(annot)
            if not annot.is_cancer:
                y.append([-1] * self.n_stages)
            else:
                if np.isnan(grade):
                    y.append([1] + [0] * (self.n_stages - 1))
                else:
                    found = False
                    for k, stage in enumerate(self.stages):
                        if stage <= grade < stage + 1:
                            y.append([1] * (k + 1) + [-1] * (self.n_stages - k - 1))
                            found = True
                            break
                    if not found:
                        raise ValueError(f'Unknown cancer grade "{grade}"')
            assert len(y[-1]) == self.n_stages
        return np.asarray(y, dtype=float)

    def fit_(self, K: np.ndarray, annotations: List[Annotation]) -> 'MultiStageSVM':

        stages = set()
        for annot in annotations:
            if annot.is_cancer:
                stage = float(annot)
                if not np.isnan(stage):
                    stages.add(int(stage))
        self.stages = tuple(sorted(list(stages)))

        n = len(K)
        self.y_signed = self.encode_labels(annotations)
        
        n_classes = self.y_signed.shape[1]
        if self.stage_C == 'evidence':
            self.stage_evidence_ = self.estimate_stage_evidence(K, self.y_signed)
        self.C = self.stage_regularization(self.y_signed)

        self.ay = np.zeros((n, n_classes), dtype=float)
        self.is_sv = np.zeros((n, n_classes), dtype=bool)

        self.models = []
        for c in range(n_classes):
            mask = (self.y_signed[:, c] != 0)
            y = (self.y_signed[:, c] > 0).astype(int)

            # Independent SVM of each sub-problem (the joint problem is solved below)
            model = SVC(
                kernel='precomputed', C=max(float(self.C[c]), 1e-12), class_weight='balanced',
                tol=1e-6, random_state=self.random_state
            )
            if (self.C[c] > 0) and np.any(y[mask]) and np.any(1 - y[mask]):
                model.fit(K[mask, :][:, mask], y[mask])

                v = np.zeros(int(np.sum(mask)))
                v[model.support_] = model.dual_coef_.flatten()
                self.ay[mask, c] += v
                self.is_sv[mask, c] = True

            self.models.append(model)

        self.alpha = np.abs(self.ay)
        self.ay = np.sum(self.ay, axis=1)

        self.refine_svm_solution(K)

        # Platt scaling (detection task only)
        self.b = np.zeros(self.n_stages)
        self.a = np.ones(self.n_stages)
        if self.platt_scaling:
            is_cancer = (self.y_signed[:, 0] > 0).astype(float)
            self.a[0], self.b[0] = fit_platt(self.decision_function(K), is_cancer)

        return self

    # `sample_weight` only concerns the detection task. `protocol`: also balance the stage boundaries for the protocol
    def fit(
            self,
            K: np.ndarray,
            annotations: List[Annotation],
            groups: Optional[np.ndarray] = None,
            sample_weight: Optional[np.ndarray] = None,
            protocol: Optional[np.ndarray] = None
    ) -> 'MultiStageSVM':
        self.protocol_ = None if protocol is None else np.asarray(protocol)
        self.sample_weight_ = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if self.stage_C == 'auto':
            self.select_stage_scale(K, annotations, groups)
        self.fit_(K, annotations)
        return self

    def _inner_folds(
            self,
            y: np.ndarray,
            groups: Optional[np.ndarray],
            n_splits: int
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        n_splits = int(min(n_splits, np.min(np.bincount(y, minlength=2))))
        if n_splits < 2:
            return []

        # Keep the groups together, provided that both classes are present in every fold
        if (groups is not None) and (len(np.unique(groups)) >= n_splits):
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            folds = list(cv.split(np.zeros(len(y)), y, groups=groups))
            if all(len(np.unique(y[va])) == 2 for _, va in folds):
                return folds

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        return list(cv.split(np.zeros(len(y)), y))

    def estimate_stage_evidence(self, K: np.ndarray, y_signed: np.ndarray) -> np.ndarray:

        # Only consider cancers of known stage
        staged = np.all(y_signed[:, 1:] != 0, axis=1) & (y_signed[:, 0] > 0)
        idx = np.where(staged)[0]

        evidence = np.zeros(y_signed.shape[1] - 1)
        for c in range(1, y_signed.shape[1]):
            y = (y_signed[idx, c] > 0).astype(int)
            folds = self._inner_folds(y, None, self.n_inner_splits)
            if len(folds) == 0:
                continue
            scores = np.zeros(len(idx))
            for tr, va in folds:
                model = SVC(kernel='precomputed', C=1.0, class_weight='balanced', random_state=self.random_state)
                model.fit(K[np.ix_(idx[tr], idx[tr])], y[tr])
                scores[va] = model.decision_function(K[np.ix_(idx[va], idx[tr])])
            evidence[c - 1] = max(0., 2 * roc_auc_score(y, scores) - 1)
        return evidence

    def select_stage_scale(self, K: np.ndarray, annotations: List[Annotation], groups: Optional[np.ndarray]) -> float:
        annotations = list(annotations)
        y = np.asarray([int(annot.is_cancer) for annot in annotations])
        if groups is not None:
            groups = np.asarray(groups)
        folds = self._inner_folds(y, groups, self.n_inner_splits)

        # Cross-validated AUROC of the detection task for each scale
        self.inner_scores_ = {}
        for scale in sorted(self.stage_C_scales):
            scores = np.zeros(len(y))
            for tr, va in folds:
                model = MultiStageSVM(
                    C=self.C_detection,
                    C_aux=scale,
                    stage_C='proportional',
                    platt_scaling=False,
                    balanced=self.balanced,
                    random_state=self.random_state,
                    balanced_stages=self.balanced_stages,
                    stage_samples=self.stage_samples,
                    detection_samples=self.detection_samples,
                    sharing=self.sharing
                )
                if self.protocol_ is not None:
                    model.protocol_ = self.protocol_[tr]
                if self.sample_weight_ is not None:
                    model.sample_weight_ = self.sample_weight_[tr]
                model.fit_(K[np.ix_(tr, tr)], [annotations[i] for i in tr])
                scores[va] = model.decision_function(K[np.ix_(va, tr)])
            self.inner_scores_[scale] = roc_auc_score(y, scores) if folds else np.nan

        # Smallest scale among the best ones
        valid = {scale: auroc for scale, auroc in self.inner_scores_.items() if np.isfinite(auroc)}
        if valid:
            best = max(valid.values())
            self.selected_scale_ = min(scale for scale, auroc in valid.items() if auroc >= best - 1e-12)
        else:
            self.selected_scale_ = float(self.C_aux)
        return self.selected_scale_

    def stage_regularization(self, y_signed: np.ndarray) -> np.ndarray:
        n_classes = y_signed.shape[1]
        scale = self.C_aux
        if (self.stage_C == 'auto') and (self.selected_scale_ is not None):
            scale = self.selected_scale_
        C = np.full(n_classes, float(scale))
        C[0] = self.C_detection
        power = MultiStageSVM.STAGE_C_POWERS[self.stage_C]
        if power == 0:
            return C

        # Fraction of the labelled samples of each sub-problem that belong to its minority class
        n_known = np.sum(y_signed != 0, axis=0)
        minority = np.minimum(np.sum(y_signed > 0, axis=0), np.sum(y_signed < 0, axis=0))
        fraction = minority / np.maximum(n_known, 1)
        ratio = fraction / fraction[0]
        C[1:] = scale * self.C_detection * ratio[1:] ** power

        if (self.stage_C == 'evidence') and (self.stage_evidence_ is not None):
            C[1:] *= self.stage_evidence_[:n_classes - 1]
        return C

    def upper_bounds(self) -> np.ndarray:
        n_stages = self.y_signed.shape[1]

        # Box constraints of each sub-problem, with balanced class weights
        ub = np.empty(self.y_signed.shape)
        for c in range(n_stages):
            ub[:, c] = float(self.C[c])
            known = (self.y_signed[:, c] != 0)
            ub[~known, c] = 0
            if self.balanced and (c == 0 or self.balanced_stages):
                for label in (1, -1):
                    mask = (self.y_signed[:, c] == label)
                    if np.any(mask):
                        ub[mask, c] *= np.sum(known) / (2 * np.sum(mask))

        # Detection task
        if self.sample_weight_ is not None:
            ub[:, 0] = float(self.C[0]) * self.sample_weight_ * (self.y_signed[:, 0] != 0)
        if self.detection_samples != 'all':
            self._weight_detection_samples(ub)

        # Stage boundaries
        for c in range(1, n_stages):
            if (self.protocol_ is not None) and self.balanced_stages:
                known = (self.y_signed[:, c] != 0)
                weights = protocol_balanced_weights(self.y_signed[known, c], self.protocol_[known])
                ub[known, c] = float(self.C[c]) * weights
            if self.stage_samples == 'adjacent':
                self._keep_adjacent_stages(ub, c)
            elif self.stage_samples != 'all':
                self._weight_stage_samples(ub, c)
        return ub

    # Position of the samples on the scale of the stages (0: control, c + 1: c-th stage)
    def _stage_positions(self) -> np.ndarray:
        return np.sum(self.y_signed > 0, axis=1)

    # Early cancers count more in the detection task, but the total weight of the cancers does not change
    def _weight_detection_samples(self, ub: np.ndarray) -> None:
        position = self._stage_positions()
        cancer = (self.y_signed[:, 0] > 0)
        staged = cancer & np.all(self.y_signed != 0, axis=1)
        if not np.any(staged):
            return
        power = MultiStageSVM.DISTANCE_POWERS[self.detection_samples]
        weight = np.ones(len(ub))
        weight[cancer] = 1.0 / np.abs(position[cancer] - 0.5) ** power

        # Cancers of unknown stage get the average weight
        weight[cancer & ~staged] = np.mean(weight[staged])
        ub[cancer, 0] *= weight[cancer] * np.sum(ub[cancer, 0]) / np.sum(weight[cancer] * ub[cancer, 0])

    # Boundary c only compares its two neighbouring stages. Each side keeps its total weight
    def _keep_adjacent_stages(self, ub: np.ndarray, c: int) -> None:
        position = self._stage_positions()
        for label, neighbour in ((1, c + 1), (-1, c)):
            side = (self.y_signed[:, c] == label)
            near = side & (position == neighbour)
            total = np.sum(ub[side, c])
            kept = np.sum(ub[near, c])
            if kept > 0:
                ub[side & ~near, c] = 0
                ub[near, c] *= total / kept

    # The samples closest to boundary c count more. Each side keeps its total weight
    def _weight_stage_samples(self, ub: np.ndarray, c: int) -> None:
        position = self._stage_positions()
        power = MultiStageSVM.DISTANCE_POWERS[self.stage_samples]
        weight = 1.0 / np.abs(position - (c + 0.5)) ** power
        for label in (1, -1):
            side = (self.y_signed[:, c] == label)
            total = np.sum(ub[side, c])
            weighted = np.sum(weight[side] * ub[side, c])
            if weighted > 0:
                ub[side, c] *= weight[side] * total / weighted

    # Dual of the multi-stage SVM: max sum_ik a_ik - 1/2 sum_ik,jl a_ik a_jl y_ik y_jl S_kl K_ij
    # s.t. 0 <= a_ik <= C_ik and sum_i a_ik y_ik = 0 for each k, where S_kl = 1 if k = l, and `sharing` otherwise
    def refine_svm_solution(self, K: np.ndarray) -> None:
        ub = self.upper_bounds()
        self.alpha = solve_joint_dual(K, self.y_signed, ub, sharing=self.sharing)
        if self.alpha is None:
            self.alpha = self._solve_qp(K, ub)

        # Direction of each sub-problem (0: detection task)
        ay = self.alpha * self.y_signed
        directions = self.sharing * np.sum(ay, axis=1, keepdims=True) + (1 - self.sharing) * ay
        self.ay = directions[:, 0]

        # Compute intercepts
        y_pred = K @ directions
        n_stages = self.y_signed.shape[1]
        self.intercept = np.zeros(n_stages)
        for c in range(n_stages):
            self.intercept[c] = kkt_intercept(self.y_signed[:, c], y_pred[:, c], self.alpha[:, c], ub[:, c])

    # Same dual, with a general solver (used if numba is not installed)
    def _solve_qp(self, K: np.ndarray, ub: np.ndarray) -> np.ndarray:
        n, n_stages = self.y_signed.shape

        # Only keep the variables that are not fixed at 0, otherwise the constraint matrix is rank-deficient
        y = self.y_signed.flatten()
        ub = ub.flatten()
        active = (y != 0) & (ub > 0)
        rows, cols = np.divmod(np.arange(n * n_stages), n_stages)
        rows = rows[active]
        cols = cols[active]
        y = y[active]
        ub = ub[active]
        lb = np.zeros(len(y))

        # Hessian of the coupled dual
        same_problem = (cols[:, np.newaxis] == cols[np.newaxis, :])
        Q0 = np.outer(y, y) * K[np.ix_(rows, rows)] * np.where(same_problem, 1.0, self.sharing)
        p = -np.ones(len(y))

        # One equality constraint per sub-problem
        A = np.zeros((n_stages, len(y)))
        A[cols, np.arange(len(y))] = y
        A = A[np.any(A != 0, axis=1)]
        b = np.zeros(len(A))

        # Q0 is singular: add a small ridge, and increase it if the solver fails
        alpha_active = None
        x0 = np.clip(np.zeros(len(y)), lb, ub)
        for ridge in (1e-7, 1e-5, 1e-3):
            Q = Q0 + ridge * np.trace(Q0) / len(Q0) * np.eye(len(Q0))
            try:
                alpha_active = solve_qp(Q, p, A, b, lb, ub, x0)
            except Exception:
                alpha_active = None
            if alpha_active is not None:
                break
        if alpha_active is None:
            raise RuntimeError('The QP solver failed to solve the multi-stage SVM dual problem')

        alpha = np.zeros((n, n_stages))
        alpha[rows, cols] = np.clip(alpha_active, lb, ub)
        return alpha

    def decision_function(self, K: np.ndarray) -> np.ndarray:
        y_pred = np.sum(self.ay[np.newaxis, :] * K, axis=1)
        return y_pred + self.intercept[0]

    def predict(self, K: np.ndarray) -> np.ndarray:
        return (self.predict_proba(K)[:, 1] > 0.5).astype(int)

    def predict_proba(self, K: np.ndarray) -> np.ndarray:
        y_proba = scipy.special.expit(self.a[0] * self.decision_function(K) + self.b[0])
        return np.asarray([1 - y_proba, y_proba]).T

    @property
    def n_stages(self) -> int:
        return max(1, len(self.stages))


# Sequential minimal optimization for hinges with any target (compiled with numba).
# Hinge h: sample I[h], task T[h], side Y[h], target P[h] and upper bound U[h]
def _smo_hinges(
        K: np.ndarray,
        I: np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        P: np.ndarray,
        U: np.ndarray,
        sharing: float,
        n_tasks: int,
        tol: float,
        max_iter: int
) -> Tuple[np.ndarray, bool]:
    n = len(K)
    m = len(I)
    a = np.zeros(m)

    # Decision values: all tasks together, and each one alone
    f = np.zeros(n)
    own = np.zeros((n_tasks, n))

    high = np.empty(n_tasks)
    low = np.empty(n_tasks)
    first = np.empty(n_tasks, np.int64)
    for _ in range(max_iter):

        # Most violating task c, and its most violating hinge i
        high[:] = -1e300
        low[:] = 1e300
        first[:] = -1
        for h in range(m):
            c = T[h]
            v = P[h] - sharing * f[I[h]] - (1 - sharing) * own[c, I[h]]
            if Y[h] > 0:
                can_increase = (a[h] < U[h])
                can_decrease = (a[h] > 0)
            else:
                can_increase = (a[h] > 0)
                can_decrease = (a[h] < U[h])
            if can_increase and v > high[c]:
                high[c] = v
                first[c] = h
            if can_decrease and v < low[c]:
                low[c] = v
        c = int(np.argmax(high - low))
        if high[c] - low[c] <= tol:
            return a, True

        # Second hinge j: largest decrease of the objective
        i = first[c]
        j = -1
        best = -1.
        step = 0.
        for h in range(m):
            if T[h] != c:
                continue
            if Y[h] > 0:
                can_decrease = (a[h] > 0)
            else:
                can_decrease = (a[h] < U[h])
            if can_decrease:
                b = high[c] - (P[h] - sharing * f[I[h]] - (1 - sharing) * own[c, I[h]])
                if b > 0:
                    eta = max(K[I[i], I[i]] + K[I[h], I[h]] - 2 * K[I[i], I[h]], 1e-10)
                    if b * b / eta > best:
                        best = b * b / eta
                        j = h
                        step = b / eta

        # Largest step allowed by the bounds
        step = min(step, U[i] - a[i] if Y[i] > 0 else a[i])
        step = min(step, a[j] if Y[j] > 0 else U[j] - a[j])

        # Update both dual variables, then the decision values
        for h, sign in ((i, 1.), (j, -1.)):
            z = a[h] + sign * Y[h] * step
            if z < 1e-12 * U[h]:
                z = 0.
            if z > U[h] * (1 - 1e-12):
                z = U[h]
            a[h] = z
        for q in range(n):
            change = step * (K[I[i], q] - K[I[j], q])
            f[q] += change
            own[c, q] += change
    return a, False


# Hinges of a task: samples, sides, targets, upper bounds.
# Side +1: the decision value must be at least the target, side -1: at most the target
Hinges = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


# Kernel machine with several tasks: min 1/2 (regularization) + sum_h U_h max(0, Y_h (P_h - g_t(x_h))).
# Returns the coefficients of the samples (samples x tasks) and the intercepts of the tasks
def solve_hinge_dual(
        K: np.ndarray,
        tasks: Sequence[Hinges],
        sharing: float = 1.0,
        tol: float = 1e-5,
        max_iter: int = 4000000
) -> Tuple[np.ndarray, np.ndarray]:
    if 'smo-hinges' not in _compiled:
        import numba
        _compiled['smo-hinges'] = numba.njit(cache=True)(_smo_hinges)

    # Concatenate the hinges of all tasks
    n_tasks = len(tasks)
    I = np.concatenate([task[0] for task in tasks])
    Y = np.concatenate([task[1] for task in tasks])
    P = np.concatenate([task[2] for task in tasks])
    U = np.concatenate([task[3] for task in tasks])
    T = np.repeat(np.arange(n_tasks), [len(task[0]) for task in tasks])

    # Remove the hinges without weight
    keep = (U > 0)
    I = I[keep].astype(np.int64)
    Y = Y[keep].astype(float)
    P = P[keep].astype(float)
    U = U[keep].astype(float)
    T = T[keep].astype(np.int64)

    # Solve optimization problem
    K = np.ascontiguousarray(K, dtype=float)
    alpha, converged = _compiled['smo-hinges'](K, I, T, Y, P, U, float(sharing), n_tasks, tol, max_iter)
    if not converged:
        warnings.warn('The SMO solver did not converge')
    ay = np.zeros((len(K), n_tasks))
    np.add.at(ay, (I, T), alpha * Y)
    directions = sharing * np.sum(ay, axis=1, keepdims=True) + (1 - sharing) * ay

    # Compute intercepts
    residual = P - (K @ directions)[I, T]
    intercepts = np.zeros(n_tasks)
    for t in range(n_tasks):
        can_increase = (T == t) & np.where(Y > 0, alpha < U, alpha > 0)
        can_decrease = (T == t) & np.where(Y > 0, alpha > 0, alpha < U)
        bounds = []
        if np.any(can_increase):
            bounds.append(np.max(residual[can_increase]))
        if np.any(can_decrease):
            bounds.append(np.min(residual[can_decrease]))
        if len(bounds) > 0:
            intercepts[t] = np.mean(bounds)
    return directions, intercepts


def _identity(x: np.ndarray) -> np.ndarray:
    return x


def _log_burden(tf: np.ndarray) -> np.ndarray:
    return np.log1p(tf / 0.01)


def _inverse_log_burden(z: np.ndarray) -> np.ndarray:
    return 0.01 * np.expm1(z)


# Classification and regression SVM with a hidden tumour burden z_i, of which the ichorCNA tumour fraction t_i is only
# a lower bound: min 1/2 |w|^2 + sum_i C_i max(0, 1 - y_i f(x_i))
#                    + C_burden sum_i C_i [max(0, |z_i - g(x_i)| - epsilon) + prior (z_i - h(t_i))]
# s.t. h(t_i) <= z_i <= h(1) for the cancers and z_i = 0 for the controls, where f is the detection task and g the burden
class CARSVM(BaseEstimator, ClassifierMixin):

    # Tumour fraction whose target is `scale`
    REFERENCE_TF = 0.1

    # Functions h and their inverses
    TRANSFORMS = {
        'linear': (_identity, _identity),
        'log': (_log_burden, _inverse_log_burden)
    }

    # `prior`: 0 for a free burden above the bound, 1 for a regression on the tumour fraction.
    # `noise_quantile`: quantile of the tumour fraction of the controls, subtracted from the tumour fractions.
    # `hard_samples`: cancers with a low tumour fraction count more in the detection task
    def __init__(
            self,
            C: float = 1.,
            C_burden: float = 30.,
            prior: float = 0.,
            sharing: float = 0.3,
            transform: str = 'log',
            scale: float = 3.,
            noise_quantile: Optional[float] = None,
            epsilon: float = 0.1,
            hard_samples: bool = True,
            platt_scaling: bool = False
    ):
        self.C: float = C
        self.C_burden: float = C_burden
        self.prior: float = prior
        self.sharing: float = sharing
        self.transform: str = transform
        self.scale: float = scale
        self.noise_quantile: Optional[float] = noise_quantile
        self.epsilon: float = epsilon
        self.hard_samples: bool = hard_samples
        self.platt_scaling: bool = platt_scaling

    def _target(self, tf: np.ndarray) -> np.ndarray:
        h = CARSVM.TRANSFORMS[self.transform][0]
        return self.scale * h(np.asarray(tf, dtype=float)) / h(CARSVM.REFERENCE_TF)

    # Hinges of the detection task and of the burden task
    def tasks(self, y: np.ndarray, tf: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> List[Hinges]:
        y = (np.asarray(y) > 0)
        tf = np.asarray(tf, dtype=float)
        if sample_weight is None:
            sample_weight = compute_sample_weights(y)
        else:
            sample_weight = np.asarray(sample_weight, dtype=float)
        observed = np.isfinite(tf)
        tf_filled = np.nan_to_num(tf, nan=0.)

        # Lower bound of the burden
        bound = tf_filled
        if self.noise_quantile is not None:
            controls = tf[~y & observed]
            noise = np.quantile(controls, self.noise_quantile) if len(controls) > 0 else 0.
            bound = np.maximum(bound - noise, 0.)
        self.bound_ = np.where(y, self._target(bound), 0.)

        # Detection task
        samples = np.arange(len(y))
        side = np.where(y, 1., -1.)
        U = sample_weight.copy()
        if self.hard_samples:
            q = np.where(y & observed, 1 / (0.5 + self._target(tf_filled) / self.scale) ** 2, 1.)
            if np.any(y & observed):
                q[y & ~observed] = np.mean(q[y & observed])
            U[y] *= q[y] * np.sum(U[y]) / np.sum(q[y] * U[y])
        detection = (samples, side, side, self.C * U)

        # Burden task: above the bound for all samples, then for the cancers close to the bound (prior) and
        # at most 100%, and finally no burden for the controls
        C = self.C * self.C_burden * sample_weight
        prior = np.where(observed, min(self.prior, 1.), 0.)
        highest = float(self._target(1.))
        n_cancers = np.sum(y)
        n_controls = np.sum(~y)
        burden = (
            np.concatenate([samples, samples[y], samples[y], samples[~y]]),
            np.concatenate([np.full(len(y), 1.), np.full(2 * n_cancers + n_controls, -1.)]),
            np.concatenate([
                self.bound_ - self.epsilon,
                self.bound_[y] + self.epsilon,
                np.full(n_cancers, highest + self.epsilon),
                np.full(n_controls, self.epsilon)
            ]),
            np.concatenate([C, (C * prior)[y], (C * (1 - prior))[y], C[~y]])
        )
        return [detection, burden]

    def fit(
            self,
            K: np.ndarray,
            y: np.ndarray,
            tf: np.ndarray,
            sample_weight: Optional[np.ndarray] = None
    ) -> 'CARSVM':
        self.y_ = (np.asarray(y) > 0)
        tasks = self.tasks(y, tf, sample_weight)
        self.coef_, self.intercept_ = solve_hinge_dual(K, tasks, sharing=self.sharing)

        # Platt scaling
        self.a_ = 1.
        self.b_ = 0.
        if self.platt_scaling:
            self.a_, self.b_ = fit_platt(self.decision_function(K), self.y_)
        return self

    def decision_function(self, K: np.ndarray) -> np.ndarray:
        return K @ self.coef_[:, 0] + self.intercept_[0]

    def predict(self, K: np.ndarray) -> np.ndarray:
        return (self.decision_function(K) > 0).astype(int)

    def predict_proba(self, K: np.ndarray) -> np.ndarray:
        y_proba = scipy.special.expit(self.a_ * self.decision_function(K) + self.b_)
        return np.asarray([1 - y_proba, y_proba]).T
