from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.special
import scipy.stats
from sklearn.metrics import average_precision_score, roc_curve


def _midrank(x: np.ndarray) -> np.ndarray:
    idx = np.argsort(x, kind='mergesort')
    z = x[idx]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while (j < n) and (z[j] == z[i]):
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[idx] = t
    return out


# Fast DeLong algorithm (Sun & Xu, 2014). Scores have shape (n_classifiers, n_samples)
def _delong(y: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(bool)
    pos = scores[:, y]
    neg = scores[:, ~y]
    m = pos.shape[1]
    n = neg.shape[1]

    # Ranks among the cases, among the controls, and among all samples
    tx, ty, tz = [], [], []
    for r in range(scores.shape[0]):
        tx.append(_midrank(pos[r]))
        ty.append(_midrank(neg[r]))
        tz.append(_midrank(np.concatenate([pos[r], neg[r]])))
    tx = np.asarray(tx)
    ty = np.asarray(ty)
    tz = np.asarray(tz)

    aucs = (np.sum(tz[:, :m], axis=1) / m - (m + 1) / 2.) / n

    # Covariance of the AUROCs
    v01 = (tz[:, :m] - tx) / n
    v10 = 1. - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    cov = sx / m + sy / n
    return aucs, cov


# Weighted average of the AUROCs of the strata (weights: number of case-control pairs).
# Strata are independent, so the variances add up with squared weights
def _stratified_delong(y: np.ndarray, scores: np.ndarray, strata: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(int)
    strata = np.asarray(strata)

    n_pairs, aucs, covs = [], [], []
    for s in np.unique(strata):
        mask = (strata == s)
        n_cases = int(np.sum(y[mask] == 1))
        n_controls = int(np.sum(y[mask] == 0))
        if min(n_cases, n_controls) >= 2:
            auc, cov = _delong(y[mask], scores[:, mask])
            n_pairs.append(n_cases * n_controls)
            aucs.append(auc)
            covs.append(cov)

    total = sum(n_pairs)
    pooled_auc = 0
    pooled_cov = 0
    for n, auc, cov in zip(n_pairs, aucs, covs):
        pooled_auc = pooled_auc + n / total * auc
        pooled_cov = pooled_cov + (n / total) ** 2 * cov
    return pooled_auc, pooled_cov


# Two-sided test for the difference between two correlated AUROCs
def _delong_p_value(aucs: np.ndarray, cov: np.ndarray) -> Tuple[float, float]:
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return 0.0, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(z), float(2 * scipy.stats.norm.sf(abs(z)))


# The confidence interval is computed on the logit scale, to stay within [0, 1]
def auroc_ci(y: np.ndarray, score: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float]:
    aucs, cov = _delong(y, np.asarray(score, dtype=float)[np.newaxis, :])
    auc = float(aucs[0])
    var = float(cov[0, 0])
    if (auc <= 0) or (auc >= 1) or (var <= 0):
        return auc, auc, auc
    z = scipy.stats.norm.ppf(1 - alpha / 2)
    eta = np.log(auc / (1 - auc))
    se = np.sqrt(var) / (auc * (1 - auc))
    lb = scipy.special.expit(eta - z * se)
    ub = scipy.special.expit(eta + z * se)
    return auc, float(lb), float(ub)


def delong_test(y: np.ndarray, score1: np.ndarray, score2: np.ndarray) -> Tuple[float, float]:
    aucs, cov = _delong(y, np.asarray([score1, score2], dtype=float))
    return _delong_p_value(aucs, cov)


# Only cases and controls of the same stratum (e.g. library preparation protocol) are compared
def stratified_auroc_ci(
        y: np.ndarray,
        score: np.ndarray,
        strata: np.ndarray,
        alpha: float = 0.05
) -> Tuple[float, float, float]:
    aucs, cov = _stratified_delong(y, np.asarray([score], dtype=float), strata)
    auc = float(aucs[0])
    se = float(np.sqrt(cov[0, 0]))
    if (not (0 < auc < 1)) or (se == 0):
        return auc, auc, auc
    z = scipy.stats.norm.ppf(1 - alpha / 2)
    eta = np.log(auc / (1 - auc))
    se = se / (auc * (1 - auc))
    lb = scipy.special.expit(eta - z * se)
    ub = scipy.special.expit(eta + z * se)
    return auc, float(lb), float(ub)


def stratified_delong_test(
        y: np.ndarray,
        score1: np.ndarray,
        score2: np.ndarray,
        strata: np.ndarray
) -> Tuple[float, float]:
    aucs, cov = _stratified_delong(y, np.asarray([score1, score2], dtype=float), strata)
    return _delong_p_value(aucs, cov)


def _stratified_bootstrap_indices(y: np.ndarray, n_bootstrap: int, rng: np.random.Generator) -> Iterable[np.ndarray]:
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    for _ in range(n_bootstrap):
        pos_idx = rng.choice(pos, len(pos))
        neg_idx = rng.choice(neg, len(neg))
        yield np.concatenate([pos_idx, neg_idx])


# Methods: "logit" (Boyd et al., 2013; good coverage for small cohorts) or "bootstrap" (stratified, percentile interval)
def aupr_ci(y: np.ndarray, score: np.ndarray, alpha: float = 0.05, method: str = 'logit',
            n_bootstrap: int = 2000, random_state: int = 0) -> Tuple[float, float, float]:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    ap = float(average_precision_score(y, score))

    if method == 'logit':
        if (ap <= 0) or (ap >= 1):
            return ap, ap, ap
        n_pos = int(np.sum(y))
        z = scipy.stats.norm.ppf(1 - alpha / 2)
        eta = np.log(ap / (1 - ap))
        tau = 1. / np.sqrt(n_pos * ap * (1 - ap))
        lb = scipy.special.expit(eta - z * tau)
        ub = scipy.special.expit(eta + z * tau)
        return ap, float(lb), float(ub)

    rng = np.random.default_rng(random_state)
    values = []
    for idx in _stratified_bootstrap_indices(y, n_bootstrap, rng):
        values.append(average_precision_score(y[idx], score[idx]))
    lb, ub = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return ap, float(lb), float(ub)


# Paired stratified bootstrap: both classifiers are evaluated on the same resampled cohorts, and the
# differences are centered to have mean zero under H0. Returns the observed difference and the p-value
def paired_aupr_test(y: np.ndarray, score1: np.ndarray, score2: np.ndarray, n_bootstrap: int = 5000,
                     random_state: int = 0) -> Tuple[float, float]:
    y = np.asarray(y).astype(int)
    score1 = np.asarray(score1, dtype=float)
    score2 = np.asarray(score2, dtype=float)
    observed = average_precision_score(y, score1) - average_precision_score(y, score2)

    rng = np.random.default_rng(random_state)
    diffs = []
    for idx in _stratified_bootstrap_indices(y, n_bootstrap, rng):
        ap1 = average_precision_score(y[idx], score1[idx])
        ap2 = average_precision_score(y[idx], score2[idx])
        diffs.append(ap1 - ap2)
    diffs = np.asarray(diffs)

    centered = diffs - np.mean(diffs)
    p = (1 + np.sum(np.abs(centered) >= abs(observed))) / (1 + n_bootstrap)
    return float(observed), float(min(1.0, p))


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    z = scipy.stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    lb = min(p, max(0., centre - half))
    ub = max(p, min(1., centre + half))
    return float(lb), float(ub)


# Calls are made with score > threshold
def threshold_at_specificity(control_scores: np.ndarray, specificity: float) -> float:
    s = np.asarray(control_scores, dtype=float)
    s = np.sort(s[np.isfinite(s)])
    k = int(np.ceil(specificity * len(s))) - 1
    k = min(max(k, 0), len(s) - 1)
    return float(s[k])


# Thresholds are set on the reference controls (e.g. cross-validated scores of the training controls)
# if they are given, and otherwise on the controls of the evaluated cohort (optimistic)
def sensitivity_at_specificity(
        y: np.ndarray,
        score: np.ndarray,
        specificities: Sequence[float] = (0.90, 0.95, 0.98),
        strata: Optional[np.ndarray] = None,
        reference_control_scores: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    if reference_control_scores is None:
        reference = score[y == 0]
    else:
        reference = np.asarray(reference_control_scores, dtype=float)
    if strata is None:
        strata = np.full(len(y), 'All', dtype=object)
    strata = np.asarray(strata, dtype=object)

    labels = ['All']
    for s in pd.unique(strata[y == 1]):
        if s != 'All':
            labels.append(s)
    n_controls = int(np.sum(y == 0))

    rows = []
    for specificity in specificities:
        threshold = threshold_at_specificity(reference, specificity)
        tn = int(np.sum(score[y == 0] <= threshold))
        specificity_lb, specificity_ub = wilson_ci(tn, n_controls)
        for label in labels:
            mask = (y == 1)
            if label != 'All':
                mask = mask & (strata == label)
            n = int(np.sum(mask))
            k = int(np.sum(score[mask] > threshold))
            lb, ub = wilson_ci(k, n)
            rows.append({
                'target_specificity': specificity,
                'threshold': threshold,
                'observed_specificity': tn / max(1, n_controls),
                'specificity_lb': specificity_lb,
                'specificity_ub': specificity_ub,
                'stratum': label,
                'n': n,
                'detected': k,
                'sensitivity': k / n if n > 0 else np.nan,
                'sensitivity_lb': lb,
                'sensitivity_ub': ub,
            })
    return pd.DataFrame(rows)


@dataclass
class ClassifierSummary:
    name: str
    auroc: float
    auroc_lb: float
    auroc_ub: float
    aupr: float
    aupr_lb: float
    aupr_ub: float
    delong_p: float = np.nan
    aupr_p: float = np.nan


# AUROC over the case-control pairs of the same stratum (e.g. sequencing batch).
# The p-value is obtained by permuting the labels within strata
def stratified_auroc(y: np.ndarray, score: np.ndarray, strata: np.ndarray, n_permutations: int = 10000,
                     random_state: int = 0) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    strata = np.asarray(strata)

    # Only the strata with both classes contribute
    groups, ranks, n_cases = [], [], []
    n_pairs = 0
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        k = int(np.sum(y[idx]))
        if 0 < k < len(idx):
            groups.append(idx)
            ranks.append(scipy.stats.rankdata(score[idx]))
            n_cases.append(k)
            n_pairs += k * (len(idx) - k)

    # Mann-Whitney U statistics, summed over strata
    def pooled_auroc(labels: np.ndarray) -> float:
        u = 0
        for idx, r, k in zip(groups, ranks, n_cases):
            u += np.sum(r[labels[idx] == 1]) - k * (k + 1) / 2
        return float(u / n_pairs)

    observed = pooled_auroc(y)
    rng = np.random.default_rng(random_state)
    null = np.empty(n_permutations)
    for b in range(n_permutations):
        y_perm = y.copy()
        for idx in groups:
            y_perm[idx] = rng.permutation(y[idx])
        null[b] = pooled_auroc(y_perm)
    p = (1 + np.sum(np.abs(null - 0.5) >= abs(observed - 0.5))) / (1 + n_permutations)
    return {'auroc': observed, 'p_value': float(p), 'n_pairs': n_pairs, 'n_strata': len(groups)}


def _batch_medians(values: np.ndarray, batches: np.ndarray, mask: np.ndarray, min_samples: int) -> np.ndarray:
    medians = []
    for batch in np.unique(batches[mask]):
        in_batch = mask & (batches == batch)
        if np.sum(in_batch) >= min_samples:
            medians.append(np.median(values[in_batch]))
    return np.asarray(medians)


# Mann-Whitney U test between batch medians, for two groups that were never sequenced together
def batch_level_test(
        values: np.ndarray,
        is_case: np.ndarray,
        batches: np.ndarray,
        min_samples: int = 1
) -> Dict[str, float]:
    values = np.asarray(values, dtype=float)
    is_case = np.asarray(is_case, dtype=bool)
    batches = np.asarray(batches).astype(str)

    cases = _batch_medians(values, batches, is_case, min_samples)
    controls = _batch_medians(values, batches, ~is_case, min_samples)
    test = scipy.stats.mannwhitneyu(cases, controls)
    return {
        'n_batches_cases': len(cases),
        'n_batches_controls': len(controls),
        'auroc_batches': float(test.statistic / len(cases) / len(controls)),
        'p_batches': float(test.pvalue),
        'lowest_case_batch': np.min(cases),
        'highest_control_batch': np.max(controls),
    }


# AUROC and AUPR of each classifier with 95% confidence intervals, and paired tests against the reference.
# Each classifier is evaluated (and compared with the reference) on the samples it scored
def compare_classifiers(y: np.ndarray, scores: Dict[str, np.ndarray], reference: Optional[str] = None,
                        n_bootstrap: int = 5000, aupr_method: str = 'logit') -> pd.DataFrame:
    y = np.asarray(y)
    rows, n_scored = [], []
    for name, score in scores.items():
        keep = np.isfinite(np.asarray(score, dtype=float))
        y_kept = y[keep]
        score = np.asarray(score)[keep]
        n_scored.append(int(np.sum(keep)))

        auc, auc_lb, auc_ub = auroc_ci(y_kept, score)
        ap, ap_lb, ap_ub = aupr_ci(y_kept, score, method=aupr_method)
        row = ClassifierSummary(name, auc, auc_lb, auc_ub, ap, ap_lb, ap_ub)
        if (reference is not None) and (name != reference):
            reference_score = np.asarray(scores[reference])[keep]
            row.delong_p = delong_test(y_kept, reference_score, score)[1]
            row.aupr_p = paired_aupr_test(y_kept, reference_score, score, n_bootstrap=n_bootstrap)[1]
        rows.append(row.__dict__)

    table = pd.DataFrame(rows).set_index('name')
    if min(n_scored) < len(y):
        table['n'] = n_scored
    return table


# Same table, with the stratified AUROCs and their tests against the reference in the first columns
def compare_stratified(y: np.ndarray, scores: Dict[str, np.ndarray], strata: np.ndarray,
                       reference: Optional[str] = None, n_bootstrap: int = 5000) -> pd.DataFrame:
    table = compare_classifiers(y, scores, reference=reference, n_bootstrap=n_bootstrap)
    y = np.asarray(y)
    strata = np.asarray(strata)

    aucs, lbs, ubs, p_values = [], [], [], []
    for name, score in scores.items():
        score = np.asarray(score, dtype=float)
        keep = np.isfinite(score)
        auc, lb, ub = stratified_auroc_ci(y[keep], score[keep], strata[keep])
        aucs.append(auc)
        lbs.append(lb)
        ubs.append(ub)
        if (reference is None) or (name == reference):
            p_values.append(np.nan)
        else:
            reference_score = np.asarray(scores[reference], dtype=float)[keep]
            p_values.append(stratified_delong_test(y[keep], reference_score, score[keep], strata[keep])[1])

    table.insert(0, 'stratified_auroc', aucs)
    table.insert(1, 'stratified_lb', lbs)
    table.insert(2, 'stratified_ub', ubs)
    table.insert(3, 'stratified_p', p_values)
    return table


# Both ends of the vertical steps of a ROC curve at each false positive rate of the grid
def _roc_steps(grid: np.ndarray, fpr: np.ndarray, tpr: np.ndarray) -> np.ndarray:
    steps = []
    for x in grid:
        mask = (fpr == x)
        if np.any(mask):
            steps.append(np.min(tpr[mask]))
            steps.append(np.max(tpr[mask]))
        else:
            value = np.interp(x, fpr, tpr)
            steps.append(value)
            steps.append(value)
    return np.asarray(steps)


# Average of the ROC curves of the strata, weighted by their number of case-control pairs.
# The area under this curve is the stratified AUROC
def stratified_roc_curve(y: np.ndarray, score: np.ndarray, strata: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    strata = np.asarray(strata)

    n_pairs, fprs, tprs = [], [], []
    for s in np.unique(strata):
        mask = (strata == s)
        n_cases = np.sum(y[mask] == 1)
        n_controls = np.sum(y[mask] == 0)
        if min(n_cases, n_controls) >= 2:
            fpr, tpr, _ = roc_curve(y[mask], score[mask], drop_intermediate=False)
            n_pairs.append(n_cases * n_controls)
            fprs.append(fpr)
            tprs.append(tpr)

    total = sum(n_pairs)
    grid = np.unique(np.concatenate(fprs))
    average = 0
    for n, fpr, tpr in zip(n_pairs, fprs, tprs):
        average = average + n / total * _roc_steps(grid, fpr, tpr)
    return np.repeat(grid, 2), average


def format_p(p: float) -> str:
    if p is None or np.isnan(p):
        return ''
    if p < 1e-3:
        mantissa, exponent = f'{p:.1e}'.split('e')
        return rf'$p = {mantissa} \times 10^{{{int(exponent)}}}$'
    return rf'$p = {p:.3f}$'
