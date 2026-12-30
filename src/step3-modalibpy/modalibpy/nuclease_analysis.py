from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import FactorAnalysis

from .end_motifs import EndMotifHistograms, compute_f_profiles, uint8_motif_to_str
from .modalities.jaggedness import length_standardized_jag_index, length_weights
from .stats import stratified_auroc


NUCLEASES = ['DFFB', 'DNASE1', 'DNASE1L3']

FEATURE_SOURCES = {
    'CGN/NCG ratio': 'End motifs',
    '(A/G)NN(C/T) ends': 'End motifs',
    '(CG+TG)NN ends': 'End motifs',
    'CCNN ends': 'End motifs',
    'Jag index': 'Jaggedness',
    'Subnucleosomal (<150 bp)': 'Fragment lengths',
    'Nucleosomal (150-189 bp)': 'Fragment lengths',
    'Oligonucleosomal (>=190 bp)': 'Fragment lengths',
    'CpG methylation': 'Methylation',
}

# Expected direction of the effect of each nuclease on each feature, 0 if none (Han et al. 2020, Han & Lo 2021, Zhou et
# al. 2022, Ding et al. 2022). Jaggedness: knockout mice, for 70-200 bp (Jiang et al. 2020, Clin Chem 2022;68:917)
THEORETICAL_SIGNS = pd.DataFrame(
    [
        [-1, 1, -1, -1, 0, -1, -1, 1, 0],     # DFFB
        [-1, -1, 1, -1, 1, 1, -1, -1, -1],    # DNASE1
        [1, -1, -1, 1, -1, -1, 1, -1, 1],     # DNASE1L3
    ],
    index=NUCLEASES,
    columns=list(FEATURE_SOURCES.keys())
)

# Signs of the first manuscript for the jag index, for a sensitivity analysis
THEORETICAL_SIGNS_ORIGINAL = THEORETICAL_SIGNS.copy()
THEORETICAL_SIGNS_ORIGINAL['Jag index'] = [-1, -1, 1]


def nuclease_features(data, reference: Optional[np.ndarray] = None) -> pd.DataFrame:

    # End motifs
    emh = EndMotifHistograms(np.asarray(data['End-motif probability (5 prime)'], dtype=float))

    # Fragment lengths
    counts = np.asarray(data['Fragment length counts'], dtype=float)
    total = np.sum(counts[:, 40:500], axis=1)

    # Average methylation, weighted by the number of CpGs
    n_cpgs = np.asarray(data['CpG count'], dtype=float)
    methylation = np.asarray(data['CpG Methylation (first moment)'], dtype=float)
    methylation = np.nansum(methylation * n_cpgs, axis=1) / np.sum(n_cpgs, axis=1)

    # Jaggedness
    weights = length_weights(data, reference=reference)
    jag = length_standardized_jag_index(data, weights)

    return pd.DataFrame({
        'CGN/NCG ratio': emh['CGNN'] / emh['NCGN'],
        '(A/G)NN(C/T) ends': emh['ANNC'] + emh['ANNT'] + emh['GNNC'] + emh['GNNT'],
        '(CG+TG)NN ends': emh['CGNN'] + emh['TGNN'],
        'CCNN ends': emh['CCNN'],
        'Jag index': jag,
        'Subnucleosomal (<150 bp)': np.sum(counts[:, 40:150], axis=1) / total,
        'Nucleosomal (150-189 bp)': np.sum(counts[:, 150:190], axis=1) / total,
        'Oligonucleosomal (>=190 bp)': np.sum(counts[:, 190:500], axis=1) / total,
        'CpG methylation': methylation,
    })


# Contributions (%) of the F-profiles of Zhou et al. (2023). Profile I: DNASE1L3, II: DNASE1, III to VI: DFFB and others
def end_motif_nuclease_activities(data) -> pd.DataFrame:
    F = compute_f_profiles(np.asarray(data['End-motif probability (5 prime)'], dtype=float)) * 100
    return pd.DataFrame({
        'DNASE1L3': F[:, 0],
        'DNASE1': F[:, 1],
        'DFFB': np.sum(F[:, 2:], axis=1)
    })


# Percentage of CC-ends, T-ends and A-ends, as in the knockout studies (Han et al. 2020)
def end_base_nuclease_markers(data) -> pd.DataFrame:
    X = np.asarray(data['End-motif probability (5 prime)'], dtype=float)
    X = X / np.sum(X, axis=1)[:, np.newaxis]
    motifs = np.asarray([uint8_motif_to_str(k) for k in range(X.shape[1])])
    markers = {}
    for nuclease, prefix in [('DNASE1L3', 'CC'), ('DNASE1', 'T'), ('DFFB', 'A')]:
        mask = np.char.startswith(motifs, prefix)
        markers[nuclease] = 100. * np.sum(X[:, mask], axis=1)
    return pd.DataFrame(markers)


# Most cancers were prepared with the same protocol: cancers and controls are compared within each protocol
def group_differences_by_protocol(activities: pd.DataFrame, y: np.ndarray, protocol: np.ndarray) -> pd.DataFrame:
    y = np.asarray(y)
    protocol = np.asarray(protocol)
    protocols = np.unique(protocol)
    covariates = np.column_stack([(protocol == p).astype(float) for p in protocols[1:]])
    rows = []
    for nuclease in activities.columns:
        activity = activities[nuclease].to_numpy(dtype=float)
        row = {'nuclease': nuclease}
        for p in protocols:
            cancers = activity[(protocol == p) & (y == 1)]
            controls = activity[(protocol == p) & (y == 0)]
            row[f'{p}: n cancers / controls'] = f'{len(cancers)} / {len(controls)}'
            row[f'{p}: median cancers'] = np.median(cancers)
            row[f'{p}: median controls'] = np.median(controls)
            row[f'{p}: Mann-Whitney p'] = scipy.stats.mannwhitneyu(cancers, controls).pvalue
        r, p_value = partial_spearman(activity, y.astype(float), covariates)
        row['partial r with disease (adj. protocol)'] = r
        row['partial p'] = p_value
        rows.append(row)
    return pd.DataFrame(rows).set_index('nuclease')


# Share of the variance of the ranks explained by the groups
def _explained_variance(ranks: np.ndarray, groups: np.ndarray) -> float:
    between = 0
    for group in np.unique(groups):
        mask = (groups == group)
        between += np.sum(mask) * (np.mean(ranks[mask]) - np.mean(ranks)) ** 2
    return float(between / np.sum((ranks - np.mean(ranks)) ** 2))


# AUROC between cancers and controls (> 0.5: higher in cancer) over all samples, within sequencing batches and within
# protocols, and share of the variance explained by the batch, the protocol and the diagnosis
def trace_confounding(activities: pd.DataFrame, y: np.ndarray, batch: np.ndarray, protocol: np.ndarray,
                      n_permutations: int = 5000, random_state: int = 0) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    batch = np.asarray(batch).astype(str)
    protocol = np.asarray(protocol)
    rows = {}
    for nuclease in activities.columns:
        activity = activities[nuclease].to_numpy(dtype=float)
        ranks = scipy.stats.rankdata(activity)

        # All samples
        test = scipy.stats.mannwhitneyu(activity[y == 1], activity[y == 0])
        n_pairs = np.sum(y == 1) * np.sum(y == 0)
        row = {'AUROC, all samples': test.statistic / n_pairs, 'p, all samples': test.pvalue}

        # Within batches
        within = stratified_auroc(y, activity, batch, n_permutations=n_permutations, random_state=random_state)
        row['AUROC, same batch'] = within['auroc']
        row['p, same batch'] = within['p_value']

        # Within protocols
        for p in np.unique(protocol):
            cancers = activity[(protocol == p) & (y == 1)]
            controls = activity[(protocol == p) & (y == 0)]
            test = scipy.stats.mannwhitneyu(cancers, controls)
            row[f'AUROC, {p}'] = test.statistic / (len(cancers) * len(controls))

        row['variance explained by batch'] = _explained_variance(ranks, batch)
        row['by protocol'] = _explained_variance(ranks, protocol)
        row['by diagnosis'] = _explained_variance(ranks, y)
        rows[nuclease] = row
    return pd.DataFrame(rows).T


def residualize(x: np.ndarray, covariates: Optional[np.ndarray]) -> np.ndarray:
    if covariates is None:
        return x - np.mean(x)
    Z = np.column_stack([np.ones(len(x)), covariates])
    beta = np.linalg.lstsq(Z, x, rcond=None)[0]
    return x - Z @ beta


# The covariates are regressed out from the ranks
def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: Optional[np.ndarray] = None) -> Tuple[float, float]:
    rx = residualize(scipy.stats.rankdata(x), covariates)
    ry = residualize(scipy.stats.rankdata(y), covariates)
    return tuple(scipy.stats.pearsonr(rx, ry))


# Sign expected for the correlation between two features, given their association with each nuclease
def _predicted_signs(S: np.ndarray, pairs: pd.DataFrame) -> np.ndarray:
    signs = []
    for i, j in zip(pairs['i'], pairs['j']):
        signs.append(np.sign(np.sum(S[:, i] * S[:, j])))
    return np.asarray(signs)


# Proportion of the significant correlations that have the expected sign
def _concordance(S: np.ndarray, pairs: pd.DataFrame) -> float:
    predicted = _predicted_signs(S, pairs)
    mask = pairs['significant'].to_numpy() & (predicted != 0)
    if not np.any(mask):
        return np.nan
    observed = np.sign(pairs['r'].to_numpy()[mask])
    return float(np.mean(observed == predicted[mask]))


# Only features computed from different data sources are compared. The null distribution is obtained by assigning the
# expected effects of the nucleases to random features
def cross_source_concordance(features: pd.DataFrame, covariates: Optional[np.ndarray] = None, alpha: float = 0.05,
                             n_permutations: int = 10000, random_state: int = 0,
                             signs: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Dict[str, float]]:
    names = list(features.columns)
    if signs is None:
        signs = THEORETICAL_SIGNS
    S = signs[names].to_numpy(dtype=float)

    # Correlations between features
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if FEATURE_SOURCES[names[i]] == FEATURE_SOURCES[names[j]]:
                continue
            r, p = partial_spearman(features.iloc[:, i].to_numpy(), features.iloc[:, j].to_numpy(), covariates)
            rows.append({'feature_1': names[i], 'feature_2': names[j], 'r': r, 'p': p, 'i': i, 'j': j})
    pairs = pd.DataFrame(rows)
    pairs['predicted_sign'] = _predicted_signs(S, pairs)
    pairs['significant'] = pairs['p'] < alpha

    # Permutation test
    observed = _concordance(S, pairs)
    rng = np.random.default_rng(random_state)
    null = []
    for _ in range(n_permutations):
        null.append(_concordance(S[:, rng.permutation(S.shape[1])], pairs))
    null = np.asarray(null)
    null = null[~np.isnan(null)]

    summary = {
        'n_pairs': int(len(pairs)),
        'n_significant_with_prediction': int(np.sum(pairs['significant'] & (pairs['predicted_sign'] != 0))),
        'concordance': observed,
        'null_mean': float(np.mean(null)),
        'p_value': float((1 + np.sum(null >= observed)) / (1 + len(null))),
    }
    return pairs.drop(columns=['i', 'j']), summary


# One-to-one matching of the factors to the nucleases that maximizes the agreement between the signs of the loadings
# (weighted by their absolute values) and the expected signs. The sign of a factor is arbitrary, hence the flips
def _match_factors(L: np.ndarray, S: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    agreement = np.zeros((L.shape[0], S.shape[0]))
    flips = np.zeros_like(agreement)
    for f in range(L.shape[0]):
        for k in range(S.shape[0]):
            mask = (S[k, :] != 0)
            loadings = L[f, mask]
            signs = S[k, mask]
            weights = np.abs(loadings)
            same = np.sum(weights * (np.sign(loadings) == signs)) / np.sum(weights)
            opposite = np.sum(weights * (np.sign(-loadings) == signs)) / np.sum(weights)
            agreement[f, k] = max(same, opposite)
            flips[f, k] = 1 if same >= opposite else -1
    rows, cols = linear_sum_assignment(-agreement)
    return float(np.mean(agreement[rows, cols])), cols, flips[rows, cols]


def latent_factor_analysis(features: pd.DataFrame, n_factors: int = 3, n_permutations: int = 10000,
                           random_state: int = 0,
                           signs: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Dict[str, float]]:

    # Factor analysis, without any constraint on the signs
    X = features.to_numpy(dtype=float)
    X = (X - np.mean(X, axis=0)) / np.std(X, axis=0)
    fa = FactorAnalysis(n_components=n_factors, rotation='varimax', random_state=random_state)
    fa.fit(X)
    L = fa.components_

    # Compare the loadings with the expected signs
    if signs is None:
        signs = THEORETICAL_SIGNS
    S = signs[list(features.columns)].to_numpy(dtype=float)
    observed, assignment, flips = _match_factors(L, S)

    # Permutation test
    rng = np.random.default_rng(random_state)
    null = []
    for _ in range(n_permutations):
        null.append(_match_factors(L, S[:, rng.permutation(S.shape[1])])[0])
    null = np.asarray(null)

    index = [f'Factor {f + 1} ({NUCLEASES[k]}?)' for f, k in enumerate(assignment)]
    loadings = pd.DataFrame(L * flips[:, np.newaxis], columns=features.columns, index=index)
    summary = {
        'agreement': observed,
        'null_mean': float(np.mean(null)),
        'p_value': float((1 + np.sum(null >= observed)) / (1 + len(null)))
    }
    return loadings, summary


# Correlations between the activities (from end motifs) and the features from other data sources
def held_out_validation(activities: pd.DataFrame, features: pd.DataFrame, covariates: Optional[np.ndarray] = None,
                        signs: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    if signs is None:
        signs = THEORETICAL_SIGNS
    rows = []
    for nuclease in activities.columns:
        for feature in features.columns:
            if FEATURE_SOURCES[feature] == 'End motifs':
                continue
            r, p = partial_spearman(activities[nuclease].to_numpy(), features[feature].to_numpy(), covariates)
            rows.append({
                'nuclease': nuclease,
                'feature': feature,
                'source': FEATURE_SOURCES[feature],
                'r': r,
                'p': p,
                'expected_sign': int(signs.loc[nuclease, feature])
            })
    df = pd.DataFrame(rows)
    concordant = (np.sign(df['r']) == df['expected_sign']).astype(float)
    df['concordant'] = np.where(df['expected_sign'] == 0, np.nan, concordant)
    return df
