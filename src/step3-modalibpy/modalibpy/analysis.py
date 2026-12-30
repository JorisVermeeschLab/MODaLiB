from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.stats

from . import stats
from .end_motifs import cgnngc_ratios, compute_f_profiles, semfar_scores, uint8_motif_to_str


def _reference_counts(meta: pd.DataFrame) -> str:
    n_ref1 = int(np.sum(meta['reference'] == 'ref1'))
    n_ref2 = int(np.sum(meta['reference'] == 'ref2'))
    return f'{n_ref1} / {n_ref2}'


def _describe_group(meta: pd.DataFrame, is_cancer: bool) -> Dict[str, object]:
    entry = {'Samples': len(meta)}
    for stage, label in [(1., 'Stage I'), (2., 'Stage II'), (3., 'Stage III'), (4., 'Stage IV')]:
        entry[label] = int(np.sum(meta['stage'] == stage)) if is_cancer else '-'
    entry['Stage unknown'] = int(np.sum(meta['stage'].isna())) if is_cancer else '-'
    entry['MSI-H'] = int(np.sum(meta['msi'] == 'MSI-H')) if is_cancer else '-'
    entry['MSS'] = int(np.sum(meta['msi'] == 'MSS')) if is_cancer else '-'
    entry['MSI unknown'] = int(np.sum(meta['msi'] == '')) if is_cancer else '-'
    entry['GRP controls (older protocol)'] = '-' if is_cancer else int(np.sum(meta['category'] == 'GRP_healthy'))
    entry['Aligned to ref1 / ref2'] = _reference_counts(meta)
    entry['Sequencing batches'] = int(meta['batch'].nunique())
    has_tf = np.any(np.isfinite(meta['tf']))
    entry['ichorCNA TF (median)'] = f'{np.nanmedian(meta["tf"]):.3f}' if has_tf else '-'
    return entry


# Table 1: description of the in-house samples and of the independent cohort used as test set
def clinical_table(meta: pd.DataFrame, external: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    cohorts = {'In-house': meta[meta['split'] == 'in-house']}
    if external is not None:
        cohorts['Test set (GSE186007)'] = external

    rows = {}
    for cohort, table in cohorts.items():
        rows[f'{cohort} | Cases'] = _describe_group(table[table['group'] == 'Cancer'], is_cancer=True)
        rows[f'{cohort} | Controls'] = _describe_group(table[table['group'] == 'Control'], is_cancer=False)

    pregnant = meta[meta['split'] == 'pregnant']
    rows['Pregnant controls'] = {
        'Samples': len(pregnant),
        'Aligned to ref1 / ref2': _reference_counts(pregnant),
        'Sequencing batches': int(pregnant['batch'].nunique()),
    }
    return pd.DataFrame(rows).fillna('-')


# Average histogram of the nucleosome positioning scores of the fragments (bins between 0 and 1)
def nucleosome_score_distribution(histograms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    H = np.asarray(histograms, dtype=float)
    H = H / np.sum(H, axis=1, keepdims=True)
    return np.linspace(0, 1, H.shape[1]), np.mean(H, axis=0)


def mean_nucleosome_scores(histograms: np.ndarray) -> np.ndarray:
    H = np.asarray(histograms, dtype=float)
    H = H / np.sum(H, axis=1, keepdims=True)
    return H @ np.linspace(0, 1, H.shape[1])


# Samples with a few fragments counted many times only show a handful of trinucleotides at each position
def well_sampled(filepath: str, min_trinucleotides: int = 32, min_frequency: float = 1e-3) -> bool:
    X = np.load(filepath)['abs_freqs_5p'][:, :100].astype(float)
    X = X / np.maximum(np.sum(X, axis=0, keepdims=True), 1)
    n_trinucleotides = np.sum(X > min_frequency, axis=0)
    return bool(np.median(n_trinucleotides) >= min_trinucleotides)


# Amplitude (in percentage points) of the WW (A/T) and SS (G/C) dinucleotide frequencies at each period, along fragments
# aligned at their 5' end. The first bases are left out, because they reflect the cutting preferences of the nucleases
def dinucleotide_periodicity(filepath: str, start: int = 10, end: int = 166) -> Dict[str, np.ndarray]:
    z = np.load(filepath)
    X = z['abs_freqs_5p'].astype(float)
    X = X / (np.sum(X, axis=0, keepdims=True) + 1e-5)

    # First two bases of each trinucleotide (A, C, G, T order)
    X = np.sum(X.reshape(4, 4, 4, -1), axis=2)
    ww = X[0, 0] + X[0, 3] + X[3, 0] + X[3, 3]
    ss = X[1, 1] + X[1, 2] + X[2, 1] + X[2, 2]

    # Fourier transform with a Hann window, at finer frequencies than the resolution to get a smooth curve
    positions = np.arange(end - start)
    window = np.hanning(len(positions))
    freqs = np.linspace(1 / 2, 1 / 25, 4000)
    waves = np.exp(-2j * np.pi * np.outer(freqs, positions))

    def amplitude(y: np.ndarray) -> np.ndarray:
        y = y[start:end] - np.mean(y[start:end])
        return 100 * 2 * np.abs(waves @ (y * window)) / np.sum(window)

    return {
        'period': 1 / freqs,
        'WW': amplitude(ww),
        'SS': amplitude(ss),
        'ww_profile': ww,
        'ss_profile': ss,
    }


FREIA_DECREASED = {
    'CCT', 'CCA', 'ACC', 'CCC', 'CGT', 'CAT', 'CAC', 'CGA', 'CTT', 'GGC', 'ACA', 'CGC', 'ACT', 'CGG', 'GCC',
}
FREIA_INCREASED = {
    'ACG', 'ATG', 'TTC', 'TCG', 'TTG', 'AGG', 'GTG', 'TTA', 'AAG', 'GCG', 'AGA', 'ATA', 'GAG', 'GTA',
}


# End motif diversity metrics from the literature, oriented as in the original publications (higher in cancer)
def end_motif_diversity_metrics(end_motifs: np.ndarray) -> pd.DataFrame:
    X = np.asarray(end_motifs, dtype=float)
    X = X / np.sum(X, axis=1, keepdims=True)
    X_clipped = np.clip(X, 1e-12, None)
    shannon = -np.sum(X_clipped * np.log(X_clipped), axis=1) / np.log(X.shape[1])
    gini = 1 - np.sum(np.square(X), axis=1)

    # FrEIA score, based on the first three bases of the motifs
    motifs = [uint8_motif_to_str(k)[:3] for k in range(256)]
    decreased = np.asarray([motif in FREIA_DECREASED for motif in motifs])
    increased = np.asarray([motif in FREIA_INCREASED for motif in motifs])
    freia = shannon * np.sum(X[:, increased], axis=1) / np.sum(X[:, decreased], axis=1)

    return pd.DataFrame({
        'SEMFaR score': semfar_scores(X),
        'F-profile VI': compute_f_profiles(X)[:, 5],
        'NCG/CGN ratio': 1. / cgnngc_ratios(X),
        'GINI index': gini,
        'Shannon entropy': shannon,
        'FrEIA score': freia,
    })


def global_cpg_methylation(data, region_suffix: str = '') -> np.ndarray:
    n = np.asarray(data['CpG count' + region_suffix], dtype=float)
    m = np.asarray(data['CpG Methylation (first moment)' + region_suffix], dtype=float)
    return np.nansum(n * m, axis=1) / np.sum(n, axis=1)


AGE_GROUPS = {'< 50': (0, 50), '50-59': (50, 60), '60-69': (60, 70), '70-79': (70, 80), '\u2265 80': (80, 200)}


# Cancer - control difference in standard deviations of the controls, for several adjustments
# (linear regression with HC3 standard errors)
def _adjusted_effects(name: str, d: pd.DataFrame) -> List[dict]:
    import statsmodels.formula.api as smf

    formulas = {
        'Unadjusted': 'z ~ cancer',
        'Age': 'z ~ cancer + age',
        'Age and sex': 'z ~ cancer + age + male',
        'Age (spline) and sex': 'z ~ cancer + cr(age, df=4) + male',
    }
    rows = []
    for adjustment, formula in formulas.items():
        fit = smf.ols(formula, d).fit(cov_type='HC3')
        ci = fit.conf_int()
        rows.append({
            'feature': name,
            'adjustment': adjustment,
            'effect': fit.params['cancer'],
            'lb': ci.loc['cancer', 0],
            'ub': ci.loc['cancer', 1],
            'p': fit.pvalues['cancer'],
            'n': len(d),
        })
    return rows


# Multivariable logistic regression. Odds ratios are per standard deviation of the controls for the feature
def _odds_ratios(name: str, d: pd.DataFrame) -> List[dict]:
    import statsmodels.formula.api as smf

    fit = smf.logit('cancer ~ z + decades + male', d.assign(decades=d['age'] / 10)).fit(disp=0)
    ci = fit.conf_int()
    rows = []
    for term, label in [('z', name), ('decades', 'Age (per 10 years)'), ('male', 'Sex (male vs female)')]:
        rows.append({
            'feature': name,
            'term': label,
            'odds_ratio': np.exp(fit.params[term]),
            'lb': np.exp(ci.loc[term, 0]),
            'ub': np.exp(ci.loc[term, 1]),
            'p': fit.pvalues[term],
        })
    return rows


def _holm_correction(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    corrected = np.empty(len(p))
    corrected[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return corrected


# AUROC within each age group, and over the case-control pairs of the same age group
def _age_group_aurocs(name: str, d: pd.DataFrame) -> List[dict]:
    conditions = [(d['age'] >= lb) & (d['age'] < ub) for lb, ub in AGE_GROUPS.values()]
    group = np.select(conditions, list(AGE_GROUPS), default='')

    rows = []
    for age_group in AGE_GROUPS:
        subset = d[group == age_group]
        is_cancer = (subset['cancer'] == 1)
        auroc, lb, ub = stats.auroc_ci(subset['cancer'].to_numpy(), subset['z'].to_numpy())
        test = scipy.stats.mannwhitneyu(subset['z'][is_cancer], subset['z'][~is_cancer])
        rows.append({
            'feature': name,
            'age_group': age_group,
            'n_cancer': int(np.sum(is_cancer)),
            'n_control': int(np.sum(~is_cancer)),
            'auroc': auroc,
            'lb': lb,
            'ub': ub,
            'p': test.pvalue,
        })
    p_holm = _holm_correction(np.asarray([row['p'] for row in rows]))
    for row, p in zip(rows, p_holm):
        row['p_holm'] = p

    auroc, lb, ub = stats.stratified_auroc_ci(d['cancer'].to_numpy(), d['z'].to_numpy(), group)
    rows.append({
        'feature': name,
        'age_group': 'Same age group',
        'n_cancer': int(np.sum(d['cancer'] == 1)),
        'n_control': int(np.sum(d['cancer'] == 0)),
        'auroc': auroc,
        'lb': lb,
        'ub': ub,
    })
    return rows


def _age_correlations(name: str, d: pd.DataFrame) -> List[dict]:
    rows = []
    for label, cancer in [('Control', 0), ('Cancer', 1)]:
        subset = d[d['cancer'] == cancer]
        r = scipy.stats.spearmanr(subset['age'], subset['x'])
        rows.append({'feature': name, 'group': label, 'rho': r.statistic, 'p': r.pvalue, 'n': len(subset)})
    return rows


# Is the association between cancer and each feature (columns of values) explained by age?
# Samples of unknown age are left out of all comparisons
def age_adjustment(values: pd.DataFrame, y: np.ndarray, age: np.ndarray, sex: np.ndarray) -> Dict[str, object]:
    import statsmodels.formula.api as smf

    age = np.asarray(age, dtype=float)
    sex = np.asarray(sex)
    known = np.isfinite(age)
    assert np.all(np.isin(sex[known], ['Male', 'Female']))
    df = pd.DataFrame({'cancer': np.asarray(y, dtype=int), 'age': age, 'male': (sex == 'Male').astype(int)})
    df = df[known]
    is_control = (df['cancer'] == 0).to_numpy()

    effects, odds, strata, correlation = [], [], [], []
    slopes, adjusted = {}, {}
    for name in values:

        # Standardize the feature with the mean and standard deviation of the controls
        x = values[name].to_numpy(dtype=float)[known]
        z = (x - np.mean(x[is_control])) / np.std(x[is_control], ddof=1)
        d = df.assign(x=x, z=z)

        effects.extend(_adjusted_effects(name, d))
        odds.extend(_odds_ratios(name, d))
        strata.extend(_age_group_aurocs(name, d))
        correlation.extend(_age_correlations(name, d))

        # Move the feature values to the average age
        fit = smf.ols('x ~ cancer + age', d).fit()
        slopes[name] = {
            'slope': fit.params['age'],
            'Control': fit.params['Intercept'],
            'Cancer': fit.params['Intercept'] + fit.params['cancer'],
        }
        adjusted[name] = x - fit.params['age'] * (d['age'].to_numpy() - d['age'].mean())

    return {
        'effects': pd.DataFrame(effects),
        'odds': pd.DataFrame(odds),
        'strata': pd.DataFrame(strata),
        'correlation': pd.DataFrame(correlation),
        'adjusted': pd.DataFrame(adjusted),
        'slopes': slopes,
        'known': known,
    }


# Kendall's tau-b between the scores and the stage, for cancers of known stage
def kendall_by_stage(scores: np.ndarray, stages: np.ndarray, is_cancer: np.ndarray) -> Tuple[float, float]:
    mask = np.asarray(is_cancer, dtype=bool) & np.isfinite(stages)
    res = scipy.stats.kendalltau(scores[mask], stages[mask], variant='b')
    return float(res.statistic), float(res.pvalue)
