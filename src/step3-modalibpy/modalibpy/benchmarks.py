import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


GRIFFIN_FEATURES = ('central_coverage', 'mean_coverage', 'amplitude')
THEMIS_FEATURES = ('MFR', 'FSI', 'CAFF', 'FEM')


def _all_exist(sample_ids: Sequence[str], benchmarks_folder: str, *relpath: str) -> bool:
    for sample_id in sample_ids:
        if not os.path.isfile(os.path.join(benchmarks_folder, sample_id, *relpath)):
            return False
    return True


# DELFI (Cristiano et al., 2019): short/long fragment ratios and fragment counts per bin, computed by FinaleToolkit
def load_delfi(sample_ids: Sequence[str], benchmarks_folder: str) -> Dict[str, np.ndarray]:
    ratios, counts = [], []
    arms = None
    for sample_id in sample_ids:
        df = pd.read_csv(os.path.join(benchmarks_folder, sample_id, 'delfi', 'delfi.tsv'), sep='\t')
        if arms is None:
            arms = df['arm'].to_numpy()
            coords = df[['#contig', 'start', 'stop']].to_numpy()
        ratios.append(df['ratio_corrected'].to_numpy())
        counts.append(df['num_frags_corrected'].to_numpy())
    return {
        'DELFI ratios': np.asarray(ratios, dtype=float),
        'DELFI counts': np.asarray(counts, dtype=float),
        'DELFI arms': np.asarray(arms, dtype=object),
        'DELFI coords': coords,
    }


# Windowed protection score (Snyder et al., 2016): periodogram intensity at 193-199 bp in each gene body
def load_wps(sample_ids: Sequence[str], benchmarks_folder: str) -> Optional[Dict[str, np.ndarray]]:
    if not _all_exist(sample_ids, benchmarks_folder, 'wps', 'wps_fft.tsv'):
        return None
    X = []
    genes = None
    for sample_id in sample_ids:
        df = pd.read_csv(os.path.join(benchmarks_folder, sample_id, 'wps', 'wps_fft.tsv'), sep='\t')
        key = df['chrom'].astype(str) + ':' + df['start'].astype(str)
        if genes is None:
            genes = key.to_numpy()
        elif not np.array_equal(genes, key.to_numpy()):
            df = df.set_index(key).reindex(genes)
        X.append(df['intensity_193_199'].to_numpy(dtype=float))
    return {'WPS intensity': np.asarray(X), 'WPS genes': genes}


# Features defined by Doebley et al. (2022): mean coverage within 30 bp and within 1000 bp of the sites,
# and amplitude of the 10th frequency component within 960 bp
def griffin_features(profile: pd.Series) -> np.ndarray:
    positions = np.asarray([int(c) for c in profile.index])
    values = profile.to_numpy(dtype=float)
    central = np.mean(values[np.abs(positions) <= 30])
    mean = np.mean(values[np.abs(positions) <= 1000])
    window = values[np.abs(positions) <= 960]
    amplitude = np.abs(np.fft.fft(window))[10] / len(window)
    return np.asarray([central, mean, amplitude])


# GRIFFIN: GC-corrected coverage profile around the CTCF binding sites
def load_griffin(
        sample_ids: Sequence[str],
        benchmarks_folder: str,
        site_name: str = 'CTCF'
) -> Optional[Dict[str, np.ndarray]]:
    relpath = ('griffin', 'griffin.GC_corrected.coverage.tsv')
    if not _all_exist(sample_ids, benchmarks_folder, *relpath):
        return None
    features, profiles = [], []
    positions = None
    for sample_id in sample_ids:
        df = pd.read_csv(os.path.join(benchmarks_folder, sample_id, *relpath), sep='\t')
        if 'site_name' in df.columns:
            df = df[df['site_name'] == site_name]
        row = df.iloc[0]
        position_columns = [c for c in df.columns if str(c).lstrip('-').isdigit()]
        positions = np.asarray([int(c) for c in position_columns])
        profile = row[position_columns].astype(float)
        profiles.append(profile.to_numpy())

        # The features are computed here if they are missing from the output of GRIFFIN
        if all(f in df.columns for f in GRIFFIN_FEATURES):
            features.append(row[list(GRIFFIN_FEATURES)].to_numpy(dtype=float))
        else:
            features.append(griffin_features(profile))
    return {
        'GRIFFIN features': np.asarray(features),
        'GRIFFIN profiles': np.asarray(profiles),
        'GRIFFIN positions': positions,
    }


# UMaC (Wei et al., 2022): tumour fractions estimated from methylation haplotypes and copy numbers
def load_umac(sample_ids: Sequence[str], benchmarks_folder: str) -> Optional[pd.DataFrame]:
    if not _all_exist(sample_ids, benchmarks_folder, 'umac', 'umac.tsv'):
        return None
    tables = []
    for sample_id in sample_ids:
        tables.append(pd.read_csv(os.path.join(benchmarks_folder, sample_id, 'umac', 'umac.tsv'), sep='\t'))
    return pd.concat(tables, ignore_index=True)


# End-to-end tumour fraction, or the one of the methylation component where the copy-number component failed
def umac_score(umac: pd.DataFrame) -> np.ndarray:
    end_to_end = umac['tumor_fraction'].to_numpy(dtype=float)
    if 'cna_ok' in umac:
        end_to_end = np.where(umac['cna_ok'].astype(bool).to_numpy(), end_to_end, np.nan)
    failed = ~np.isfinite(end_to_end)
    if np.any(failed):
        print(f'UMaC: copy-number component unavailable for {int(np.sum(failed))}/{len(umac)} samples, '
              f'methylation-component tumour fraction used instead')
    return np.where(failed, umac['methylation_tumor_fraction'].to_numpy(dtype=float), end_to_end)


# THEMIS (Bie et al., 2023): methylated fragment ratio (MFR), fragment size index (FSI),
# chromosomal aneuploidy of featured fragments (CAFF) and fragment end motifs (FEM)
def load_themis(sample_ids: Sequence[str], benchmarks_folder: str) -> Optional[Dict[str, np.ndarray]]:
    if not _all_exist(sample_ids, benchmarks_folder, 'themis', 'themis.npz'):
        return None
    keys = [*THEMIS_FEATURES, 'CAFF raw']
    values = {key: [] for key in keys}
    arms = None
    for sample_id in sample_ids:
        with np.load(os.path.join(benchmarks_folder, sample_id, 'themis', 'themis.npz')) as z:
            for key in keys:
                values[key].append(z[key])
            if arms is None:
                arms = z['CAFF arms']
    data = {key: np.asarray(values[key], dtype=float) for key in keys}

    # Exclude the bins with more than 100 fragments but none left after the GC correction
    raw = data.pop('CAFF raw')
    data['CAFF'][(raw > 100) & (data['CAFF'] <= 0)] = np.nan
    data['CAFF arms'] = arms
    return data


# Plasma aneuploidy (PA) score of the CAFF modality of THEMIS, as defined by Leary et al. (2012)
class PlasmaAneuploidyScore:

    # Number of chromosome arms in the score, and degrees of freedom of Student's t distribution
    N_ARMS = 5
    DOF = 3

    # Maximum proportion of controls with |z| > 2 in a bin
    MAX_UNSTABLE = 60 / 352

    def fit(self, counts: np.ndarray, arms: np.ndarray) -> 'PlasmaAneuploidyScore':
        self.arms: np.ndarray = arms

        # Remove the bins that vary among controls, or with an excluded value (NaN) in a control
        X = counts / np.nanmean(counts, axis=1, keepdims=True)
        z = np.abs(X - np.mean(X, axis=0)) / (np.std(X, axis=0, ddof=1) + 1e-12)
        is_finite = np.all(np.isfinite(z), axis=0)
        is_stable = (np.mean(z > 2, axis=0) <= self.MAX_UNSTABLE) & ~np.any(z > 4, axis=0)
        self.keep: np.ndarray = is_finite & is_stable

        # Genomic representation of the arms in controls
        GR = self._representation(counts)
        self.mu: np.ndarray = np.mean(GR, axis=0)
        self.sd: np.ndarray = np.std(GR, axis=0, ddof=1)

        log_p = self._log_p(counts)
        self.log_p_mu: float = np.mean(log_p)
        self.log_p_sd: float = np.std(log_p, ddof=1)
        return self

    def _representation(self, counts: np.ndarray) -> np.ndarray:
        X = counts[:, self.keep]
        arms = self.arms[self.keep]
        GR = []
        for arm in np.unique(arms):
            GR.append(np.nansum(X[:, arms == arm], axis=1))
        GR = np.stack(GR, axis=1)
        return GR / np.sum(GR, axis=1, keepdims=True)

    # Sum of the -log(p-values) of the arms with the largest |z|
    def _log_p(self, counts: np.ndarray) -> np.ndarray:
        z = np.abs((self._representation(counts) - self.mu) / self.sd)
        z = np.sort(z, axis=1)[:, -self.N_ARMS:]
        return -np.sum(np.log(2) + scipy.stats.t.logsf(z, self.DOF), axis=1)

    # log10 of the PA score
    def transform(self, counts: np.ndarray) -> np.ndarray:
        return np.log10(np.abs(self._log_p(counts) - self.log_p_mu) / self.log_p_sd + 1e-12)


# Re-implemented from the Methods of the paper, since the code is not public. The scores of the modalities are combined
# by an elastic net, trained on the same samples as in the paper. The hyper-parameter grids are ours
class THEMISClassifier(BaseEstimator, ClassifierMixin):

    # Proportion of variance explained by the PCA of each modality
    VARIANCE = {'MFR': 0.95, 'FSI': 0.90, 'FEM': 0.95}
    GRID = {'C': np.logspace(-2, 2, 5)}

    def __init__(self, n_submodels: int = 10, random_state: int = 0):
        self.n_submodels = n_submodels
        self.random_state = random_state

    @staticmethod
    def _inputs(X: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:

        # FSI values are converted to z-scores across the genome of each sample
        fsi = X['FSI']
        fsi = (fsi - np.nanmean(fsi, axis=1, keepdims=True)) / np.nanstd(fsi, axis=1, keepdims=True)
        return {'MFR': X['MFR'], 'FSI': fsi, 'FEM': X['FEM']}

    def _submodel(self, name: str, seed: int) -> Pipeline:
        grid = dict(self.GRID)
        if name == 'FEM':
            model = LogisticRegression(max_iter=5000)
        else:
            model = SVC(probability=True, random_state=seed)
            grid['kernel'] = ['linear', 'rbf']
        cv = StratifiedKFold(10, shuffle=True, random_state=seed)
        return make_pipeline(
            SimpleImputer(),
            PCA(self.VARIANCE[name], svd_solver='full'),
            GridSearchCV(model, grid, scoring='roc_auc', cv=cv)
        )

    # Average probability of the sub-models for each modality, and PA score of CAFF
    def _scores(self, X: Dict[str, np.ndarray]) -> np.ndarray:
        inputs = self._inputs(X)
        scores = []
        for name, models in self.submodels.items():
            probabilities = [model.predict_proba(inputs[name])[:, 1] for model in models]
            scores.append(np.mean(probabilities, axis=0))
        scores.append(self.pa.transform(X['CAFF']))
        return np.column_stack(scores)

    def fit(self, X: Dict[str, np.ndarray], y: np.ndarray) -> 'THEMISClassifier':

        # Each sub-model is trained on a random subset of the training samples
        subsets = []
        for k in range(self.n_submodels):
            idx, _ = train_test_split(
                np.arange(len(y)),
                train_size=0.7,
                stratify=y,
                random_state=self.random_state + k
            )
            subsets.append(idx)
        inputs = self._inputs(X)
        self.submodels: Dict[str, List[Pipeline]] = {}
        for name in self.VARIANCE:
            models = []
            for k, idx in enumerate(subsets):
                model = self._submodel(name, self.random_state + k)
                models.append(model.fit(inputs[name][idx], y[idx]))
            self.submodels[name] = models
        self.pa: PlasmaAneuploidyScore = PlasmaAneuploidyScore().fit(X['CAFF'][y == 0], X['CAFF arms'])

        # Elastic net on the scores of the modalities
        glm = LogisticRegression(penalty='elasticnet', solver='saga', max_iter=5000, random_state=self.random_state)
        grid = {'C': np.logspace(-2, 2, 5), 'l1_ratio': [0.1, 0.55, 1.0]}
        cv = StratifiedKFold(20, shuffle=True, random_state=self.random_state)
        self.model: Pipeline = make_pipeline(StandardScaler(), GridSearchCV(glm, grid, cv=cv))
        self.model.fit(self._scores(X), y)
        return self

    def decision_function(self, X: Dict[str, np.ndarray]) -> np.ndarray:
        return self.model.decision_function(self._scores(X))


def penalized_logistic_regression(random_state: int = 0):
    return make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegressionCV(
            Cs=np.logspace(-4, 2, 13),
            cv=5,
            scoring='roc_auc',
            max_iter=5000,
            random_state=random_state
        )
    )


# Proportion of the fragments in each chromosome arm (samples x arms)
def arm_level_counts(counts: np.ndarray, arms: np.ndarray) -> np.ndarray:
    X = []
    for arm in pd.unique(arms):
        X.append(np.sum(counts[:, arms == arm], axis=1))
    X = np.stack(X, axis=1)
    return X / np.sum(X, axis=1, keepdims=True)


# Copy number z-scores of the chromosome arms, relative to a set of controls
class ArmZScorer:

    def fit(self, counts: np.ndarray, arms: np.ndarray) -> 'ArmZScorer':
        X = arm_level_counts(counts, arms)
        self.arms: np.ndarray = arms
        self.mu: np.ndarray = np.mean(X, axis=0)
        self.sigma: np.ndarray = np.std(X, axis=0) + 1e-12
        return self

    def transform(self, counts: np.ndarray) -> np.ndarray:
        return (arm_level_counts(counts, self.arms) - self.mu) / self.sigma


# Gradient boosting on short/long ratios and arm-level z-scores, with the hyper-parameters of the original publication
class DELFIClassifier(BaseEstimator, ClassifierMixin):

    def __init__(self, n_estimators: int = 150, max_depth: int = 3, learning_rate: float = 0.1,
                 subsample: float = 0.5, random_state: int = 0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.random_state = random_state

    def _features(self, ratios: np.ndarray, counts: np.ndarray) -> np.ndarray:
        centered = ratios - np.mean(ratios, axis=1, keepdims=True)
        z = self.zscorer.transform(counts)
        return np.concatenate([centered, z], axis=1)

    def fit(self, ratios: np.ndarray, counts: np.ndarray, arms: np.ndarray, y: np.ndarray) -> 'DELFIClassifier':
        self.zscorer: ArmZScorer = ArmZScorer().fit(counts[y == 0], arms)
        X = self._features(ratios, counts)
        self.model: GradientBoostingClassifier = GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            random_state=self.random_state
        )
        self.model.fit(X, y)
        return self

    def decision_function(self, ratios: np.ndarray, counts: np.ndarray) -> np.ndarray:
        return self.model.decision_function(self._features(ratios, counts))

    def predict_proba(self, ratios: np.ndarray, counts: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._features(ratios, counts))


# Normalized Shannon entropy of the end-motif frequencies (Jiang et al., 2020)
def motif_diversity_score(end_motif_counts: np.ndarray) -> np.ndarray:
    P = end_motif_counts / np.sum(end_motif_counts, axis=1, keepdims=True)
    P = np.clip(P, 1e-12, None)
    return -np.sum(P * np.log(P), axis=1) / np.log(P.shape[1])


# Proportion of fragments of lb to ub bp among those of total_lb to total_ub bp (Mouliere et al., 2018)
def short_fragment_proportion(frag_length_counts: np.ndarray, lb: int = 90, ub: int = 150,
                              total_lb: int = 50, total_ub: int = 400) -> np.ndarray:
    n_short = np.sum(frag_length_counts[:, lb:ub + 1], axis=1)
    n_total = np.sum(frag_length_counts[:, total_lb:total_ub + 1], axis=1)
    return n_short / n_total


def aneuploidy_score(arm_z: np.ndarray) -> np.ndarray:
    return np.sum(np.square(arm_z), axis=1)


# Only the orientation of the score (higher or lower in cancer) is learned on the training set
class UnivariateBaseline:

    def __init__(self, name: str):
        self.name: str = name
        self.sign: float = 1.

    def fit(self, score: np.ndarray, y: np.ndarray) -> 'UnivariateBaseline':
        self.sign = 1. if roc_auc_score(y, score) >= 0.5 else -1.
        return self

    def decision_function(self, score: np.ndarray) -> np.ndarray:
        return self.sign * score


# Training scores are out-of-fold. Test scores come from a model trained on all training samples
def _delfi_scores(
        delfi_train: Dict[str, np.ndarray],
        delfi_test: Optional[Dict[str, np.ndarray]],
        y: np.ndarray,
        splits: List[Tuple[np.ndarray, np.ndarray]],
        random_state: int
) -> Dict[str, np.ndarray]:
    ratios = delfi_train['DELFI ratios']
    counts = delfi_train['DELFI counts']
    arms = delfi_train['DELFI arms']
    oof = np.zeros(len(y))
    for train_idx, val_idx in splits:
        model = DELFIClassifier(random_state=random_state)
        model.fit(ratios[train_idx], counts[train_idx], arms, y[train_idx])
        oof[val_idx] = model.decision_function(ratios[val_idx], counts[val_idx])
    scores = {'train': oof}
    if delfi_test is not None:
        model = DELFIClassifier(random_state=random_state).fit(ratios, counts, arms, y)
        scores['test'] = model.decision_function(delfi_test['DELFI ratios'], delfi_test['DELFI counts'])
    return scores


def _logistic_regression_scores(
        X_train: np.ndarray,
        X_test: Optional[np.ndarray],
        y: np.ndarray,
        splits: List[Tuple[np.ndarray, np.ndarray]],
        random_state: int
) -> Dict[str, np.ndarray]:
    oof = np.zeros(len(y))
    for train_idx, val_idx in splits:
        model = penalized_logistic_regression(random_state).fit(X_train[train_idx], y[train_idx])
        oof[val_idx] = model.decision_function(X_train[val_idx])
    scores = {'train': oof}
    if X_test is not None:
        model = penalized_logistic_regression(random_state).fit(X_train, y)
        scores['test'] = model.decision_function(X_test)
    return scores


def _subset_themis(data: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    subset = {}
    for key, values in data.items():
        subset[key] = values if key == 'CAFF arms' else values[idx]
    return subset


def _themis_scores(
        themis_train: Dict[str, np.ndarray],
        themis_test: Optional[Dict[str, np.ndarray]],
        y: np.ndarray,
        splits: List[Tuple[np.ndarray, np.ndarray]],
        random_state: int
) -> Dict[str, np.ndarray]:
    oof = np.zeros(len(y))
    for train_idx, val_idx in splits:
        model = THEMISClassifier(random_state=random_state)
        model.fit(_subset_themis(themis_train, train_idx), y[train_idx])
        oof[val_idx] = model.decision_function(_subset_themis(themis_train, val_idx))
    scores = {'train': oof}
    if themis_test is not None:
        model = THEMISClassifier(random_state=random_state).fit(themis_train, y)
        scores['test'] = model.decision_function(themis_test)
    return scores


# Scores of all methods on the training samples (out-of-fold for the trained classifiers) and on the test samples.
# There are no test scores for the methods whose output files do not exist for every test sample
def run_benchmarks(dataset_train, dataset_test, benchmarks_folder: str, random_state: int = 0,
                   cv_scheme: str = 'group-kfold') -> Dict[str, Dict[str, np.ndarray]]:
    from modalibpy.experiments import cv_splits

    ids_train = dataset_train.sample_ids
    ids_test = dataset_test.sample_ids
    y = dataset_train.y
    splits = cv_splits(dataset_train, n_splits=5, random_state=random_state, scheme=cv_scheme)
    results = {}

    # DELFI
    delfi_train = load_delfi(ids_train, benchmarks_folder)
    delfi_test = None
    if _all_exist(ids_test, benchmarks_folder, 'delfi', 'delfi.tsv'):
        delfi_test = load_delfi(ids_test, benchmarks_folder)
    results['DELFI'] = _delfi_scores(delfi_train, delfi_test, y, splits, random_state)

    # Univariate baselines
    baselines_train = {}
    baselines_test = {}
    zscorer = ArmZScorer().fit(delfi_train['DELFI counts'][y == 0], delfi_train['DELFI arms'])
    baselines_train['Aneuploidy score'] = aneuploidy_score(zscorer.transform(delfi_train['DELFI counts']))
    if delfi_test is not None:
        baselines_test['Aneuploidy score'] = aneuploidy_score(zscorer.transform(delfi_test['DELFI counts']))
    for name, key, compute_score in [
        ('End motif diversity (MDS)', 'End-motif probability (5 prime)', motif_diversity_score),
        ('Short fragment proportion', 'Fragment length counts', short_fragment_proportion),
    ]:
        baselines_train[name] = compute_score(dataset_train.data[key])
        baselines_test[name] = compute_score(dataset_test.data[key])
    umac_train = load_umac(ids_train, benchmarks_folder)
    umac_test = load_umac(ids_test, benchmarks_folder)
    if umac_train is not None:
        baselines_train['UMaC'] = umac_score(umac_train)
        if umac_test is not None:
            baselines_test['UMaC'] = umac_score(umac_test)
    for name in baselines_train:
        baseline = UnivariateBaseline(name).fit(baselines_train[name], y)
        results[name] = {'train': baseline.decision_function(baselines_train[name])}
        if name in baselines_test:
            results[name]['test'] = baseline.decision_function(baselines_test[name])

    # Tumour fraction estimated by ichorCNA (NaN where it was not computed)
    tf_train = np.asarray(dataset_train.meta['tf'], dtype=float)
    tf_test = np.asarray(dataset_test.meta['tf'], dtype=float)
    if np.any(np.isfinite(tf_train)):
        results['ichorCNA'] = {'train': tf_train}
        if np.any(np.isfinite(tf_test)):
            results['ichorCNA']['test'] = tf_test

    # WPS
    wps_train = load_wps(ids_train, benchmarks_folder)
    wps_test = load_wps(ids_test, benchmarks_folder)
    if wps_train is not None:
        X_train = np.log1p(wps_train['WPS intensity'])
        X_test = None if wps_test is None else np.log1p(wps_test['WPS intensity'])
        results['WPS'] = _logistic_regression_scores(X_train, X_test, y, splits, random_state)

    # GRIFFIN
    griffin_train = load_griffin(ids_train, benchmarks_folder)
    griffin_test = load_griffin(ids_test, benchmarks_folder)
    if griffin_train is not None:
        X_train = griffin_train['GRIFFIN features']
        X_test = None if griffin_test is None else griffin_test['GRIFFIN features']
        results['GRIFFIN'] = _logistic_regression_scores(X_train, X_test, y, splits, random_state)

    # THEMIS
    themis_train = load_themis(ids_train, benchmarks_folder)
    themis_test = load_themis(ids_test, benchmarks_folder)
    if themis_train is not None:
        results['THEMIS'] = _themis_scores(themis_train, themis_test, y, splits, random_state)
    return results
