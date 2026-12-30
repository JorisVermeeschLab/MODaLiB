import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .benchmarks import UnivariateBaseline, motif_diversity_score, short_fragment_proportion
from .cohort import add_gene_neighbourhood, add_references, build_dataset, load_features, parse_stage
from .dataset import Dataset
from .experiments import CARSVM_MODEL, MAIN_MODEL, STAGE_MODEL, KernelBank, fit_predict
from .modalities import ALL_MODALITIES, MODALITY_NAMES, Modalities
from .msi import MSIScorer


# Independent cohort (GSE186007): 32 colorectal cancers and 16 controls. Its libraries were made with LABS (bisulfite
# conversion), not EM-seq. The models are trained on the in-house cohort only

MSI_COLUMNS = ['msi_score', 'beta_homo', 'beta_tri']
MULTIMODAL = 'MODaLiB'
MULTIMODAL_STAGE = 'MODaLiB (multi-stage SVM)'
MULTIMODAL_CARSVM = 'MODaLiB (CARSVM)'
BASELINES = {
    'End motif diversity (MDS)': ('End-motif probability (5 prime)', motif_diversity_score),
    'Short fragment proportion': ('Fragment length counts', short_fragment_proportion)
}


# MSI counts of one sample, read from disk when needed (they do not all fit in memory)
class _MSICounts:

    def __init__(self, filepath: str) -> None:
        self.filepath: str = filepath

    def __getitem__(self, key: str) -> np.ndarray:
        with np.load(self.filepath) as data:
            return data[key]


# ichorCNA tumour fractions (between 0 and 1), NaN when missing
def read_tumour_fractions(sample_ids: Sequence[str], filepath: str) -> np.ndarray:
    if not os.path.exists(filepath):
        return np.full(len(sample_ids), np.nan)
    tf = pd.read_csv(filepath).set_index('sample_id')['ichorcna_tf'].astype(float)
    if tf.index.has_duplicates:
        raise ValueError(f'{filepath}: duplicate sample identifiers')
    if np.any((tf < 0) | (tf > 1)):
        raise ValueError(f'{filepath}: tumour fractions must be between 0 and 1')
    tf = tf.reindex(list(sample_ids))
    if tf.isna().any():
        print(f'ichorCNA: no tumour fraction for {list(tf.index[tf.isna()])}')
    return tf.to_numpy()


# Load the samples of an independent cohort, described by a sample sheet like those of the `config` folder
def load_external(
        sheet: str,
        results_folder: str,
        regions_folder: str,
        cache_filepath: Optional[str] = None
) -> Dataset:

    # Metadata
    meta = pd.read_csv(sheet)
    meta['split'] = 'external'
    meta['is_cancer'] = (meta['category'] == 'cancer')
    meta['group'] = np.where(meta['is_cancer'], 'Cancer', 'Control')
    stages = []
    for stage, is_cancer in zip(meta['cancer_stage'], meta['is_cancer']):
        stages.append(parse_stage(stage) if is_cancer else np.nan)
    meta['stage'] = stages
    meta['msi'] = ''
    name = os.path.splitext(os.path.basename(sheet))[0]
    tf_filepath = os.path.join(results_folder, 'ichorcna', f'{name}_tf.csv')
    meta['tf'] = read_tumour_fractions(meta['sample_id'], tf_filepath)
    meta['cancer_location'] = meta['cancer_location'].fillna('')

    # Features
    sample_ids = meta['sample_id'].tolist()
    data = load_features(sample_ids, results_folder, cache_filepath=cache_filepath, with_msi=False)
    data['Library size'] = np.sum(data['Coverage'], axis=1)
    data['Protocol'] = (meta['reference'].to_numpy() == 'ref1').astype(int)
    add_references(data, regions_folder)
    add_gene_neighbourhood(data, meta['sample_id'].to_numpy(), results_folder, regions_folder)
    return build_dataset(meta, data)


# Independent cohort with its MSI scores
def load_test_set(sheet: str, results_folder: str, regions_folder: str, cache_folder: str) -> Dataset:
    cache_filepath = os.path.join(cache_folder, 'external.npz')
    dataset = load_external(sheet, results_folder, regions_folder, cache_filepath=cache_filepath)
    cache_filepath = os.path.join(cache_folder, 'msi_features_external_own_controls.csv')
    features = own_panel_msi_scores(dataset.sample_ids, dataset.y == 0, results_folder, cache_filepath)
    return _with_msi(dataset, features)


# MSI features of the samples, with the samples of `is_pon` as panel of normals
def msi_features(
        sample_ids: Sequence[str],
        is_pon: np.ndarray,
        results_folder: str,
        cache_filepath: Optional[str] = None
) -> np.ndarray:
    sample_ids = list(sample_ids)
    is_pon = np.asarray(is_pon, dtype=bool)

    # The cache is only valid for the same samples and the same panel of normals
    if cache_filepath is not None and os.path.exists(cache_filepath):
        cached = pd.read_csv(cache_filepath)
        same_samples = (list(cached['sample_id']) == sample_ids)
        if same_samples and np.array_equal(cached['in_pon'].to_numpy(dtype=bool), is_pon):
            return cached[MSI_COLUMNS].to_numpy()

    counts = []
    for sample_id in sample_ids:
        counts.append(_MSICounts(os.path.join(results_folder, 'features', sample_id, 'msi.npz')))
    features = MSIScorer(verbose=False).fit_transform(counts, is_pon, sample_ids=sample_ids)
    if cache_filepath is not None:
        features.assign(in_pon=is_pon).to_csv(cache_filepath, index=False)
    return features[MSI_COLUMNS].to_numpy()


# MSI features of a cohort, with its own controls as panel of normals (deletion rates depend on the library protocol)
def own_panel_msi_scores(
        sample_ids: Sequence[str],
        is_control: np.ndarray,
        results_folder: str,
        cache_filepath: Optional[str] = None
) -> np.ndarray:
    is_control = np.asarray(is_control, dtype=bool)
    features = msi_features(sample_ids, is_control, results_folder, cache_filepath).copy()

    # The technical correction is a linear regression fitted on the controls: use their leave-one-out residuals,
    # otherwise the scores of the controls would be closer to 0 than those of the other samples
    X = np.column_stack([np.ones(np.sum(is_control)), features[is_control, 1:]])
    leverage = np.einsum('ij,ji->i', X, np.linalg.pinv(X))
    features[is_control, 0] /= 1 - leverage
    return features


# MSI features of both cohorts, with the in-house controls as panel of normals
def _transferred_msi_features(
        inhouse: Dataset,
        external: Dataset,
        results_folder: str,
        cache_folder: Optional[str]
) -> np.ndarray:
    sample_ids = list(inhouse.sample_ids) + list(external.sample_ids)
    is_pon = np.concatenate([inhouse.y == 0, np.zeros(len(external), dtype=bool)])
    cache_filepath = _cache_filepath(cache_folder, 'msi_features_external_transfer.csv')
    return msi_features(sample_ids, is_pon, results_folder, cache_filepath)


# MSI features of the independent cohort, with its own controls as panel of normals
def _own_msi_features(external: Dataset, results_folder: str, cache_folder: Optional[str]) -> np.ndarray:
    cache_filepath = _cache_filepath(cache_folder, 'msi_features_external_own_controls.csv')
    return own_panel_msi_scores(external.sample_ids, external.y == 0, results_folder, cache_filepath)


def _cache_filepath(cache_folder: Optional[str], name: str) -> Optional[str]:
    if cache_folder is None:
        return None
    return os.path.join(cache_folder, name)


# MSI scores of both cohorts, each with its own controls (`msi_score`) or with the in-house controls
def msi_table(
        inhouse: Dataset,
        external: Dataset,
        results_folder: str,
        cache_folder: Optional[str] = None
) -> pd.DataFrame:
    sample_ids = list(inhouse.sample_ids) + list(external.sample_ids)
    scores = _transferred_msi_features(inhouse, external, results_folder, cache_folder)[:, 0]
    own_scores = _own_msi_features(external, results_folder, cache_folder)[:, 0]
    msi_status = inhouse.meta['msi'].replace('', 'MSI unknown')
    inhouse_groups = np.where(inhouse.y == 1, msi_status, 'Control')
    external_groups = np.where(external.y == 1, 'Cancer (external)', 'Control (external)')
    return pd.DataFrame({
        'sample_id': sample_ids,
        'external': np.arange(len(sample_ids)) >= len(inhouse),
        'cancer': np.concatenate([inhouse.y, external.y]) == 1,
        'stage': np.concatenate([inhouse.meta['cancer_stage'], external.meta['cancer_stage']]),
        'group': np.concatenate([inhouse_groups, external_groups]),
        'msi_score': np.concatenate([scores[:len(inhouse)], own_scores]),
        'msi_score_inhouse_panel': scores
    })


def _with_msi(dataset: Dataset, features: np.ndarray) -> Dataset:
    out = dataset[np.arange(len(dataset))]
    out.data['MSI features'] = features
    return out


# Kernels of the main model (see `experiments.main_experiment`)
def _main_bank(train: Dataset, test: Dataset, cache_folder: Optional[str], tag: str, msi_tag: str) -> KernelBank:
    others = [m for m in ALL_MODALITIES if m != Modalities.MSI]
    main = KernelBank.cached(
        train, test, others, cache_folder, harmonize=True, representation='reference', tag=tag
    )
    msi = KernelBank.cached(train, test, [Modalities.MSI], cache_folder, tag=msi_tag)
    K_train = dict(main.K_train)
    K_train.update(msi.K_train)
    K_test = dict(main.K_test)
    K_test.update(msi.K_test)
    return KernelBank(list(ALL_MODALITIES), K_train, K_test, train.sample_ids, test.sample_ids, harmonize=True)


# Scores of each modality, of the multimodal models and of the feature-based baselines
def _all_scores(bank: KernelBank, train: Dataset, test: Dataset) -> Dict[str, np.ndarray]:
    scores = {}
    for m in ALL_MODALITIES:
        scores[MODALITY_NAMES[m]] = fit_predict(bank, train, [m], **MAIN_MODEL).scores_test
    scores[MULTIMODAL] = fit_predict(bank, train, ALL_MODALITIES, **MAIN_MODEL).scores_test
    scores[MULTIMODAL_STAGE] = fit_predict(bank, train, ALL_MODALITIES, **STAGE_MODEL).scores_test
    scores[MULTIMODAL_CARSVM] = fit_predict(bank, train, ALL_MODALITIES, **CARSVM_MODEL).scores_test
    for name, (key, compute_feature) in BASELINES.items():
        baseline = UnivariateBaseline(name)
        baseline.fit(compute_feature(train.data[key]), train.y)
        scores[name] = baseline.decision_function(compute_feature(test.data[key]))
    return scores


# Train on the in-house cohort and score the independent cohort. Also returns the scores of the main model on its own
# training samples. `own_msi_controls`: panel of normals made of the controls of the independent cohort
def transfer_experiment(
        inhouse: Dataset,
        external: Dataset,
        results_folder: str,
        cache_folder: Optional[str] = None,
        own_msi_controls: bool = True
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:

    # MSI features
    features = _transferred_msi_features(inhouse, external, results_folder, cache_folder)
    inhouse_features = features[:len(inhouse)]
    external_features = features[len(inhouse):]
    if own_msi_controls:
        external_features = _own_msi_features(external, results_folder, cache_folder)
    train = _with_msi(inhouse, inhouse_features)
    test = _with_msi(external, external_features)

    # Kernels
    msi_tag = 'external-own-msi-v1' if own_msi_controls else 'external-v1'
    bank = _main_bank(train, test, _cache_filepath(cache_folder, 'kernels'), 'external-v1', msi_tag)

    scores = _all_scores(bank, train, test)
    inhouse_scores = fit_predict(bank, train, ALL_MODALITIES, **MAIN_MODEL).scores_train
    return scores, inhouse_scores


# Age of the samples (GEO metadata)
def ages(filepath: str, sample_ids: Sequence[str]) -> np.ndarray:
    meta = pd.read_csv(filepath).set_index('sample_id')
    return meta.loc[list(sample_ids), 'age'].to_numpy(dtype=float)


# AUROC over the case-control pairs whose ages differ by at most `max_gap` years
def age_matched_auroc(y: np.ndarray, scores: np.ndarray, age: np.ndarray, max_gap: float = 5.) -> float:
    cases = np.flatnonzero(y == 1)
    controls = np.flatnonzero(y == 0)
    matched = np.abs(age[cases][:, np.newaxis] - age[controls][np.newaxis, :]) <= max_gap
    difference = scores[cases][:, np.newaxis] - scores[controls][np.newaxis, :]
    return float(np.mean((difference > 0)[matched] + 0.5 * (difference == 0)[matched]))


# Sensitivity and specificity in the independent cohort, when the in-house threshold is recalibrated with some of its
# controls: the threshold is moved to the same number of standard deviations above their mean. Specificity is measured
# on the other controls. Average and 5th-95th percentiles over random draws of the calibration controls
def recalibrated_performance(
        y: np.ndarray,
        scores: np.ndarray,
        inhouse_controls: np.ndarray,
        n_calibration: int,
        specificity: float = 0.95,
        n_draws: int = 2000,
        random_state: int = 0
) -> Dict[str, float]:
    controls = scores[y == 0]
    cancers = scores[y == 1]

    # In-house threshold (same rule as in `stats.sensitivity_at_specificity`)
    threshold = np.quantile(inhouse_controls, specificity, method='higher')
    if n_calibration == 0:
        return {'sensitivity': np.mean(cancers > threshold), 'specificity': np.mean(controls <= threshold)}
    z = (threshold - np.mean(inhouse_controls)) / np.std(inhouse_controls, ddof=1)

    rng = np.random.default_rng(random_state)
    results = {'sensitivity': [], 'specificity': []}
    for _ in range(n_draws):
        order = rng.permutation(len(controls))
        calibration = controls[order[:n_calibration]]
        others = controls[order[n_calibration:]]
        new_threshold = np.mean(calibration) + z * np.std(calibration, ddof=1)
        results['sensitivity'].append(np.mean(cancers > new_threshold))
        results['specificity'].append(np.mean(others <= new_threshold))

    out = {}
    for name, values in results.items():
        out[name] = np.mean(values)
        out[f'{name}_q05'] = np.quantile(values, 0.05)
        out[f'{name}_q95'] = np.quantile(values, 0.95)
    return out
