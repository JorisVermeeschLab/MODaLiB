import hashlib
import itertools
import os
import pickle
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.stats
import tqdm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold

from .dataset import Dataset
from .modalities import MODALITY_CLASSES, MODALITY_NAMES, Modalities
from .msi import MSIScorer
from .pipeline.mkl import MultipleKernelLearning
from .svm import SVM, CARSVM, MultiStageSVM, compute_sample_weights, protocol_balanced_weights


# Version of the kernels of each modality, part of the names of the cache files
MODALITY_VERSIONS = {
    Modalities.FRAG_CELL_TYPE_DECONVOLUTION: 'expression-deconvolution-3',
    Modalities.METH_CELL_TYPE_DECONVOLUTION: 'without-breast-cancer-1'
}


# Kernel matrices of every modality for one (train, test) split
@dataclass
class KernelBank:

    modalities: List[Modalities]
    K_train: Dict[Modalities, np.ndarray]
    K_test: Dict[Modalities, np.ndarray]
    train_ids: np.ndarray
    test_ids: np.ndarray
    probabilistic: bool = False
    harmonize: bool = False
    representation: str = 'native'

    @staticmethod
    def compute(
            dataset_train: Dataset,
            dataset_test: Dataset,
            modalities: Sequence[Modalities],
            probabilistic: bool = False,
            harmonize: bool = False,
            verbose: bool = True,
            representation: str = 'native'
    ) -> 'KernelBank':
        K_train = {}
        K_test = {}
        y = dataset_train.y
        iterator = tqdm.tqdm(modalities, desc='Kernel matrices') if verbose else modalities
        for modality_enum in iterator:

            # Copy the data dictionaries, so that preprocessed arrays do not leak across modalities
            data_train = dict(dataset_train.data)
            data_test = dict(dataset_test.data)

            modality = MODALITY_CLASSES[modality_enum](
                probabilistic=probabilistic,
                harmonize=harmonize,
                cache=False,
                representation=representation
            )
            K_train[modality_enum] = modality.fit_transform(data_train, y=y)
            K_test[modality_enum] = modality.transform(data_test)
        return KernelBank(
            list(modalities), K_train, K_test, dataset_train.sample_ids, dataset_test.sample_ids,
            probabilistic, harmonize, representation
        )

    @staticmethod
    def cached(
            dataset_train: Dataset,
            dataset_test: Dataset,
            modalities: Sequence[Modalities],
            cache_folder: Optional[str],
            probabilistic: bool = False,
            harmonize: bool = False,
            tag: str = '',
            representation: str = 'native'
    ) -> 'KernelBank':
        settings = {'probabilistic': probabilistic, 'harmonize': harmonize, 'representation': representation}
        if cache_folder is None:
            return KernelBank.compute(dataset_train, dataset_test, modalities, **settings)

        # The names of the cache files depend on this key: any change to it invalidates the cached kernels
        key = list(dataset_train.sample_ids) + ['#'] + list(dataset_test.sample_ids)
        key += [str(modality) for modality in modalities]
        key.append(str(probabilistic))
        key.append(f'harmonize={harmonize}' if harmonize else '')
        key.append(tag)
        if representation != 'native':
            key.append(f'representation={representation}')

        # Load cached kernels
        filepath = _cache_filepath(cache_folder, key, modalities)
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                return pickle.load(f)

        # Otherwise, compute them
        bank = KernelBank.compute(dataset_train, dataset_test, modalities, **settings)
        os.makedirs(cache_folder, exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(bank, f)
        return bank


def _cache_filepath(cache_folder: str, key: List[str], modalities: Sequence[Modalities]) -> str:
    text = '|'.join(key)
    suffix = '|'.join([f'{m}={MODALITY_VERSIONS[m]}' for m in modalities if m in MODALITY_VERSIONS])
    if suffix:
        text = text + '|' + suffix
    code = hashlib.md5(text.encode()).hexdigest()[:16]
    return os.path.join(cache_folder, f'kernels-{code}.pkl')


def make_model(
        model_name: str,
        C: float = 1.0,
        C_aux: float = 0.2,
        stage_C: str = 'constant',
        random_state: int = 0xCAFE,
        balanced_stages: bool = True,
        stage_samples: str = 'all',
        detection_samples: str = 'all',
        sharing: float = 1.0
):
    if model_name == 'stage-svm':
        return MultiStageSVM(
            C=C,
            C_aux=C_aux,
            stage_C=stage_C,
            random_state=random_state,
            platt_scaling=False,
            balanced_stages=balanced_stages,
            stage_samples=stage_samples,
            detection_samples=detection_samples,
            sharing=sharing
        )
    if model_name == 'svm':
        return SVM(C=C, random_state=random_state, platt_scaling=False)
    if model_name == 'carsvm':
        # The other arguments are settings of the multi-stage SVM
        return CARSVM(C=C)
    raise NotImplementedError(f'Unknown model "{model_name}"')


@dataclass
class FitResult:

    scores_test: np.ndarray
    scores_train: np.ndarray
    weights: np.ndarray
    modalities: List[Modalities]


# Centre the scores on the median of the training controls and divide them by their weighted standard deviation in the
# training set. Otherwise, the scores of different cross-validation folds are not comparable
def common_scale(
        s_train: np.ndarray,
        s_test: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    centre = np.median(s_train[y == 0])
    mean = np.average(s_train, weights=weights)
    scale = np.sqrt(np.average((s_train - mean) ** 2, weights=weights)) + 1e-12
    return (s_train - centre) / scale, (s_test - centre) / scale


def _training_weights(dataset_train: Dataset, protocol_balanced: bool) -> np.ndarray:
    if protocol_balanced:
        return protocol_balanced_weights(dataset_train.y, dataset_train.reference)
    return compute_sample_weights(dataset_train.y)


def _fit_model(
        K_train: np.ndarray,
        dataset_train: Dataset,
        model_name: str,
        protocol_balanced: bool,
        **settings
):
    y = dataset_train.y
    protocol = None
    sample_weight = None
    if protocol_balanced:
        protocol = dataset_train.reference
        sample_weight = protocol_balanced_weights(y, protocol)
    model = make_model(model_name, **settings)
    if model_name == 'stage-svm':
        return model.fit(
            K_train, dataset_train.annotations, groups=dataset_train.groups,
            sample_weight=sample_weight, protocol=protocol
        )
    if model_name == 'carsvm':
        return model.fit(K_train, y, dataset_train.tf, sample_weight=sample_weight)
    return model.fit(K_train, y, sample_weight=sample_weight)


# Combine the modalities, train a model and score the test samples.
# `fusion`: 'mkl' (one model on the combined kernel) or 'late' (average of one model per modality)
def fit_predict(
        bank: KernelBank,
        dataset_train: Dataset,
        modalities: Sequence[Modalities],
        model_name: str = 'stage-svm',
        supervised_mkl: bool = False,
        C: float = 1.0,
        C_aux: float = 0.2,
        stage_C: str = 'constant',
        fusion: str = 'mkl',
        protocol_balanced: bool = False,
        balanced_stages: bool = True,
        stage_samples: str = 'all',
        detection_samples: str = 'all',
        sharing: float = 1.0
) -> FitResult:
    modalities = list(modalities)
    settings = {
        'model_name': model_name,
        'protocol_balanced': protocol_balanced,
        'C': C,
        'C_aux': C_aux,
        'stage_C': stage_C,
        'balanced_stages': balanced_stages,
        'stage_samples': stage_samples,
        'detection_samples': detection_samples,
        'sharing': sharing
    }
    if fusion == 'late':
        return fit_predict_late(bank, dataset_train, modalities, **settings)
    if fusion != 'mkl':
        raise ValueError(f'Unknown fusion "{fusion}"')

    # Combine kernels
    Ks_train = np.asarray([bank.K_train[m] for m in modalities])
    Ks_test = np.asarray([bank.K_test[m] for m in modalities])
    mkl = MultipleKernelLearning(supervised=supervised_mkl)
    K_train = mkl.fit_transform(Ks_train, dataset_train.y)
    K_test = mkl.transform(Ks_test)

    # Train model and score the samples
    model = _fit_model(K_train, dataset_train, **settings)
    s_train, s_test = common_scale(
        model.decision_function(K_train),
        model.decision_function(K_test),
        dataset_train.y,
        _training_weights(dataset_train, protocol_balanced)
    )
    return FitResult(s_test, s_train, mkl.weights, modalities)


# Additive fusion: average of the decision functions of one model per modality, on a common scale. Unlike with the
# geometric MKL, an uninformative modality does not blur the similarities carried by the others
def fit_predict_late(
        bank: KernelBank,
        dataset_train: Dataset,
        modalities: Sequence[Modalities],
        model_name: str = 'svm',
        C: float = 1.0,
        C_aux: float = 0.2,
        stage_C: str = 'constant',
        protocol_balanced: bool = True,
        balanced_stages: bool = True,
        stage_samples: str = 'all',
        detection_samples: str = 'all',
        sharing: float = 1.0
) -> FitResult:
    y = dataset_train.y
    sample_weight = _training_weights(dataset_train, protocol_balanced)
    scores_train = []
    scores_test = []
    for m in modalities:
        model = _fit_model(
            bank.K_train[m],
            dataset_train,
            model_name,
            protocol_balanced,
            C=C,
            C_aux=C_aux,
            stage_C=stage_C,
            balanced_stages=balanced_stages,
            stage_samples=stage_samples,
            detection_samples=detection_samples,
            sharing=sharing
        )
        s_train = model.decision_function(bank.K_train[m])
        s_test = model.decision_function(bank.K_test[m])
        s_train, s_test = common_scale(s_train, s_test, y, sample_weight)
        scores_train.append(s_train)
        scores_test.append(s_test)
    weights = np.full(len(modalities), 1. / len(modalities))
    return FitResult(np.mean(scores_test, axis=0), np.mean(scores_train, axis=0), weights, list(modalities))


# Cross-validation folds, in which the samples of a sequencing batch are never separated
def cv_splits(
        dataset: Dataset,
        n_splits: int = 5,
        random_state: int = 0,
        scheme: str = 'group-kfold'
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if scheme == 'leave-one-batch-out':
        cv = LeaveOneGroupOut()
    elif scheme == 'group-kfold':
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    else:
        raise ValueError(f'Unknown cross-validation scheme "{scheme}"')
    return list(cv.split(np.zeros(len(dataset)), dataset.y, groups=dataset.groups))


# Kernel matrices of the cross-validation folds, and of the final (train, test) split
@dataclass
class Experiment:

    dataset_train: Dataset
    dataset_test: Dataset
    modalities: List[Modalities]
    probabilistic: bool = False
    harmonize: bool = False
    n_splits: int = 5
    cache_folder: Optional[str] = None
    tag: str = ''
    cv_scheme: str = 'group-kfold'
    folds: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    cv_banks: List[KernelBank] = field(default_factory=list)
    test_bank: Optional[KernelBank] = None
    representation: str = 'native'

    def prepare(self, test: bool = True) -> 'Experiment':
        settings = {
            'probabilistic': self.probabilistic,
            'harmonize': self.harmonize,
            'tag': self.tag,
            'representation': self.representation
        }

        # Cross-validation folds
        self.folds = cv_splits(self.dataset_train, n_splits=self.n_splits, scheme=self.cv_scheme)
        self.cv_banks = []
        for k, (tr, va) in enumerate(self.folds):
            print(f'Fold {k + 1}/{len(self.folds)}')
            bank = KernelBank.cached(
                self.dataset_train[tr], self.dataset_train[va], self.modalities, self.cache_folder, **settings
            )
            self.cv_banks.append(bank)

        # Test set
        if test:
            print('Training set -> test set')
            self.test_bank = KernelBank.cached(
                self.dataset_train, self.dataset_test, self.modalities, self.cache_folder, **settings
            )
        return self

    # Out-of-fold scores of the training set
    def cross_validate(self, modalities: Sequence[Modalities], **kwargs) -> np.ndarray:
        scores = np.zeros(len(self.dataset_train))
        for (tr, va), bank in zip(self.folds, self.cv_banks):
            scores[va] = fit_predict(bank, self.dataset_train[tr], modalities, **kwargs).scores_test
        return scores

    def test(self, modalities: Sequence[Modalities], **kwargs) -> FitResult:
        return fit_predict(self.test_bank, self.dataset_train, modalities, **kwargs)

    # New experiment, in which the kernels of each modality come from a different experiment (same folds)
    @staticmethod
    def assemble(sources: Dict[Modalities, 'Experiment']) -> 'Experiment':
        experiments = list(sources.values())
        modalities = list(sources)
        first = experiments[0]
        for experiment in experiments:
            assert _have_same_folds(first, experiment)

        def merge(banks: List[Optional[KernelBank]]) -> Optional[KernelBank]:
            if any(bank is None for bank in banks):
                return None
            K_train = {}
            K_test = {}
            for m, bank in zip(modalities, banks):
                K_train[m] = bank.K_train[m]
                K_test[m] = bank.K_test[m]
            return KernelBank(
                modalities, K_train, K_test, banks[0].train_ids, banks[0].test_ids, first.probabilistic
            )

        cv_banks = []
        for k in range(len(first.folds)):
            cv_banks.append(merge([experiment.cv_banks[k] for experiment in experiments]))
        return Experiment(
            first.dataset_train,
            first.dataset_test,
            modalities,
            first.probabilistic,
            harmonize=any(experiment.harmonize for experiment in experiments),
            n_splits=first.n_splits,
            cache_folder=None,
            tag=first.tag,
            cv_scheme=first.cv_scheme,
            folds=first.folds,
            cv_banks=cv_banks,
            test_bank=merge([experiment.test_bank for experiment in experiments])
        )


def _have_same_folds(experiment1: Experiment, experiment2: Experiment) -> bool:
    for (_, va1), (_, va2) in zip(experiment1.folds, experiment2.folds):
        if not np.array_equal(va1, va2):
            return False
    return True


# Average of the AUROCs computed separately within each library preparation protocol
def within_protocol_auroc(y: np.ndarray, scores: np.ndarray, protocol: np.ndarray) -> float:
    aurocs = []
    for p in np.unique(protocol):
        mask = (protocol == p)
        if len(np.unique(y[mask])) == 2:
            aurocs.append(roc_auc_score(y[mask], scores[mask]))
    return float(np.mean(aurocs))


# Probability that a case scores higher than a control of the same protocol. Unlike the pooled AUROC, it cannot be
# increased by recognizing the protocol
def stratified_auroc(y: np.ndarray, scores: np.ndarray, protocol: np.ndarray) -> float:
    total = 0.
    n_pairs = 0
    for p in np.unique(protocol):
        mask = (protocol == p)
        n = int(np.sum(y[mask] == 1)) * int(np.sum(y[mask] == 0))
        if n > 0:
            total += n * roc_auc_score(y[mask], scores[mask])
            n_pairs += n
    if n_pairs == 0:
        return np.nan
    return float(total / n_pairs)


def _pooled_auroc(y: np.ndarray, scores: np.ndarray, protocol: np.ndarray) -> float:
    return float(roc_auc_score(y, scores))


# Criteria used for model selection
CRITERIA = {'stratified': stratified_auroc, 'within-protocol': within_protocol_auroc, 'pooled': _pooled_auroc}


# Configuration chosen by cross-validation on the training set
@dataclass
class Configuration:

    harmonized: List[Modalities]
    modalities: List[Modalities]
    single_modality: pd.DataFrame

    # Modalities using the control-referenced representation
    referenced: List[Modalities] = field(default_factory=list)

    # `reference`: raw and harmonized experiments with the control-referenced representation
    def build(
            self,
            raw: Experiment,
            harmonized: Experiment,
            reference: Optional[Tuple[Experiment, Experiment]] = None
    ) -> Experiment:
        variants = {(False, False): raw, (True, False): harmonized}
        if reference is not None:
            variants[(False, True)] = reference[0]
            variants[(True, True)] = reference[1]
        sources = {}
        for m in raw.modalities:
            sources[m] = variants[(m in self.harmonized, m in self.referenced)]
        return Experiment.assemble(sources)


def _is_msi_high(dataset: Dataset) -> np.ndarray:
    return np.asarray(dataset.msi) == 'MSI-H'


# Molecular subtypes with a mechanism-specific signal. A modality that only detects one of them (e.g. MSI) has a low
# AUROC over all cancers
SUBTYPES = {'MSI-H': _is_msi_high}
MIN_SUBTYPE_SIZE = 8


# Choose the harmonization, the representation and the modalities by cross-validation on the training set:
# 1. For each modality, keep the variant with the highest AUROC (`criterion`)
# 2. Discard the modalities whose AUROC is below `min_within_auroc`, for all cancers and for each one of the `subtypes`
def select_configuration(
        raw: Experiment,
        harmonized: Experiment,
        protocol: np.ndarray,
        min_within_auroc: float = 0.7,
        model_name: str = 'svm',
        subtypes: Optional[Dict[str, Callable]] = None,
        reference: Optional[Tuple[Experiment, Experiment]] = None,
        criterion: str = 'stratified',
        **model_kwargs
) -> Configuration:

    # By default, the modalities are scored as components of the additive fusion
    settings = {'fusion': 'late', 'protocol_balanced': True}
    settings.update(model_kwargs)
    auroc = CRITERIA[criterion]
    y = raw.dataset_train.y
    protocol = np.asarray(protocol)

    # Subtypes with enough samples
    masks = {}
    if subtypes is not None:
        for name, is_subtype in subtypes.items():
            mask = np.asarray(is_subtype(raw.dataset_train), dtype=bool) & (y == 1)
            if np.sum(mask) >= MIN_SUBTYPE_SIZE:
                masks[name] = mask

    # Variants of the kernels
    variants = {('raw', 'native'): raw, ('harmonized', 'native'): harmonized}
    if reference is not None:
        variants[('raw', 'referenced')] = reference[0]
        variants[('harmonized', 'referenced')] = reference[1]

    rows = []
    to_harmonize = []
    referenced = []
    selected = []
    for m in raw.modalities:
        row = {'modality': MODALITY_NAMES[m]}

        # Choose the best variant
        scores = {}
        aurocs = {}
        for variant, experiment in variants.items():
            scores[variant] = experiment.cross_validate([m], model_name=model_name, **settings)
            aurocs[variant] = auroc(y, scores[variant], protocol)
            label = variant[0] if reference is None else ', '.join(variant)
            row[f'within-protocol AUROC ({label})'] = aurocs[variant]
        best_variant = max(aurocs, key=aurocs.get)
        row['harmonized'] = (best_variant[0] == 'harmonized')
        if reference is not None:
            row['representation'] = best_variant[1]

        # Keep the modality if it detects all cancers, or one of the subtypes
        best_auroc = aurocs[best_variant]
        for name, mask in masks.items():
            keep = mask | (y == 0)
            subtype_auroc = auroc(y[keep], scores[best_variant][keep], protocol[keep])
            row[f'within-protocol AUROC ({name} vs controls)'] = subtype_auroc
            best_auroc = max(best_auroc, subtype_auroc)
        row['selected'] = (best_auroc >= min_within_auroc)
        rows.append(row)

        if best_variant[0] == 'harmonized':
            to_harmonize.append(m)
        if best_variant[1] == 'referenced':
            referenced.append(m)
        if row['selected']:
            selected.append(m)

    table = pd.DataFrame(rows).set_index('modality')
    return Configuration(harmonized=to_harmonize, modalities=selected, single_modality=table, referenced=referenced)


# Regularization of the stage boundaries of the multi-stage SVM
STAGE_REGULARIZATIONS = {
    'constant': {'stage_C': 'constant', 'C_aux': 0.2},
    'sqrt': {'stage_C': 'sqrt', 'C_aux': 1.0},
    'proportional': {'stage_C': 'proportional', 'C_aux': 1.0},
    'evidence': {'stage_C': 'evidence', 'C_aux': 1.0},
    'auto': {'stage_C': 'auto', 'C_aux': 1.0},
}

# Regularizations compared by default ('auto' refits the whole model 25 times)
DEFAULT_STAGE_RULES = ('constant', 'sqrt', 'proportional', 'evidence')

# Ways of combining the modalities: (fusion, supervised MKL)
FUSION_OPTIONS = {'late': ('late', False), 'mkl': ('mkl', False), 'supervised-mkl': ('mkl', True)}
FUSIONS = ('late', 'mkl', 'supervised-mkl')


# Choose the classifier by cross-validation on the training set.
# Returns the best arguments of `fit_predict` and the performance of all configurations
def select_classifier(
        experiment: Experiment,
        modalities: Sequence[Modalities],
        model_names: Sequence[str] = ('svm', 'stage-svm'),
        Cs: Sequence[float] = (0.1, 1.0, 10.0),
        stage_regularizations: Sequence[str] = DEFAULT_STAGE_RULES,
        fusions: Sequence[str] = FUSIONS,
        protocol_balanced: bool = True,
        criterion: str = 'stratified'
) -> Tuple[Dict[str, object], pd.DataFrame]:
    y = experiment.dataset_train.y
    protocol = np.asarray(experiment.dataset_train.reference)

    # List all configurations
    configurations = []
    for model_name in model_names:
        for fusion_name in fusions:
            fusion, supervised_mkl = FUSION_OPTIONS[fusion_name]
            for C in Cs:
                kwargs = {
                    'model_name': model_name,
                    'fusion': fusion,
                    'supervised_mkl': supervised_mkl,
                    'C': C,
                    'protocol_balanced': protocol_balanced
                }
                if model_name != 'stage-svm':
                    configurations.append(kwargs)
                    continue
                for name in stage_regularizations:
                    stage_kwargs = dict(kwargs)
                    stage_kwargs.update(STAGE_REGULARIZATIONS[name])
                    configurations.append(stage_kwargs)

    # Cross-validation
    rows = []
    for kwargs in configurations:
        scores = experiment.cross_validate(modalities, **kwargs)
        row = dict(kwargs)
        row['cv_auroc'] = CRITERIA[criterion](y, scores, protocol)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values('cv_auroc', ascending=False).reset_index(drop=True)

    # Arguments of the best configuration, without the missing ones
    best = {}
    for name, value in table.iloc[0].to_dict().items():
        is_missing = isinstance(value, float) and np.isnan(value)
        if (name != 'cv_auroc') and (not is_missing):
            best[name] = value
    best['supervised_mkl'] = bool(best['supervised_mkl'])
    best['protocol_balanced'] = bool(best['protocol_balanced'])
    best['C'] = float(best['C'])
    return best, table


@dataclass
class AblationResult:

    # One row per run: performance, design choices and modalities
    table: pd.DataFrame

    # For each evaluation ('cv', 'test'): scores (runs x samples) and labels of the samples
    scores: Dict[str, np.ndarray]
    y: Dict[str, np.ndarray]


# AUROC of every row of a (runs x samples) matrix, from the Mann-Whitney statistic
def _auroc_rows(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    R = scipy.stats.rankdata(S, axis=1)
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    return (np.sum(R[:, y == 1], axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)


# Linear regression of the AUROC of the runs on the design choices (`terms`). As all runs are scored on the same samples,
# they are not independent: confidence intervals and p-values are obtained by resampling the samples, within cases and
# controls (and within `strata`, in which case the outcome is the stratified AUROC)
def design_choice_regression(
        ablation: AblationResult,
        terms: Sequence[str],
        evaluation: str = 'cv',
        n_bootstrap: int = 1000,
        random_state: int = 0,
        strata: Optional[np.ndarray] = None
) -> pd.DataFrame:
    table = ablation.table
    S = ablation.scores[evaluation]
    y = ablation.y[evaluation]

    # Design matrix
    X = [np.ones(len(table))]
    for term in terms:
        X.append(table[term].to_numpy(dtype=float))
    X = np.column_stack(X)
    X_pinv = np.linalg.pinv(X)

    # Cases and controls of each stratum
    if strata is None:
        strata = np.zeros(len(y), dtype=int)
    strata = np.asarray(strata)
    cells = []
    n_pairs = []
    for s in np.unique(strata):
        cases = np.where((strata == s) & (y == 1))[0]
        controls = np.where((strata == s) & (y == 0))[0]
        if min(len(cases), len(controls)) > 0:
            cells.append((cases, controls))
            n_pairs.append(len(cases) * len(controls))
    n_pairs = np.asarray(n_pairs, dtype=float)

    # AUROC of every run, on all samples or on a bootstrap sample
    def compute_aurocs(rng: Optional[np.random.Generator] = None) -> np.ndarray:
        total = 0.
        for (cases, controls), n in zip(cells, n_pairs):
            if rng is not None:
                cases = rng.choice(cases, len(cases))
                controls = rng.choice(controls, len(controls))
            idx = np.concatenate([cases, controls])
            total = total + n * _auroc_rows(S[:, idx], y[idx])
        return total / np.sum(n_pairs)

    beta = X_pinv @ compute_aurocs()
    rng = np.random.default_rng(random_state)
    boot = np.empty((n_bootstrap, X.shape[1]))
    for i in tqdm.tqdm(range(n_bootstrap), desc='Bootstrap'):
        boot[i] = X_pinv @ compute_aurocs(rng)

    # Two-sided p-value of a zero coefficient
    tail = np.minimum(np.mean(boot <= 0, axis=0), np.mean(boot >= 0, axis=0))
    p_values = np.minimum(1., 2 * tail + 1. / n_bootstrap)

    return pd.DataFrame({
        'Coefficient': beta,
        'Std. err. (bootstrap)': np.std(boot, axis=0, ddof=1),
        '0.025': np.quantile(boot, 0.025, axis=0),
        '0.975': np.quantile(boot, 0.975, axis=0),
        'p-value (bootstrap)': p_values
    }, index=['Intercept'] + list(terms))


# Ordinary least squares regression of a column of the ablation table on the design choices. The runs are treated as
# independent, so the p-values are too small (see `design_choice_regression`)
def design_choice_ols(
        table: pd.DataFrame,
        terms: Sequence[str],
        outcome: str,
        interactions: bool = False
) -> pd.DataFrame:
    import statsmodels.api as sm
    terms = list(terms)
    X = table[terms].astype(float)
    if interactions:
        for i in range(len(terms)):
            for j in range(i + 1, len(terms)):
                X[f'{terms[i]} x {terms[j]}'] = X[terms[i]] * X[terms[j]]
    X = sm.add_constant(X).rename(columns={'const': 'Intercept'})
    fit = sm.OLS(table[outcome].astype(float), X).fit()
    ci = fit.conf_int()
    out = pd.DataFrame({
        'Coefficient': fit.params,
        'Std. err.': fit.bse,
        't': fit.tvalues,
        'p-value': fit.pvalues,
        '0.025': ci[0],
        '0.975': ci[1]
    })
    out.attrs['r_squared'] = fit.rsquared
    out.attrs['n_runs'] = int(fit.nobs)
    return out


# Main model: additive fusion of all modalities, without any tuning
MAIN_MODEL = {'model_name': 'svm', 'fusion': 'late', 'C': 1.0, 'protocol_balanced': True}

# Settings of the multi-stage SVM: best of 720 for the cross-validated AUROC on the in-house samples, which is
# therefore optimistic
STAGE_SETTINGS = {
    'stage_C': 'proportional',
    'C_aux': 30.0,
    'stage_samples': 'all',
    'detection_samples': 'inverse-cube',
    'sharing': 0.3
}
STAGE_MODEL = dict(MAIN_MODEL, model_name='stage-svm', **STAGE_SETTINGS)

# CARSVM with its default settings, tuned on the same samples
CARSVM_MODEL = dict(MAIN_MODEL, model_name='carsvm')


# Kernels of the main model: MSI scores are already calibrated on the controls, so their native kernel is used
def main_experiment(native: Experiment, main: Experiment) -> Experiment:
    sources = {}
    for m in main.modalities:
        sources[m] = native if m == Modalities.MSI else main
    return Experiment.assemble(sources)


# Scores of each modality. The additive fusion of any subset of modalities is the average of their scores
def component_scores(experiment: Experiment, evaluation: str = 'cv', **model_kwargs) -> Dict[Modalities, np.ndarray]:
    kwargs = dict(MAIN_MODEL)
    kwargs.update(model_kwargs)
    kwargs['fusion'] = 'late'
    scores = {}
    for m in experiment.modalities:
        if evaluation == 'cv':
            scores[m] = experiment.cross_validate([m], **kwargs)
        else:
            scores[m] = experiment.test([m], **kwargs).scores_test
    return scores


# Performance of the additive fusion of every subset of modalities
def synergy_analysis(components: Dict[Modalities, np.ndarray], y: np.ndarray, protocol: np.ndarray) -> pd.DataFrame:
    modalities = list(components)
    S = np.asarray([components[m] for m in modalities])

    # Enumerate the subsets
    subsets = []
    for i in range(1, 2 ** len(modalities)):
        subsets.append([(i >> j) & 1 for j in range(len(modalities))])
    subsets = np.asarray(subsets, dtype=float)
    sizes = np.sum(subsets, axis=1)
    fused = (subsets @ S) / sizes[:, np.newaxis]

    # Protocol-stratified AUROC
    protocol = np.asarray(protocol)
    total = np.zeros(len(fused))
    n_pairs = 0
    for p in np.unique(protocol):
        mask = (protocol == p)
        n = int(np.sum(y[mask] == 1)) * int(np.sum(y[mask] == 0))
        if n > 0:
            total += n * _auroc_rows(fused[:, mask], y[mask])
            n_pairs += n

    table = pd.DataFrame({'n_modalities': sizes.astype(int), 'pooled': _auroc_rows(fused, y)})
    table['stratified'] = total / n_pairs
    for j, m in enumerate(modalities):
        table[m.name] = subsets[:, j].astype(int)
    return table


def _standardize(x: np.ndarray) -> np.ndarray:
    return (x - np.mean(x)) / (np.std(x) + 1e-12)


# Does `score` carry information on the diagnosis beyond `other` and the protocol? Logistic regression of the diagnosis
# on the protocol, `other` and `score`. The p-value is obtained by permuting `score` between samples of the same protocol
# and of the same quantile group of `other`
def conditional_contribution(
        y: np.ndarray,
        score: np.ndarray,
        other: np.ndarray,
        protocol: np.ndarray,
        n_permutations: int = 2000,
        n_strata: int = 10,
        random_state: int = 0
) -> Dict[str, float]:
    import statsmodels.api as sm
    y = np.asarray(y)
    score = np.asarray(score, float)
    other = np.asarray(other, float)
    protocol = np.asarray(protocol)

    # Covariates
    protocols = np.unique(protocol)
    X = [np.ones(len(y)), _standardize(other)]
    for p in protocols[1:]:
        X.append((protocol == p).astype(float))
    X = np.column_stack(X)

    # Groups of samples between which the scores are permuted
    strata = np.zeros(len(y), dtype=int)
    for i, p in enumerate(protocols):
        idx = np.where(protocol == p)[0]
        ranks = np.argsort(np.argsort(other[idx]))
        strata[idx] = i * n_strata + ranks * n_strata // len(idx)

    def fit(covariates: np.ndarray):
        return sm.Logit(y, covariates).fit(disp=0, method='bfgs', maxiter=500)

    # Likelihood-ratio statistic
    full = fit(np.column_stack([X, _standardize(score)]))
    statistic = 2 * (full.llf - fit(X).llf)

    # Null distribution of the log-likelihood
    rng = np.random.default_rng(random_state)
    llf = []
    for _ in range(n_permutations):
        permuted = score.copy()
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            permuted[idx] = score[rng.permutation(idx)]
        llf.append(fit(np.column_stack([X, _standardize(permuted)])).llf)
    n_extreme = np.sum(np.asarray(llf) >= full.llf)

    return {
        'odds_ratio_per_sd': float(np.exp(full.params[-1])),
        'p_permutation': float((1 + n_extreme) / (1 + n_permutations)),
        'p_likelihood_ratio': float(scipy.stats.chi2.sf(max(statistic, 0.), 1))
    }


# For each modality: what the average of the other modalities adds to it, and what it adds to them
def complementarity_table(
        components: Dict[Modalities, np.ndarray],
        y: np.ndarray,
        protocol: np.ndarray,
        **kwargs
) -> pd.DataFrame:
    rows = {}
    for m in components:
        others = np.mean([scores for m2, scores in components.items() if m2 != m], axis=0)
        row = {}
        for name, value in conditional_contribution(y, others, components[m], protocol, **kwargs).items():
            row[f'others_given_it_{name}'] = value
        for name, value in conditional_contribution(y, components[m], others, protocol, **kwargs).items():
            row[f'it_given_others_{name}'] = value
        rows[MODALITY_NAMES[m]] = row
    return pd.DataFrame(rows).T


# Random combinations of modalities, plus all modalities
def _random_combinations(n_modalities: int, n_combinations: int, random_state: int) -> List[Tuple[int, ...]]:
    rng = np.random.default_rng(random_state)
    combinations = set()
    while len(combinations) < n_combinations:
        k = int(rng.integers(1, n_modalities + 1))
        combination = rng.choice(n_modalities, k, replace=False)
        combinations.add(tuple(sorted(combination.tolist())))
    combinations.add(tuple(range(n_modalities)))
    return sorted(combinations)


# Splits of an evaluation: training set, indices of the scored samples and kernels
def _evaluation_splits(experiment: Experiment, evaluation: str) -> List[Tuple[Dataset, np.ndarray, KernelBank]]:
    if evaluation == 'test':
        return [(experiment.dataset_train, np.arange(len(experiment.dataset_test)), experiment.test_bank)]
    splits = []
    for (tr, va), bank in zip(experiment.folds, experiment.cv_banks):
        splits.append((experiment.dataset_train[tr], va, bank))
    return splits


# Scores of the geometric MKL of a subset of modalities. The weights are computed from the covariances between the
# blocks of kernel principal components, which avoids recomputing the decompositions for each subset
def _geometric_scores(
        splits: List[Tuple[Dataset, np.ndarray, KernelBank]],
        covariances: List[np.ndarray],
        modalities: List[Modalities],
        subset: List[Modalities],
        n_samples: int,
        **kwargs
) -> np.ndarray:
    scores = np.zeros(n_samples)
    idx = [modalities.index(m) for m in subset]
    for (dataset, va, bank), covariance in zip(splits, covariances):
        mkl = MultipleKernelLearning(supervised=False)
        weights = np.sum(covariance[np.ix_(idx, idx)], axis=0) + 1e-10
        mkl.weights = weights / np.sum(weights)
        K_train = mkl.transform(np.asarray([bank.K_train[m] for m in subset]))
        K_test = mkl.transform(np.asarray([bank.K_test[m] for m in subset]))
        model = _fit_model(K_train, dataset, **kwargs)
        _, scores[va] = common_scale(
            model.decision_function(K_train),
            model.decision_function(K_test),
            dataset.y,
            _training_weights(dataset, kwargs['protocol_balanced'])
        )
    return scores


# Performance of random combinations of modalities under every combination of design choices: kernel variants (keys of
# `experiments`, named after `flag_names`), balanced weights, additive or geometric fusion, regular or multi-stage SVM.
# Completed kernel variants are saved in `checkpoint_path`
def fusion_ablation(
        experiments: Dict[Tuple, Experiment],
        n_combinations: int = 60,
        random_state: int = 0,
        flag_names: Sequence[str] = ('probabilistic', 'harmonized', 'referenced'),
        evaluations: Sequence[str] = ('cv', 'test'),
        checkpoint_path: Optional[str] = None
) -> AblationResult:
    first = next(iter(experiments.values()))
    modalities = first.modalities
    combinations = _random_combinations(len(modalities), n_combinations, random_state)
    ys = {'cv': first.dataset_train.y, 'test': first.dataset_test.y}
    protocols = {
        'cv': np.asarray(first.dataset_train.reference),
        'test': np.asarray(first.dataset_test.reference)
    }

    # Load completed kernel variants
    done = {}
    if checkpoint_path and os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'rb') as f:
            done = pickle.load(f)

    for flags, experiment in experiments.items():
        if flags in done:
            continue

        splits = {}
        covariances = {}
        for e in evaluations:
            splits[e] = _evaluation_splits(experiment, e)
            covariances[e] = []
            for _, _, bank in splits[e]:
                Ks = np.asarray([bank.K_train[m] for m in modalities])
                covariances[e].append(MultipleKernelLearning.block_covariances(Ks))

        rows = []
        scores = {e: [] for e in evaluations}
        for balanced, model_name in itertools.product((False, True), ('svm', 'stage-svm')):
            kwargs = {'model_name': model_name, 'protocol_balanced': balanced}
            if model_name == 'stage-svm':
                kwargs.update(STAGE_SETTINGS)
            components = {e: component_scores(experiment, e, **kwargs) for e in evaluations}
            for additive in (False, True):
                for c, combination in enumerate(combinations):
                    subset = [modalities[i] for i in combination]

                    # Design choices
                    row = {'combination': c}
                    for name, flag in zip(flag_names, flags):
                        row[name] = int(flag)
                    row['protocol_balanced'] = int(balanced)
                    row['additive_fusion'] = int(additive)
                    row['stage_svm'] = int(model_name == 'stage-svm')
                    row['n_modalities'] = len(subset)

                    # Performance
                    for e in evaluations:
                        if additive:
                            s = np.mean([components[e][m] for m in subset], axis=0)
                        else:
                            s = _geometric_scores(
                                splits[e], covariances[e], modalities, subset, len(ys[e]), **kwargs
                            )
                        scores[e].append(s)
                        row[f'auroc_{e}'] = roc_auc_score(ys[e], s)
                        row[f'stratified_{e}'] = stratified_auroc(ys[e], s, protocols[e])

                    # Modalities
                    for m in modalities:
                        row[m.name] = int(m in subset)
                    rows.append(row)

        done[flags] = (rows, scores)
        print('Ablation, kernel variant', dict(zip(flag_names, flags)), 'done', flush=True)
        if checkpoint_path:
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(done, f)

    # Merge the kernel variants
    all_rows = []
    all_scores = {e: [] for e in evaluations}
    for flags in experiments:
        rows, scores = done[flags]
        all_rows += rows
        for e in evaluations:
            all_scores[e] += scores[e]
    return AblationResult(
        pd.DataFrame(all_rows),
        {e: np.asarray(all_scores[e]) for e in evaluations},
        {e: ys[e] for e in evaluations}
    )


# Experiment restricted to the training samples of outer fold k. The inner folds are cut out of the outer training
# kernels, and the test set is the held-out part of the outer fold
def _inner_experiment(outer: Experiment, k: int, n_inner_splits: int, random_state: int = 0) -> Experiment:
    tr, _ = outer.folds[k]
    outer_bank = outer.cv_banks[k]
    dataset = outer.dataset_train[tr]
    folds = cv_splits(dataset, n_splits=n_inner_splits, random_state=random_state)
    banks = []
    for inner_tr, inner_va in folds:
        K_train = {}
        K_test = {}
        for m in outer.modalities:
            K_train[m] = outer_bank.K_train[m][np.ix_(inner_tr, inner_tr)]
            K_test[m] = outer_bank.K_train[m][np.ix_(inner_va, inner_tr)]
        banks.append(KernelBank(
            list(outer.modalities), K_train, K_test, dataset.sample_ids[inner_tr], dataset.sample_ids[inner_va],
            outer.probabilistic, outer.harmonize
        ))
    return Experiment(
        dataset,
        outer.dataset_test,
        list(outer.modalities),
        outer.probabilistic,
        outer.harmonize,
        n_splits=n_inner_splits,
        cache_folder=None,
        tag=outer.tag,
        cv_scheme='group-kfold',
        folds=folds,
        cv_banks=banks,
        test_bank=outer_bank
    )


@dataclass
class NestedResult:

    # Out-of-fold scores of the training set, and configuration selected in each outer fold
    scores: np.ndarray
    choices: pd.DataFrame


# Modality with the highest AUROC, whatever the variant
def _best_modality(config: Configuration, modalities: List[Modalities]) -> List[Modalities]:
    columns = []
    for column in config.single_modality.columns:
        if column.startswith('within-protocol AUROC (') and ('raw' in column or 'harmonized' in column):
            columns.append(column)
    best = config.single_modality[columns].max(axis=1).idxmax()
    return [m for m in modalities if MODALITY_NAMES[m] == best]


# Nested cross-validation of the whole procedure: in each outer fold, the configuration and the classifier are selected
# by inner cross-validation on the training samples. Completed outer folds are saved in `checkpoint_path`
def nested_cross_validate(
        raw: Experiment,
        harmonized: Experiment,
        protocol: np.ndarray,
        model_names: Sequence[str] = ('svm', 'stage-svm'),
        Cs: Sequence[float] = (0.1, 1.0, 10.0),
        stage_regularizations: Sequence[str] = DEFAULT_STAGE_RULES,
        fusions: Sequence[str] = FUSIONS,
        protocol_balanced: bool = True,
        criterion: str = 'stratified',
        min_within_auroc: float = 0.7,
        n_inner_splits: int = 5,
        verbose: bool = True,
        subtypes: Optional[Dict[str, Callable]] = None,
        reference: Optional[Tuple[Experiment, Experiment]] = None,
        checkpoint_path: Optional[str] = None
) -> NestedResult:
    assert _have_same_folds(raw, harmonized)
    dataset = raw.dataset_train
    protocol = np.asarray(protocol)
    scores = np.zeros(len(dataset))
    rows = []

    # Resume from the first outer fold not yet completed
    if (checkpoint_path is not None) and os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'rb') as f:
            checkpoint = pickle.load(f)
        assert np.array_equal(checkpoint['sample_ids'], np.asarray(dataset.sample_ids)), 'Checkpoint of another dataset'
        scores = checkpoint['scores']
        rows = checkpoint['rows']

    iterator = range(len(rows), len(raw.folds))
    if verbose:
        iterator = tqdm.tqdm(iterator, desc='Nested CV (outer folds)')
    for k in iterator:
        tr, va = raw.folds[k]
        inner_raw = _inner_experiment(raw, k, n_inner_splits)
        inner_harmonized = _inner_experiment(harmonized, k, n_inner_splits)
        inner_reference = None
        if reference is not None:
            inner_reference = tuple(_inner_experiment(experiment, k, n_inner_splits) for experiment in reference)

        # Select the harmonization, the representation and the modalities
        config = select_configuration(
            inner_raw,
            inner_harmonized,
            protocol[tr],
            min_within_auroc=min_within_auroc,
            subtypes=subtypes,
            reference=inner_reference,
            criterion=criterion,
            protocol_balanced=protocol_balanced
        )
        if len(config.modalities) == 0:
            config.modalities = _best_modality(config, raw.modalities)

        # Select the classifier
        inner = config.build(inner_raw, inner_harmonized, inner_reference)
        best, table = select_classifier(
            inner,
            config.modalities,
            model_names=model_names,
            Cs=Cs,
            stage_regularizations=stage_regularizations,
            fusions=fusions,
            protocol_balanced=protocol_balanced,
            criterion=criterion
        )

        # Score the held-out samples
        scores[va] = inner.test(config.modalities, **best).scores_test

        row = {
            'fold': k,
            'held_out': ', '.join([str(group) for group in np.unique(dataset.groups[va])]),
            'n': len(va),
            'n_cancers': int(np.sum(dataset.y[va])),
            'inner_cv_auroc': float(table['cv_auroc'].iloc[0]),
            'modalities': ', '.join([MODALITY_NAMES[m] for m in config.modalities]),
            'harmonized': ', '.join([MODALITY_NAMES[m] for m in config.harmonized]),
            'referenced': ', '.join([MODALITY_NAMES[m] for m in config.referenced])
        }
        row.update(best)
        rows.append(row)

        if checkpoint_path is not None:
            checkpoint = {'sample_ids': np.asarray(dataset.sample_ids), 'scores': scores, 'rows': rows}
            with open(checkpoint_path + '.tmp', 'wb') as f:
                pickle.dump(checkpoint, f)
            os.replace(checkpoint_path + '.tmp', checkpoint_path)

    if (checkpoint_path is not None) and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
    return NestedResult(scores, pd.DataFrame(rows))


# Copies of the experiments, in which the MSI scores of each cross-validation fold are computed with a panel of normals
# made of the training controls of this fold only. The scores are cached in `cache_filepath`
def with_fold_specific_msi(
        experiments: Sequence[Experiment],
        cache_filepath: Optional[str] = None,
        verbose: bool = True
) -> List[Experiment]:
    first = experiments[0]
    for experiment in experiments:
        assert _have_same_folds(first, experiment)
    dataset = first.dataset_train
    y = dataset.y

    # MSI features of all samples in each fold
    features = {}
    if (cache_filepath is not None) and os.path.exists(cache_filepath):
        with open(cache_filepath, 'rb') as f:
            features = pickle.load(f)
    iterator = range(len(first.folds))
    if verbose:
        iterator = tqdm.tqdm(iterator, desc='Fold-specific MSI features')
    for k in iterator:
        if k in features:
            continue
        tr, _ = first.folds[k]
        is_pon = np.zeros(len(y), dtype=bool)
        is_pon[tr] = (y[tr] == 0)
        scorer = MSIScorer(verbose=False)
        table = scorer.fit_transform(dataset.data['MSI'], is_pon, sample_ids=list(dataset.sample_ids))
        features[k] = table[['msi_score', 'beta_homo', 'beta_tri']].to_numpy()
        if cache_filepath is not None:
            with open(cache_filepath, 'wb') as f:
                pickle.dump(features, f)

    # Recompute the MSI kernels
    out = []
    for experiment in experiments:
        banks = []
        for k, (tr, va) in enumerate(experiment.folds):
            bank = experiment.cv_banks[k]
            data_train = dict(dataset[tr].data)
            data_test = dict(dataset[va].data)
            data_train['MSI features'] = features[k][tr]
            data_test['MSI features'] = features[k][va]
            modality = MODALITY_CLASSES[Modalities.MSI](
                probabilistic=experiment.probabilistic,
                harmonize=bank.harmonize,
                cache=False,
                representation=experiment.representation
            )
            K_train = dict(bank.K_train)
            K_test = dict(bank.K_test)
            K_train[Modalities.MSI] = modality.fit_transform(data_train, y=y[tr])
            K_test[Modalities.MSI] = modality.transform(data_test)
            banks.append(replace(bank, K_train=K_train, K_test=K_test))
        out.append(replace(experiment, cv_banks=banks))
    return out
