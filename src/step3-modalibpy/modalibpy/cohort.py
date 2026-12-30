import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import tqdm
from sklearn.preprocessing import LabelEncoder

from .dataset import Dataset
from .stages.base import Annotation


# Arrays loaded from each feature file. In the dataset, keys are followed by the name of the region list
# (e.g. "Nucleosome score histogram | ctcf"), except for the genome-wide 50 kb bins
REGION_KEYS: Dict[str, List[str]] = {
    '50kb-noXY': [
        'Coverage', 'GC-content', 'Mappability', 'CAFF', 'Proportion of long fragments', 'Nucleosome positioning',
        'Fragment length counts', 'End-motif probability (5 prime)', 'End-motif probability (3 prime)',
        'Nucleosome score histogram', 'CpG Methylation (first moment)', 'CpG count',
        'R1 methylation', 'R2 methylation', 'OT-R1', 'OT-R2', 'OB-R1', 'OB-R2',
    ],
    'meth': ['CpG Methylation (first moment)', 'CpG count', 'Fully methylated fragment ratio', 'Coverage'],
    'metdecode-noXY': ['CpG Methylation (first moment)', 'CpG count', 'GC-content'],
    'genebodies-noXY': [
        'Proportion of long fragments', 'Coverage', 'Nucleosome positioning', 'Nucleosome score histogram',
    ],
    'promoters-noXY': ['Nucleosome positioning', 'Nucleosome score histogram', 'Coverage'],
    'tss-noXY': ['Nucleosome score histogram'],
    'ctcf-noXY': ['Nucleosome positioning', 'Nucleosome score histogram'],
}

REGION_ALIASES: Dict[str, str] = {
    'meth': 'dmrs',
    'metdecode-noXY': 'metdecode',
    'genebodies-noXY': 'genebodies',
    'promoters-noXY': 'promoters',
    'tss-noXY': 'tss',
    'ctcf-noXY': 'ctcf',
}

# Number of read positions used to compute the methylation near the fragment ends (jaggedness)
JAG_WINDOW = 30


# Main stage number (0-4) of an AJCC stage ("IIIB", "IV", ...)
def parse_stage(stage) -> float:
    if not isinstance(stage, str) or (stage.strip() == ''):
        return np.nan
    s = stage.strip().upper()
    for prefix, value in [('IV', 4.), ('III', 3.), ('II', 2.), ('I', 1.), ('0', 0.)]:
        if s.startswith(prefix):
            return value
    return np.nan


def load_sample_sheets(config_folder: str, ichor_filepath: Optional[str] = None) -> pd.DataFrame:
    meta = pd.read_csv(os.path.join(config_folder, 'samples.csv'))
    pregnant = pd.read_csv(os.path.join(config_folder, 'pregnant_controls.csv'))

    # Pregnant women are placed after the other samples
    is_pregnant = meta['sample_id'].isin(pregnant['sample_id'])
    meta['split'] = np.where(is_pregnant, 'pregnant', 'in-house')
    meta['GA'] = meta['sample_id'].map(pregnant.set_index('sample_id')['GA'])
    meta = pd.concat([meta[~is_pregnant], meta[is_pregnant]], ignore_index=True)

    meta['is_cancer'] = (meta['category'] == 'cancer')
    control_group = np.where(meta['split'] == 'pregnant', 'Pregnant', 'Control')
    meta['group'] = np.where(meta['is_cancer'], 'Cancer', control_group)

    stages = []
    for stage, is_cancer in zip(meta['cancer_stage'], meta['is_cancer']):
        stages.append(parse_stage(stage) if is_cancer else np.nan)
    meta['stage'] = stages

    msi_labels = {'MSI-High': 'MSI-H', 'MSS': 'MSS'}
    meta['msi'] = [msi_labels.get(status, '') for status in meta['msi_status']]
    meta['batch'] = meta['batch'].fillna('Unknown batch')
    meta['cancer_location'] = meta['cancer_location'].fillna('')

    # Tumour fractions estimated by ichorCNA
    if 'ichorcna_tf' in meta.columns:
        meta['tf'] = meta['ichorcna_tf'].astype(float)
    elif (ichor_filepath is not None) and os.path.exists(ichor_filepath):
        ichor = pd.read_csv(ichor_filepath, sep='\t', header=None, names=['sample', 'tf', 'ploidy'])
        ichor['sample'] = ichor['sample'].astype(str).str.split('_').str[0]
        tf = dict(zip(ichor['sample'], ichor['tf']))
        meta['tf'] = [tf.get(sample_id, np.nan) for sample_id in meta['sample_id']]
    else:
        meta['tf'] = np.nan
    return meta


# Methylated and total CpG counts per fragment length, in the first (R1) and last (R2) positions of the fragments
def _jaggedness_summaries(M: np.ndarray, U: np.ndarray, window: int = JAG_WINDOW) -> Dict[str, np.ndarray]:
    n_lengths = M.shape[0]
    out = {}
    for key in ['Jag R1 methylated', 'Jag R1 total', 'Jag R2 methylated', 'Jag R2 total']:
        out[key] = np.zeros(n_lengths, dtype=np.float32)

    T = M + U
    for length in range(1, n_lengths):
        end = min(length, window)
        start = max(0, length - window)
        out['Jag R1 methylated'][length] = np.sum(M[length, :end])
        out['Jag R1 total'][length] = np.sum(T[length, :end])
        out['Jag R2 methylated'][length] = np.sum(M[length, start:length])
        out['Jag R2 total'][length] = np.sum(T[length, start:length])
    return out


def _load_sample(features_folder: str, sample_id: str, with_msi: bool = True) -> Dict[str, np.ndarray]:
    sample = {}
    for region, keys in REGION_KEYS.items():
        z = np.load(os.path.join(features_folder, sample_id, f'{region}.npz'))
        suffix = '' if region == '50kb-noXY' else f' | {REGION_ALIASES[region]}'
        for key in keys:
            sample[key + suffix] = np.asarray(z[key], dtype=np.float32)
        if region == '50kb-noXY':
            sample.update(_jaggedness_summaries(z['Overall-methylated-counts'], z['Overall-unmethylated-counts']))

    msi_filepath = os.path.join(features_folder, sample_id, 'msi.npz')
    if with_msi and os.path.exists(msi_filepath):
        z = np.load(msi_filepath)
        sample['MSI'] = {key: z[key] for key in z.files}
    return sample


# Returns None if the cached samples are not the requested ones. Their order may differ
def _load_cached_features(sample_ids: List[str], cache_filepath: str) -> Optional[Dict[str, object]]:
    z = np.load(cache_filepath, allow_pickle=True)
    cached_ids = list(z['__sample_ids__'])
    if set(cached_ids) != set(sample_ids):
        return None

    position = {sample_id: i for i, sample_id in enumerate(cached_ids)}
    order = np.asarray([position[sample_id] for sample_id in sample_ids], dtype=int)
    data = {}
    for key in z.files:
        if key not in {'__sample_ids__', '__msi__'}:
            data[key] = z[key][order]
    data['MSI'] = list(z['__msi__'][order])
    return data


# Arrays have shape (n_samples, ...), except the MSI counts: a list with one dictionary per sample,
# because the number of loci varies (None without MSI, as these counts take about 16 MB per sample)
def load_features(sample_ids: Sequence[str], results_folder: str, cache_filepath: Optional[str] = None,
                  with_msi: bool = True) -> Dict[str, object]:
    sample_ids = list(sample_ids)
    if (cache_filepath is not None) and os.path.exists(cache_filepath):
        data = _load_cached_features(sample_ids, cache_filepath)
        if data is not None:
            return data

    features_folder = os.path.join(results_folder, 'features')
    stacked: Dict[str, list] = {}
    msi = []
    for sample_id in tqdm.tqdm(sample_ids, desc='Loading features'):
        sample = _load_sample(features_folder, sample_id, with_msi=with_msi)
        msi.append(sample.pop('MSI', None))
        for key, value in sample.items():
            stacked.setdefault(key, []).append(value)
    data = {key: np.stack(values, axis=0) for key, values in stacked.items()}

    if cache_filepath is not None:
        os.makedirs(os.path.dirname(cache_filepath), exist_ok=True)
        msi_array = np.empty(len(msi), dtype=object)
        msi_array[:] = msi
        np.savez(cache_filepath, __sample_ids__=np.asarray(sample_ids), __msi__=msi_array, **data)
    data['MSI'] = msi
    return data


# For the arrays that are not in REGION_KEYS, hence not in the cache
def load_region_feature(sample_ids: Sequence[str], results_folder: str, region: str, key: str) -> np.ndarray:
    values = []
    for sample_id in sample_ids:
        with np.load(os.path.join(results_folder, 'features', sample_id, f'{region}.npz')) as z:
            values.append(np.asarray(z[key], dtype=np.float32))
    return np.stack(values)


# Inputs of the expression deconvolution: proportion of long fragments in the promoters, and number of long fragments
# in the 50 kb bin of the middle of each gene and in the 5 bins centred on it (0 for the bins that are not covered)
def add_gene_neighbourhood(
        data: Dict[str, object],
        sample_ids: Sequence[str],
        results_folder: str,
        regions_folder: str
) -> None:
    data['Proportion of long fragments | promoters'] = load_region_feature(
        sample_ids, results_folder, 'promoters-noXY', 'Proportion of long fragments'
    )

    bins = pd.read_csv(
        os.path.join(regions_folder, 'all-regions-no-XY.csv'),
        names=['chr_id', 'start', 'end', 'name']
    )
    genes = pd.read_csv(
        os.path.join(regions_folder, 'genebodies-no-XY.csv'),
        names=['chr_id', 'start', 'end', 'gene']
    )
    genes = genes.iloc[np.asarray(data['FragDeconv-gene-idx'], dtype=int)]

    # Index of each bin, by chromosome and position
    position = {}
    for i, (chr_id, start) in enumerate(zip(bins['chr_id'], bins['start'])):
        position[(str(chr_id), start // 50000)] = i

    # Bins around the middle of each gene (-1 if not covered)
    middle = ((genes['start'] + genes['end']) // 2) // 50000
    neighbours = []
    for chr_id, k in zip(genes['chr_id'], middle):
        neighbours.append([position.get((str(chr_id), k + offset), -1) for offset in range(-2, 3)])
    neighbours = np.asarray(neighbours)

    long_coverage = np.asarray(data['Coverage']) * np.nan_to_num(np.asarray(data['Proportion of long fragments']))
    for width in (1, 5):
        total = 0
        for j in range(2 - width // 2, 3 + width // 2):
            idx = neighbours[:, j]
            total = total + long_coverage[:, idx] * (idx >= 0)
        data[f'FragDeconv-neighbourhood-{width}'] = total


def build_dataset(meta: pd.DataFrame, data: Dict[str, object]) -> Dataset:
    annotations = []
    for row in meta.itertuples():
        if row.is_cancer:
            stage = row.cancer_stage if isinstance(row.cancer_stage, str) else 'X'
            annotation = Annotation(True, stage, cancer_type='colorectal')
            annotation.msi = row.msi
            annotation.extra_info = row.cancer_location
        else:
            annotation = Annotation(False)
        annotations.append(annotation)
    groups = LabelEncoder().fit_transform(meta['batch'].astype(str).to_numpy())
    dataset = Dataset([''] * len(meta), annotations, groups=groups, data=data)
    dataset.meta = meta.reset_index(drop=True)
    return dataset


def load_cohort(config_folder: str, results_folder: str, regions_folder: str, paper_folder: Optional[str] = None,
                cache: bool = True) -> Dataset:
    ichor_filepath = None
    if paper_folder is not None:
        ichor_filepath = os.path.join(paper_folder, 'metadata', 'ichor_Jan25.txt')
    meta = load_sample_sheets(config_folder, ichor_filepath=ichor_filepath)

    cache_filepath = os.path.join(results_folder, 'cache', 'cohort.npz') if cache else None
    data = load_features(meta['sample_id'].tolist(), results_folder, cache_filepath=cache_filepath)
    data['Library size'] = np.sum(data['Coverage'], axis=1)

    # Library preparation protocol (1: newer protocol, aligned to ref1)
    data['Protocol'] = (meta['reference'].to_numpy() == 'ref1').astype(int)
    add_references(data, regions_folder)
    add_gene_neighbourhood(data, meta['sample_id'].to_numpy(), results_folder, regions_folder)
    return build_dataset(meta, data)


# The clinical sheet is slow to read, hence the optional cache
def load_age_sex(
        metadata_filepath: str,
        sample_ids: Sequence[str],
        cache_filepath: Optional[str] = None
) -> pd.DataFrame:
    sample_ids = list(sample_ids)
    if (cache_filepath is not None) and os.path.exists(cache_filepath):
        df = pd.read_csv(cache_filepath, index_col=0)
        if set(sample_ids) <= set(df.index):
            return df.loc[sample_ids]

    df = pd.read_excel(
        metadata_filepath,
        sheet_name='Clinical info + GCcode',
        usecols=['Emseq_GCCODE', 'AGE', 'sex']
    )
    df = df.dropna(subset=['Emseq_GCCODE'])

    # Some samples are listed under several codes separated by commas
    df = df.assign(code=df['Emseq_GCCODE'].astype(str).str.split(',')).explode('code')
    df.index = df['code'].str.strip()
    df = df[~df.index.duplicated()].reindex(sample_ids)

    age = pd.to_numeric(df['AGE'], errors='coerce')
    sex = df['sex'].map({'F': 'Female', 'M': 'Male'}).fillna('Unknown')
    out = pd.DataFrame({'age': age, 'sex': sex}, index=df.index)
    if cache_filepath is not None:
        out.to_csv(cache_filepath)
    return out


def add_references(data: Dict[str, object], regions_folder: str) -> None:
    from .core import load_metdecode_reference, load_expression_reference, metdecode_dmr_mask
    from .gene_expression.data import GeneExpressionData

    # Methylation-based deconvolution (MetDecode atlas), without the markers of the excluded cell types
    R_atlas, _, _ = load_metdecode_reference(regions_folder)
    mask = metdecode_dmr_mask(regions_folder)
    methylation = np.asarray(data['CpG Methylation (first moment) | metdecode'])
    data['CpG Methylation (deconvolution, cfDNA)'] = methylation[:, mask]
    data['CpG count (deconvolution, cfDNA)'] = np.asarray(data['CpG count | metdecode'])[:, mask]
    data['GC-content (deconvolution, cfDNA)'] = np.asarray(data['GC-content | metdecode'])[:, mask]
    data['CpG Methylation (deconvolution, reference)'] = R_atlas

    # Fragmentation-based deconvolution (gene expression atlas)
    RE, cell_types, origins = load_expression_reference(regions_folder)
    df = pd.read_csv(
        os.path.join(regions_folder, 'genebodies-no-XY.csv'),
        sep=',',
        names=['chr_id', 'start', 'end', 'gene']
    )
    XE = GeneExpressionData(
        data['Proportion of long fragments | genebodies'],
        list(df['gene']),
        n=data['Coverage | genebodies']
    )
    XE_, RE_ = XE.match(RE)
    gene_dict = {gene: i for i, gene in enumerate(df['gene'])}
    data['FragDeconv-gene-idx'] = np.asarray([gene_dict[gene] for gene in XE_.gene_names], dtype=int)
    data['FragDeconv-genes'] = np.asarray(XE_.gene_names, dtype=object)
    data['FragDeconv-X'] = XE_.X
    data['FragDeconv-N'] = XE_.n
    data['FragDeconv-R'] = RE_.X
    data['FragDeconv-Z'] = RE_.Z
    data['FragDeconv-cell-types'] = np.asarray(cell_types, dtype=object)
    data['FragDeconv-origins'] = np.asarray(origins, dtype=object)
