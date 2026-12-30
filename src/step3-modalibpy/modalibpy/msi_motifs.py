import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

from .msi import MIN_PON_FRAGMENTS, PRIOR_STRENGTH, PanelOfNormals


COMPLEMENT = str.maketrans('ACGT', 'TGCA')

# Lengths of the A/T repeats (lower bound, upper bound, label)
LENGTH_CLASSES = [
    (0, 13, '< 14 bp'),
    (14, 16, '14-16 bp'),
    (17, 19, '17-19 bp'),
    (20, 22, '20-22 bp'),
    (23, 99, '> 22 bp')
]


def _phases(motif: str) -> List[str]:
    return [motif[i:] + motif[:i] for i in range(len(motif))]


def _reverse_complement(motif: str) -> str:
    return motif.translate(COMPLEMENT)[::-1]


# Motif and its reverse complement, e.g. "AC/GT"
def motif_label(motif: str) -> str:
    return f'{motif}/{min(_phases(_reverse_complement(motif)))}'


# Two bits per base, the last base in the lowest bits
def _decode_motif(code: int, period: int) -> str:
    motif = ''
    for i in range(period):
        shift = 2 * (period - 1 - i)
        motif += 'ACGT'[(code >> shift) & 3]
    return motif


# Motifs on either strand and in any phase are merged (e.g. AC, CA, GT and TG). Returns the names of the merged motifs,
# and the index of the name of each motif code (lowest 15 bits of the keys of the MSI counts)
def _canonical_motifs(max_period: int = 6) -> Tuple[List[str], np.ndarray]:
    names: Dict[str, int] = {}
    lookup = np.full(1 << 15, -1, dtype=np.int64)
    for period in range(1, max_period + 1):
        for code in range(4 ** period):
            motif = _decode_motif(code, period)
            name = min(_phases(motif) + _phases(_reverse_complement(motif)))
            if name not in names:
                names[name] = len(names)
            lookup[(period << 12) | code] = names[name]
    return list(names), lookup


# False for the repeats of a shorter motif (e.g. AAA)
def _is_primitive(motif: str) -> bool:
    for k in range(1, len(motif)):
        if (len(motif) % k == 0) and (motif == motif[:k] * (len(motif) // k)):
            return False
    return True


# Observed (d3) and expected (e3) numbers of fragments with a deletion of at least 3 repeat units, out of n fragments,
# for each motif and reference length. The counts of a control are removed from the panel of normals (leave-one-out)
def _count_sample_deletions(filepath: str, pon: PanelOfNormals, in_pon: bool, lookup: np.ndarray) -> pd.DataFrame:
    with np.load(filepath) as z:
        key = z['key']
        n = z['n'].astype(float)
        d3 = z['d3'].astype(float)

    # Keep only the loci of the panel of normals
    idx = np.clip(np.searchsorted(pon.key, key), 0, len(pon.key) - 1)
    known = (pon.key[idx] == key)
    key = key[known]
    n = n[known]
    d3 = d3[known]
    idx = idx[known]

    # Expected number of deletions
    pon_n = pon.N[idx].astype(float)
    pon_d3 = pon.D3[idx].astype(float)
    if in_pon:
        pon_n = pon_n - n
        pon_d3 = pon_d3 - d3
    e3 = n * (pon_d3 + PRIOR_STRENGTH * pon.prior3[idx]) / (pon_n + PRIOR_STRENGTH)

    # Sum over the loci with same motif and same reference length
    covered = (pon_n >= MIN_PON_FRAGMENTS)
    motif_idx = lookup[key[covered] & 0x7fff]
    ref = np.minimum(pon.ref[idx[covered]], 99)
    strata, inverse = np.unique(motif_idx * 100 + ref, return_inverse=True)
    return pd.DataFrame({
        'motif_idx': strata // 100,
        'ref': strata % 100,
        'n': np.bincount(inverse, weights=n[covered]),
        'd3': np.bincount(inverse, weights=d3[covered]),
        'e3': np.bincount(inverse, weights=e3[covered])
    })


def count_motif_deletions(sample_ids: Sequence[str], is_control: np.ndarray, results_folder: str,
                          cache_filepath: Optional[str] = None) -> pd.DataFrame:
    from .external import _MSICounts

    sample_ids = list(sample_ids)
    is_control = np.asarray(is_control, dtype=bool)

    # The cache is only valid for the same samples and the same panel of normals
    if (cache_filepath is not None) and os.path.exists(cache_filepath):
        cached = pd.read_csv(cache_filepath, keep_default_na=False)
        used = cached.drop_duplicates('sample_id')
        if list(used['sample_id']) == sample_ids:
            if np.array_equal(used['in_pon'].to_numpy(dtype=bool), is_control):
                return cached

    # Panel of normals
    filepaths = [os.path.join(results_folder, 'features', sample_id, 'msi.npz') for sample_id in sample_ids]
    pon = PanelOfNormals()
    pon.fit([_MSICounts(filepath) for filepath, control in zip(filepaths, is_control) if control])

    # Count deletions
    names, lookup = _canonical_motifs()
    tables = []
    for sample_id, filepath, control in zip(sample_ids, filepaths, is_control):
        table = _count_sample_deletions(filepath, pon, control, lookup)
        table.insert(0, 'sample_id', sample_id)
        table.insert(1, 'in_pon', control)
        table.insert(2, 'motif', np.asarray(names)[table.pop('motif_idx')])
        tables.append(table)
    counts = pd.concat(tables, ignore_index=True)

    # Discard the repeats of a shorter motif
    is_primitive = {name: _is_primitive(name) for name in names}
    counts = counts[counts['motif'].map(is_primitive)].reset_index(drop=True)

    if cache_filepath is not None:
        counts.to_csv(cache_filepath, index=False)
    return counts


# Excess of deletions (%) over the expected number, samples x values of the column "by" (motif or ref)
def excess_deletions(counts: pd.DataFrame, by: str) -> pd.DataFrame:
    total = counts.groupby(['sample_id', by])[['d3', 'e3']].sum()
    excess = 100 * (total['d3'] / total['e3'] - 1)
    return excess.unstack()


# Excess of deletions (%) by motif, with the A/T repeats divided by length. Only the strata of "others", or else
# those with enough expected deletions in the median sample, are kept
def excess_by_stratum(counts: pd.DataFrame, others: Optional[Sequence[str]] = None,
                      min_expected: float = 10.) -> pd.DataFrame:
    labels = {motif: motif_label(motif) for motif in counts['motif'].unique()}
    stratum = counts['motif'].map(labels)
    for low, high, label in LENGTH_CLASSES:
        mask = (counts['motif'] == 'A') & counts['ref'].between(low, high)
        stratum = stratum.mask(mask, f'A/T, {label}')
    counts = counts.assign(stratum=stratum)
    excess = excess_deletions(counts, 'stratum')
    if others is not None:
        return excess.reindex(columns=list(others))

    expected = counts.groupby(['sample_id', 'stratum'])['e3'].sum().unstack(fill_value=0).median()
    columns = []
    for low, high, label in LENGTH_CLASSES:
        if expected.get(f'A/T, {label}', 0) >= min_expected:
            columns.append(f'A/T, {label}')
    for name in expected.sort_values(ascending=False).index:
        if (expected[name] >= min_expected) and (not name.startswith('A/T, ')):
            columns.append(name)
    return excess[columns]


# Comparison of the MSI-H and MSS cancers, for the motifs with enough expected deletions in the median cancer
def motif_table(counts: pd.DataFrame, groups: Dict[str, Sequence[str]], min_expected: float = 10.,
                n_bootstrap: int = 4000, random_state: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    def bootstrap_means(values: np.ndarray) -> np.ndarray:
        idx = rng.integers(0, len(values), (n_bootstrap, len(values)))
        return np.mean(values[idx], axis=1)

    cancers = list(groups['MSI-H']) + list(groups['MSS'])
    excess = excess_deletions(counts, 'motif')
    rows = []
    for motif, motif_counts in counts.groupby('motif'):
        total = motif_counts.groupby('sample_id')[['n', 'e3']].sum().reindex(cancers)
        if total['e3'].median() < min_expected:
            continue

        msi_h = excess[motif].reindex(list(groups['MSI-H'])).to_numpy()
        mss = excess[motif].reindex(list(groups['MSS'])).to_numpy()
        controls = excess[motif].reindex(list(groups['Control'])).to_numpy()

        # Bootstrap confidence interval of the difference
        msi_h_means = bootstrap_means(msi_h)
        mss_means = bootstrap_means(mss)
        ci_low, ci_high = np.quantile(msi_h_means - mss_means, [0.025, 0.975])

        test = mannwhitneyu(msi_h, mss)
        rows.append({
            'motif': motif,
            'label': motif_label(motif),
            'median_fragments': total['n'].median(),
            'excess_MSI_H': np.mean(msi_h),
            'excess_MSS': np.mean(mss),
            'excess_controls': np.nanmean(controls),
            'difference': np.mean(msi_h) - np.mean(mss),
            'ci_low': ci_low,
            'ci_high': ci_high,
            'auroc': test.statistic / len(msi_h) / len(mss),
            'p': test.pvalue
        })
    table = pd.DataFrame(rows)
    table['p_adjusted'] = false_discovery_control(table['p'])
    return table.sort_values('difference', ascending=False)
