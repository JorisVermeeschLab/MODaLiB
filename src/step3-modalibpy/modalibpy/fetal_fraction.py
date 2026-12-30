import os
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2


CHR_X, CHR_Y = 23, 24

# First and last positions (hg38) outside the pseudoautosomal regions
PAR = {CHR_X: (2781479, 155701382), CHR_Y: (2781479, 56887902)}

# Above the background in women (about 2% at most)
MIN_MALE_FF = 0.025


# Number of fragments on the microsatellite loci: autosomes, chrX and each locus of chrY (samples x loci)
def sex_chromosome_counts(sample_ids: Sequence[str], results_folder: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    autosomes, x, y_keys, y_counts = [], [], [], []
    for sample_id in sample_ids:
        with np.load(os.path.join(results_folder, 'features', sample_id, 'msi.npz')) as z:
            key = z['key']
            n = z['n']
        chrom = key >> 47
        start = (key >> 15) & 0xffffffff
        on_x = (chrom == CHR_X) & (start >= PAR[CHR_X][0]) & (start <= PAR[CHR_X][1])
        on_y = (chrom == CHR_Y) & (start >= PAR[CHR_Y][0]) & (start <= PAR[CHR_Y][1])
        autosomes.append(np.sum(n[chrom < CHR_X]))
        x.append(np.sum(n[on_x]))
        y_keys.append(key[on_y])
        y_counts.append(n[on_y])

    # Loci are not the same in all samples
    loci = np.unique(np.concatenate(y_keys))
    Y = np.zeros((len(y_keys), len(loci)))
    for i in range(len(y_keys)):
        Y[i, np.searchsorted(loci, y_keys[i])] = y_counts[i]
    return np.asarray(autosomes, dtype=float), np.asarray(x, dtype=float), Y


# Loci seen in at least half of the men, almost absent in women, and without excessive coverage (repeated sequences)
def _male_loci(Y: np.ndarray, autosomes: np.ndarray, men: np.ndarray, women: np.ndarray) -> np.ndarray:
    rate_men = np.sum(Y[men], axis=0) / np.sum(autosomes[men])
    rate_women = np.sum(Y[women], axis=0) / np.sum(autosomes[women])
    seen = np.mean(Y[men] > 0, axis=0) >= 0.5
    return seen & (rate_women <= 0.02 * rate_men) & (rate_men < 5 * np.median(rate_men[seen]))


# Selected loci, and chrY signal expected for fetal fractions of 0 (women) and 1 (men)
def _calibrate(
        Y: np.ndarray,
        autosomes: np.ndarray,
        men: np.ndarray,
        women: np.ndarray
) -> Tuple[np.ndarray, float, float]:
    loci = _male_loci(Y, autosomes, men, women)
    y = np.sum(Y[:, loci], axis=1) / autosomes
    return loci, np.mean(y[women]), np.median(y[men])


# FF_Y = (y - y_women) / (y_men - y_women) and FF_X = (x_women - x) / (x_women - x_men),
# where x and y are the chrX and chrY signals, calibrated on non-pregnant adults
def estimate_fetal_fraction(
        sample_ids: Sequence[str],
        pregnant: np.ndarray,
        calibration: np.ndarray,
        results_folder: str,
        random_state: int = 0
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    pregnant = np.asarray(pregnant, dtype=bool)
    calibration = np.asarray(calibration, dtype=bool)
    autosomes, x, Y = sex_chromosome_counts(sample_ids, results_folder)
    x = x / autosomes

    # Infer the sex of the adults from chrX, because the annotated sex is not always reliable
    cut = (np.quantile(x[calibration], 0.05) + np.quantile(x[calibration], 0.95)) / 2
    men = calibration & (x < cut)
    women = calibration & (x >= cut)
    x_men = np.median(x[men])
    x_women = np.median(x[women])

    loci, low, high = _calibrate(Y, autosomes, men, women)
    counts = np.sum(Y[:, loci], axis=1)[pregnant]

    # 95% Poisson interval of the counts
    counts_low = chi2.ppf(0.025, 2 * np.maximum(counts, 1)) / 2 * (counts > 0)
    counts_high = chi2.ppf(0.975, 2 * (counts + 1)) / 2

    n_total = autosomes[pregnant]
    table = pd.DataFrame({
        'sample_id': np.asarray(sample_ids)[pregnant],
        'chrY fragments': counts.astype(int),
        'FF_Y': (counts / n_total - low) / (high - low),
        'FF_Y_low': (counts_low / n_total - low) / (high - low),
        'FF_Y_high': (counts_high / n_total - low) / (high - low),
        'FF_X': (x_women - x[pregnant]) / (x_women - x_men),
    })
    table['fetal_sex'] = np.where(table['FF_Y'] > MIN_MALE_FF, 'male', 'female')

    # Signal of the adults with loci selected on the other half of the adults
    half = np.random.default_rng(random_state).random(len(x)) < 0.5
    background = np.full(len(x), np.nan)
    for in_fit in (half, ~half):
        held_out = calibration & ~in_fit
        fold_loci, fold_low, fold_high = _calibrate(Y, autosomes, men & in_fit, women & in_fit)
        signal = np.sum(Y[:, fold_loci], axis=1) / autosomes
        background[held_out] = ((signal - fold_low) / (fold_high - fold_low))[held_out]
    return table, {'n_loci': int(np.sum(loci)), 'women': background[women], 'men': background[men]}
