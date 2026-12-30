import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pysam
import pyBigWig
from scipy.signal import savgol_filter


WINDOW = 10000  # First 10 kb of each gene body
MEDIAN_WINDOW = 1000  # Running median subtracted from the WPS
SAVGOL = (21, 2)  # Window size and polynomial degree of the Savitzky-Golay filter
PERIODS = np.arange(193, 200)  # Nucleosome spacing in gene bodies (in bp)


sample = str(snakemake.wildcards.sample)
bam = str(Path(snakemake.input.bam).resolve())
sites = Path(snakemake.input.wps_sites).resolve()
threads = str(snakemake.threads)
out_tsv = Path(snakemake.output.tsv)
out_dir = out_tsv.parent.resolve()
out_dir.mkdir(parents=True, exist_ok=True)
log_path = Path(snakemake.log[0])
log_path.parent.mkdir(parents=True, exist_ok=True)


# Write the uncaught errors to the log file as well
def _log_exception(exc_type, exc, tb):
    try:
        with log_path.open('a', encoding='utf-8') as f:
            f.write(''.join(traceback.format_exception(exc_type, exc, tb)))
    except OSError as e:
        print(f'Could not write to {log_path}: {e}', file=sys.stderr)
    sys.__excepthook__(exc_type, exc, tb)


sys.excepthook = _log_exception


# Use the same chromosome names as in the BAM file
def harmonise(c: str) -> Optional[str]:
    if c in header_contigs:
        return c
    if ('chr' + c) in header_contigs:
        return 'chr' + c
    if c.startswith('chr') and c[3:] in header_contigs:
        return c[3:]
    return None


# Load the gene bodies
with pysam.AlignmentFile(bam) as f:
    header_contigs = set(f.references)
regions = pd.read_csv(
    sites,
    sep='\t',
    header=None,
    usecols=[0, 1, 2, 3],
    names=['chrom', 'start', 'end', 'gene'],
    dtype={'chrom': str}
)
regions['chrom'] = regions['chrom'].map(harmonise)
n_missing = int(regions['chrom'].isna().sum())
regions = regions.dropna(subset=['chrom'])
if len(regions) == 0:
    raise RuntimeError(f'No WPS site contig matches the BAM header of {bam}')

# FinaleToolkit centres its windows on the middle of the regions, so the regions must have the size of a window
regions['end'] = regions['start'] + WINDOW
regions = regions.sort_values(['chrom', 'start'], kind='stable').reset_index(drop=True)
bed = out_dir / 'wps_sites.bed'
regions[['chrom', 'start', 'end', 'gene']].to_csv(bed, sep='\t', header=False, index=False)

# Compute the WPS with FinaleToolkit
raw_bw = out_dir / 'wps.raw.bw'
command = [
    'finaletoolkit', 'wps',
    bam,
    str(bed),
    '--interval-size', str(WINDOW),
    '--window-size', '120',
    '--min-length', '120',
    '--max-length', '180',
    '--threads', threads,
    '--output', str(raw_bw),
    '--verbose'
]
started_at = datetime.now(timezone.utc).isoformat()
start = time.perf_counter()
with log_path.open('w', encoding='utf-8') as log:
    log.write(f'[wps] {n_missing} sites dropped (contig not in BAM header)\n')
    log.write(f'[wps] Running: {" ".join(command)}\n')
    log.flush()
    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)

# Fourier basis at the periods of interest
t = np.arange(WINDOW)
basis = np.exp(-2j * np.pi * np.outer(t, 1.0 / PERIODS))

# Cosine taper on 10% of each end (as in the R function spec.pgram)
m = WINDOW // 10
taper = np.ones(WINDOW)
taper[:m] = 0.5 * (1 - np.cos(np.pi * (np.arange(m) + 0.5) / m))
taper[-m:] = taper[:m][::-1]

# Mean intensity of the periodogram of each gene
intensities = []
coverage = []
with pyBigWig.open(str(raw_bw)) as bw:
    chroms = bw.chroms()
    for chrom, s, e in zip(regions['chrom'], regions['start'], regions['end']):
        e = min(e, chroms.get(chrom, 0))
        if e - s < WINDOW:
            intensities.append(np.nan)
            coverage.append(0.0)
            continue

        x = np.asarray(bw.values(chrom, s, e), dtype=float)
        covered = np.isfinite(x)
        coverage.append(np.mean(covered))
        if np.mean(covered) < 0.9:
            intensities.append(np.nan)
            continue

        # Subtract the running median and smooth
        x = np.where(covered, x, 0.0)
        x = x - pd.Series(x).rolling(MEDIAN_WINDOW + 1, center=True, min_periods=1).median().to_numpy()
        x = savgol_filter(x, *SAVGOL)

        # Compute the periodogram
        x = (x - np.mean(x)) * taper
        intensities.append(float(np.mean(np.abs(x @ basis) ** 2) / WINDOW))

n_valid = int(np.sum(np.isfinite(intensities)))
if n_valid == 0:
    raise RuntimeError(f'WPS bigWig {raw_bw} has no covered window')

results = pd.DataFrame({
    'chrom': regions['chrom'],
    'start': regions['start'],
    'end': regions['end'],
    'gene': regions['gene'],
    'covered_fraction': coverage,
    'intensity_193_199': intensities
})
results.to_csv(out_tsv, sep='\t', index=False)
raw_bw.unlink()

summary = {
    'sample': sample,
    'started_at': started_at,
    'duration_seconds': time.perf_counter() - start,
    'command': command,
    'n_sites': len(regions),
    'n_valid': n_valid,
    'n_dropped_contig': n_missing,
}
(out_dir / 'wps.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
