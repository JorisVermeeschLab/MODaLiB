import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


# 100 kb bins of THEMIS [Bie et al., Nat. Commun. 2023], converted to hg38 (requires CrossMap)

BIN = 100000
HERE = os.path.dirname(os.path.abspath(__file__))
folder = sys.argv[1]
chromosomes = [f'chr{i}' for i in range(1, 23)]


# Load the hg19 annotations
gaps = pd.read_csv(os.path.join(folder, 'gap.txt.gz'), sep='\t', header=None, usecols=[1, 2, 3]).to_numpy()
blacklist = pd.read_csv(
    os.path.join(folder, 'wgEncodeDukeMapabilityRegionsExcludable.bed.gz'),
    sep='\t',
    header=None,
    usecols=[0, 1, 2]
).to_numpy()
bands = pd.read_csv(
    os.path.join(folder, 'cytoBand.txt.gz'),
    sep='\t',
    header=None,
    names=['chrom', 'start', 'end', 'band', 'stain']
)
compartments = pd.read_csv(os.path.join(folder, 'hic_compartments_100kb_ebv_2014.txt'), sep=r'\s+')
compartments = set(zip(compartments['chr'], compartments['start']))

# Cut the hg19 autosomes into bins, without the gaps and the blacklisted regions
rows = []
for c in chromosomes:
    b = bands[bands['chrom'] == c]
    excluded = np.zeros(np.max(b['end']) // BIN, dtype=bool)  # The last bin is incomplete, and ignored
    for chrom, start, end in np.concatenate([gaps, blacklist]):
        if chrom == c:
            excluded[start // BIN:(end - 1) // BIN + 1] = True
    centromere = np.max(b[b['band'].str.startswith('p')]['end'])
    for i in np.flatnonzero(~excluded):
        arm = 'p' if (i + 0.5) * BIN < centromere else 'q'
        rows.append((c, i * BIN, (i + 1) * BIN, c[3:] + arm))
bins = pd.DataFrame(rows, columns=['chrom', 'start', 'end', 'arm'])

# Remove the short arms of the acrocentric chromosomes (39 arms remain, as in the paper)
bins = bins[~bins['arm'].isin(['13p', '14p', '15p', '21p', '22p'])].reset_index(drop=True)


# Index of the window containing each bin (-1 if none)
def window_of(filename: str) -> np.ndarray:
    windows = pd.read_csv(os.path.join(HERE, filename), header=None, names=['chrom', 'start', 'end'])
    out = np.full(len(bins), -1)
    for k, (chrom, start, end) in enumerate(zip(windows['chrom'], windows['start'], windows['end'])):
        mask = (bins['chrom'] == f'chr{chrom}')
        mask &= (bins['start'] >= start)
        mask &= (bins['end'] <= end + 1)
        out[mask] = k
    return out


# 1 Mb windows for the MFR, and 5 Mb windows for the FSI (A/B compartments only, as in DELFI)
bins['window_1mb'] = window_of('themis-mfr-regions.csv')
in_compartments = [key in compartments for key in zip(bins['chrom'], bins['start'])]
bins['window_5mb'] = np.where(in_compartments, window_of('themis-fsi-regions-paper.csv'), -1)

# Convert the bins to hg38 (at least 95% of each bin must be mapped)
with tempfile.TemporaryDirectory() as tmp:
    src = os.path.join(tmp, 'hg19.bed')
    dst = os.path.join(tmp, 'hg38.bed')
    chain = os.path.join(folder, 'hg19ToHg38.over.chain.gz')
    named_bins = bins.assign(name=np.arange(len(bins)))
    named_bins[['chrom', 'start', 'end', 'name']].to_csv(src, sep='\t', header=False, index=False)
    subprocess.run(['CrossMap', 'region', '--chromid', 'l', '-r', '0.95', chain, src, dst], check=True)
    lifted = pd.read_csv(dst, sep='\t', header=None, usecols=[0, 1, 2, 3], names=['chrom', 'start', 'end', 'name'])
lifted = lifted.set_index('name')
lifted = lifted[~lifted.index.duplicated(keep=False)]
bins = bins.rename(columns={'start': 'hg19_start', 'end': 'hg19_end'})
bins = bins.join(lifted.add_suffix('_hg38'), how='inner')
bins = bins.rename(columns={'start_hg38': 'start', 'end_hg38': 'end'})

# Only keep the bins with the same chromosome and about the same length in hg38
length = bins['end'] - bins['start']
bins = bins[(bins['chrom'] == bins['chrom_hg38']) & (length > 0.95 * BIN) & (length < 1.05 * BIN)]
bins = bins[['chrom', 'start', 'end', 'arm', 'window_1mb', 'window_5mb', 'hg19_start', 'hg19_end']]
bins = bins.astype({'start': int, 'end': int}).sort_values(['chrom', 'start'])

# Remove the bins that overlap with the previous one
overlaps = (bins['chrom'] == bins['chrom'].shift()) & (bins['start'] < bins['end'].shift())
bins = bins[~overlaps]

bins.to_csv(os.path.join(HERE, 'themis-bins-hg38.tsv'), sep='\t', index=False)
n_windows_1mb = bins['window_1mb'][bins['window_1mb'] >= 0].nunique()
n_windows_5mb = bins['window_5mb'][bins['window_5mb'] >= 0].nunique()
print(f'{len(rows)} bins in hg19, {len(bins)} in hg38; {bins["arm"].nunique()} arms, '
      f'{n_windows_1mb} 1 Mb windows, {n_windows_5mb} 5 Mb windows')
