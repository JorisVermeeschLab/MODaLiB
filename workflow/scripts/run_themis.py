import itertools
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pysam


# The code of THEMIS [Bie et al., Nat. Commun. 2023] for the extraction of the features was not published.
# The features are computed as described in the Methods of the paper, on its genomic windows (regions/themis).

BASES = np.full(256, -1)
BASES[[ord(c) for c in 'ACGT']] = range(4)
KMERS = [''.join(bases) for bases in itertools.product('ACGT', repeat=4)]
DROP = 0x4 | 0x8 | 0x100 | 0x200 | 0x400 | 0x800  # Same as in bwameth_to_bismark.py
MIN_MAPQ = 20


# Methylation calls of a fragment, where the overlap between the two mates is counted once
def fragment_calls(forward: pysam.AlignedSegment, reverse: pysam.AlignedSegment, ref: np.ndarray) -> bytes:
    from bwameth_to_bismark import methylation_call

    top = (forward.get_tag('YD') == 'f')
    calls = b''
    for read in (forward, reverse):
        seq = read.query_sequence.encode('ascii')
        xm, left, right = methylation_call(seq, read.cigartuples, ref, read.reference_start, top)
        if (read is reverse) and (forward.reference_end > read.reference_start):
            left = len(xm)
            for q, p in enumerate(read.get_reference_positions(full_length=True)):
                if (p is not None) and (p >= forward.reference_end):
                    left = q
                    break
        calls += xm[left:len(xm) - right]
    return calls


def process_chromosome(
        bam: str,
        reference: str,
        chrom: str,
        bins: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    # Load the reference sequence, padded with 2 N on both sides
    with pysam.FastaFile(reference) as fasta:
        ref = np.frombuffer(b'NN' + fasta.fetch(chrom).upper().encode('ascii') + b'NN', dtype=np.uint8)

    # The bins are sorted and do not overlap
    starts = bins['start'].to_numpy()
    ends = bins['end'].to_numpy()

    # Columns: short, long, CAFF, fragments used for the MFR, fully methylated fragments
    counts = np.zeros((len(bins), 5), dtype=np.int64)
    motifs = np.zeros(256, dtype=np.int64)

    mates = {}
    with pysam.AlignmentFile(bam) as f:
        for read in f.fetch(chrom):
            if (read.flag & DROP) or (not read.is_proper_pair) or (read.mapping_quality < MIN_MAPQ):
                continue

            # Find the other mate
            mate = mates.pop(read.query_name, None)
            if mate is None:
                mates[read.query_name] = read
                continue
            if read.is_reverse == mate.is_reverse:
                continue
            if read.is_reverse:
                forward, reverse = mate, read
            else:
                forward, reverse = read, mate
            start = forward.reference_start
            end = reverse.reference_end
            length = end - start

            # 5' end motif of the Crick strand (reverse complement of the last 4 bases)
            if 4 <= length < 171:
                kmer = BASES[ref[end - 2:end + 2]]
                if np.min(kmer) >= 0:
                    motifs[np.dot(3 - kmer[::-1], (64, 16, 4, 1))] += 1

            # Find the bin containing the middle of the fragment
            middle = (start + end) // 2
            i = np.searchsorted(starts, middle, side='right') - 1
            if (i < 0) or (middle >= ends[i]):
                continue
            counts[i, 0] += (100 <= length <= 166)
            counts[i, 1] += (169 <= length <= 240)
            counts[i, 2] += (length < 151) or (length > 220)

            # Fully methylated fragments, among those with at least 3 CpGs and a conversion rate above 95%
            if (80 <= length <= 250) and forward.has_tag('YD'):
                calls = fragment_calls(forward, reverse, ref)
                methylated = calls.count(b'Z')
                unmethylated = calls.count(b'z')
                converted = calls.count(b'h') + calls.count(b'x')
                total = converted + calls.count(b'H') + calls.count(b'X')
                if (methylated + unmethylated >= 3) and (converted > 0.95 * total):
                    counts[i, 3] += 1
                    counts[i, 4] += (unmethylated == 0)

    # GC content of the bins
    gc = []
    for start, end in zip(starts, ends):
        n = np.bincount(BASES[ref[start + 2:end + 2]] + 1, minlength=5)
        gc.append((n[2] + n[3]) / max(np.sum(n[1:]), 1))
    return counts, np.asarray(gc), motifs


# LOESS correction of DELFI
def gc_correct(windows: dict) -> pd.DataFrame:
    from finaletoolkit.frag import delfi_gc_correct
    return delfi_gc_correct(pd.DataFrame(windows))


def extract_features(bam: str, reference: str, bins: pd.DataFrame, threads: int = 1) -> dict:

    # Process the chromosomes in parallel
    groups = list(bins.groupby('chrom', sort=False))
    with ProcessPoolExecutor(threads) as pool:
        futures = []
        for chrom, group in groups:
            futures.append(pool.submit(process_chromosome, bam, reference, chrom, group))
        results = [future.result() for future in futures]
    bins = pd.concat([group for _, group in groups])
    counts = np.concatenate([result[0] for result in results])
    gc = np.concatenate([result[1] for result in results])
    motifs = np.sum([result[2] for result in results], axis=0)
    short, long, caff, n_mfr, n_methylated = counts.T.astype(float)

    # FSI: ratio of short to long fragments per 100 kb bin, averaged per 5 Mb window
    w5 = bins['window_5mb'].to_numpy()
    mask = (w5 >= 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        fsi = gc_correct({
            'short': short[mask],
            'long': long[mask],
            'num_frags': short[mask] + long[mask],
            'ratio': short[mask] / long[mask],
            'gc': gc[mask]
        })
    fsi = fsi['ratio_corrected'].groupby(w5[mask]).mean()

    # CAFF (the GC correction requires four columns, but only num_frags is used)
    caff_corrected = gc_correct({
        'short': caff,
        'long': caff,
        'num_frags': caff,
        'ratio': caff,
        'gc': gc
    })
    caff_corrected = caff_corrected['num_frags_corrected']

    # MFR: proportion of fully methylated fragments per 1 Mb window
    w1 = bins['window_1mb'].to_numpy()
    mask = (w1 >= 0)
    mfr = pd.DataFrame({'n': n_mfr[mask], 'k': n_methylated[mask]}).groupby(w1[mask]).sum()
    mfr = mfr['k'] / mfr['n'].where(mfr['n'] > 0)

    return {
        'MFR': mfr.reindex(range(np.max(w1) + 1)).to_numpy(),
        'FSI': fsi.reindex(range(np.max(w5) + 1)).to_numpy(),
        'FEM': motifs / max(np.sum(motifs), 1),
        'FEM motifs': np.asarray(KMERS),
        'CAFF raw': caff,
        'CAFF': caff_corrected.to_numpy(),
        'CAFF arms': bins['arm'].to_numpy(dtype=str),
        'n_fragments': np.sum(motifs),
        'counts': counts,
        'gc': gc
    }


def main() -> None:
    sys.path.insert(0, str(snakemake.params.scripts_folder))  # For bwameth_to_bismark.py
    out = Path(snakemake.output.npz)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_bam = out.parent / 'tmp.bam'
    tmp_npz = out.parent / 'tmp.npz'
    bins = pd.read_csv(snakemake.input.bins, sep='\t').sort_values(['chrom', 'start'])
    try:

        # Downsample the original BAM file (THEMIS has its own GC correction)
        stats = subprocess.run(
            ['samtools', 'idxstats', snakemake.input.bam],
            check=True,
            capture_output=True,
            text=True
        ).stdout
        n_reads = sum(int(line.split('\t')[2]) for line in stats.splitlines())
        fraction = 2 * snakemake.params.n_fragments / n_reads
        command = ['samtools', 'view', '-@', str(snakemake.threads), '-b']
        if fraction < 1:
            command += ['-s', f'{snakemake.params.seed + fraction:.6f}']
        command += ['-o', str(tmp_bam), snakemake.input.bam]
        subprocess.run(command, check=True)
        pysam.index(str(tmp_bam))

        features = extract_features(str(tmp_bam), str(snakemake.input.reference), bins, threads=snakemake.threads)
        if np.sum(features['counts']) == 0:
            raise RuntimeError('No fragment found: check the chromosome names and the mapping quality of the BAM')
        np.savez_compressed(tmp_npz, **features)
        tmp_npz.replace(out)
    finally:
        for path in (tmp_bam, Path(f'{tmp_bam}.bai'), tmp_npz):
            path.unlink(missing_ok=True)


if 'snakemake' in globals():
    log_path = Path(snakemake.log[0])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        main()
        log_path.write_text('Done\n')
    except BaseException as e:
        detail = getattr(e, 'stderr', None) or ''
        log_path.write_text(traceback.format_exc() + str(detail))
        raise
