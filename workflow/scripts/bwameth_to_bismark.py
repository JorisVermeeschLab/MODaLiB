import argparse
import sys
from typing import List, Tuple

import numpy as np
import pysam


# bwa-meth writes the converted strand in the YD tag (f: top, r: bottom), but no methylation calls.
# Tools made for Bismark (e.g. UMaC) read the tags XM (methylation calls), XR (read conversion) and XG (genome conversion).

A, C, G, T, N = (ord(b) for b in 'ACGTN')
M_OPS = (0, 7, 8)  # M, =, X
LOWER = {'z': ord('z'), 'x': ord('x'), 'h': ord('h'), 'u': ord('u')}
DOT = ord('.')

# Unmapped read or mate, secondary, QC fail, duplicate, supplementary
DROP = 0x4 | 0x8 | 0x100 | 0x200 | 0x400 | 0x800


# Context of each cytosine: z (CpG), x (CHG), h (CHH) or u (unknown)
# The reference is padded with 2 N on both sides. On the bottom strand, the context is read leftwards.
def contexts(ref: np.ndarray, r_idx: np.ndarray, top: bool) -> np.ndarray:
    partner = G if top else C
    step = 1 if top else -1
    n1 = ref[r_idx + step]
    n2 = ref[r_idx + 2 * step]
    out = np.full(len(r_idx), LOWER['h'], dtype=np.uint8)
    out[n2 == N] = LOWER['u']
    out[n2 == partner] = LOWER['x']
    out[n1 == N] = LOWER['u']
    out[n1 == partner] = LOWER['z']
    return out


# Methylation calls of a read (upper case: methylated, lower case: unmethylated, dot: other positions),
# and number of soft-clipped bases on the left and on the right
def methylation_call(
        seq: bytes,
        cigartuples: List[Tuple[int, int]],
        ref: np.ndarray,
        ref_start: int,
        top: bool
) -> Tuple[bytes, int, int]:

    # Positions of the aligned bases in the read and in the reference
    q = 0
    r = ref_start + 2
    q_blocks = []
    r_blocks = []
    for op, length in cigartuples:
        if op in M_OPS:
            q_blocks.append(np.arange(q, q + length))
            r_blocks.append(np.arange(r, r + length))
            q += length
            r += length
        elif op in (1, 4):  # I, S
            q += length
        elif op in (2, 3):  # D, N
            r += length

    # Call the methylation of the cytosines
    s = np.frombuffer(seq, dtype=np.uint8)
    xm = np.full(len(s), DOT, dtype=np.uint8)
    if q_blocks:
        q_idx = np.concatenate(q_blocks)
        r_idx = np.concatenate(r_blocks)
        target = C if top else G
        converted = T if top else A
        keep = (ref[r_idx] == target)
        q_idx = q_idx[keep]
        r_idx = r_idx[keep]
        bases = s[q_idx]
        meth = (bases == target)
        unmeth = (bases == converted)
        ctx = contexts(ref, r_idx, top)
        xm[q_idx[unmeth]] = ctx[unmeth]
        xm[q_idx[meth]] = ctx[meth] - 32  # Upper case

    # Soft clips
    left = 0
    right = 0
    if cigartuples and cigartuples[0][0] == 4:
        left = cigartuples[0][1]
    if len(cigartuples) > 1 and cigartuples[-1][0] == 4:
        right = cigartuples[-1][1]
    return xm.tobytes(), left, right


def trimmed_cigar(cigartuples: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    return [(op, length) for op, length in cigartuples if op not in (4, 5)]


def is_kept(read: pysam.AlignedSegment, min_mapq: int) -> bool:
    if read.flag & DROP:
        return False
    if not read.is_paired or not read.is_proper_pair:
        return False
    return read.mapping_quality >= min_mapq


def convert_read(read: pysam.AlignedSegment, ref: np.ndarray) -> None:
    top = (read.get_tag('YD') == 'f')
    cigar = read.cigartuples
    seq = read.query_sequence
    xm, left, right = methylation_call(seq.encode('ascii'), cigar, ref, read.reference_start, top)

    # Remove the clipped bases, since Bismark makes end-to-end alignments
    if left or right or any(op == 5 for op, _ in cigar):
        qual = read.query_qualities
        end = len(xm) - right
        read.cigartuples = trimmed_cigar(cigar)
        read.query_sequence = seq[left:end]
        if qual is not None:
            read.query_qualities = qual[left:end]
        xm = xm[left:end]

    # XM comes first, because some tools locate it by column
    tags = [
        ('XM', xm.decode('ascii'), 'Z'),
        ('XR', 'CT' if read.is_read1 else 'GA', 'Z'),
        ('XG', 'CT' if top else 'GA', 'Z')
    ]
    for tag in read.get_tags(with_value_type=True):
        if tag[0] not in ('XM', 'XR', 'XG'):
            tags.append(tag)
    read.set_tags(tags)


def main() -> None:
    parser = argparse.ArgumentParser(description='Add the tags of Bismark to a bwa-meth BAM file')
    parser.add_argument('--bam', required=True, help='Coordinate-sorted bwa-meth BAM')
    parser.add_argument('--reference', required=True, help='Reference FASTA used by bwa-meth (indexed)')
    parser.add_argument('--out', required=True, help='Output BAM (coordinate-sorted, Bismark-style tags)')
    parser.add_argument('--min-mapq', type=int, default=10)
    args = parser.parse_args()

    fasta = pysam.FastaFile(args.reference)
    n_in = 0
    n_out = 0
    n_no_yd = 0
    with pysam.AlignmentFile(args.bam) as bam:
        header = bam.header.to_dict()
        header.setdefault('PG', []).append({
            'ID': 'bwameth_to_bismark',
            'PN': 'bwameth_to_bismark',
            'CL': ' '.join(sys.argv)
        })
        with pysam.AlignmentFile(args.out, 'wb', header=header) as out:
            contig = None
            ref = None
            for read in bam.fetch(until_eof=True):
                n_in += 1
                if not is_kept(read, args.min_mapq):
                    continue
                if not read.has_tag('YD'):
                    n_no_yd += 1
                    continue

                # Load the reference sequence of the next chromosome
                if read.reference_name != contig:
                    contig = read.reference_name
                    seq = fasta.fetch(contig).upper().encode('ascii')
                    ref = np.frombuffer(b'NN' + seq + b'NN', dtype=np.uint8)

                convert_read(read, ref)
                out.write(read)
                n_out += 1

    print(f'records in: {n_in}, written: {n_out}, skipped without YD tag: {n_no_yd}', file=sys.stderr)
    if n_out == 0:
        raise RuntimeError('No alignment written: is this a bwa-meth BAM (YD tag)?')


if __name__ == '__main__':
    main()
