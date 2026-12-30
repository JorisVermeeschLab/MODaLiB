#!/usr/bin/env python3
"""Compute cell-type mean expression from very large H5AD files with bounded RAM.

Reads only the selected expression matrix and cell-type annotation using h5py.
Supports on-disk CSR, CSC, and dense H5AD matrices. Matrix values are
averaged as stored unless --normalize-total is specified (raw counts only).
"""
import argparse
import csv
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse


def text_value(x):
    return x.decode('utf-8') if isinstance(x, bytes) else str(x)


def matrix_shape(node):
    if isinstance(node, h5py.Dataset):
        return tuple(node.shape)
    if 'shape' not in node.attrs:
        raise ValueError('Sparse matrix missing H5AD shape attribute')
    return tuple(int(x) for x in node.attrs['shape'])


def matrix_encoding(node):
    if isinstance(node, h5py.Dataset):
        return 'dense'
    encoding = text_value(node.attrs.get('encoding-type', ''))
    if encoding in ('csr_matrix', 'csc_matrix'):
        return encoding
    if 'h5sparse_format' in node.attrs:
        return text_value(node.attrs['h5sparse_format'])
    raise ValueError(f'Unrecognized sparse encoding: {encoding!r}')


def annotation_columns(f):
    if 'obs' not in f:
        return []
    return list(f['obs'].keys())


def matrix_columns(f):
    paths = []
    for name in ('X', 'raw/X'):
        if name in f:
            paths.append(name)
    if 'layers' in f:
        for name in f['layers']:
            paths.append('layers/' + name)
    return paths


def inspect_file(f):
    print('Available matrices:')
    for path in matrix_columns(f):
        node = f[path]
        print(f'  {path}: {matrix_shape(node)} ({matrix_encoding(node)})')
    print('\nObservation columns (cell annotations):')
    for name in annotation_columns(f):
        node = f['obs'][name]
        if isinstance(node, h5py.Group) and 'categories' in node:
            print(f'  {name}: categorical, {len(node["categories"])} categories')
        elif isinstance(node, h5py.Dataset):
            print(f'  {name}: {node.dtype}')
    for path in ('var', 'raw/var'):
        if path in f:
            print(f'\nGene annotation columns ({path}): {list(f[path].keys())}')


class LabelReader:
    def __init__(self, obj, batch):
        self.obj = obj
        self.is_categorical = isinstance(obj, h5py.Group) and 'codes' in obj and 'categories' in obj
        if self.is_categorical:
            self.names = [text_value(v) for v in obj['categories'][:]]
            self.mapping = None
        elif isinstance(obj, h5py.Dataset):
            # Noncategorical labels need a cheap metadata-only first pass.
            self.mapping = {}
            self.names = []
            for lo in range(0, len(obj), batch):
                for name in obj.asstr()[lo:lo + batch]:
                    if name not in self.mapping:
                        self.mapping[name] = len(self.names)
                        self.names.append(name)
        else:
            raise ValueError('Cell type column must be categorical or a string dataset')

    def read_codes(self, lo, hi):
        if self.is_categorical:
            return self.obj['codes'][lo:hi].astype(np.int32, copy=False)
        return np.fromiter((self.mapping.get(x, -1) for x in self.obj.asstr()[lo:hi]),
                           dtype=np.int32, count=hi-lo)



def obs_ids(f, lo, hi, id_column='_index'):
    """Read cell IDs by obs index or a selected obs column, never loading X.

    Some atlases store the cell barcode in an explicit column, e.g. newBC,
    rather than in obs_names. A categorical barcode column is supported too.
    """
    if 'obs' not in f:
        raise ValueError('Missing obs group in H5AD')
    obs = f['obs']
    key = text_value(obs.attrs.get('_index', '_index')) if id_column == '_index' else id_column
    if key not in obs:
        raise ValueError(f'Cell ID field {key!r} not found in obs; available: {list(obs.keys())}')
    obj = obs[key]
    if isinstance(obj, h5py.Dataset):
        return [text_value(x) for x in obj[lo:hi]]
    if isinstance(obj, h5py.Group) and 'codes' in obj and 'categories' in obj:
        categories = obj['categories'][:]
        codes = obj['codes'][lo:hi]
        return [text_value(categories[c]) if c >= 0 else '' for c in codes]
    raise ValueError(f'Unsupported cell ID encoding in obs/{key}')


class AlignedLabelReader:
    """Join cell annotations from a separate H5AD by barcode/obs index.

    Only one int32 label code per expression cell is retained, plus a temporary
    dictionary of annotation labels by barcode. A different cell order is safe.
    Missing barcodes and duplicated annotation identifiers are fatal.
    """
    def __init__(self, expression_file, annotation_file, column, chunk,
                 expression_id_column='_index', annotation_id_column='_index',
                 allow_unmatched=False):
        if column not in annotation_file['obs']:
            raise ValueError(
                f'Annotation column {column!r} not found in annotation file; '
                f'available: {annotation_columns(annotation_file)}'
            )
        source = LabelReader(annotation_file['obs'][column], chunk)
        self.names = source.names
        aobs = annotation_file['obs']
        eobs = expression_file['obs']
        n_src = len(aobs[text_value(aobs.attrs.get('_index', '_index'))])
        n_dst = len(eobs[text_value(eobs.attrs.get('_index', '_index'))])
        lookup = {}
        for lo in range(0, n_src, chunk):
            hi = min(lo + chunk, n_src)
            ids = obs_ids(annotation_file, lo, hi, annotation_id_column)
            codes = source.read_codes(lo, hi)
            for cell_id, code in zip(ids, codes):
                if not cell_id:
                    raise ValueError('Blank annotation cell ID')
                if cell_id in lookup:
                    raise ValueError(f'Duplicate cell ID in annotation H5AD: {cell_id!r}. '
                                     'Use a sample-qualified unique barcode column instead.')
                lookup[cell_id] = int(code)

        self.codes = np.empty(n_dst, dtype=np.int32)
        missing = []
        n_missing = 0
        seen = set()
        for lo in range(0, n_dst, chunk):
            hi = min(lo + chunk, n_dst)
            ids = obs_ids(expression_file, lo, hi, expression_id_column)
            for offset, cell_id in enumerate(ids):
                if not cell_id:
                    raise ValueError('Blank expression cell ID')
                if cell_id in seen:
                    raise ValueError(f'Duplicate cell ID in expression H5AD: {cell_id!r}. '
                                     'Use a sample-qualified unique barcode column instead.')
                seen.add(cell_id)
                code = lookup.get(cell_id)
                if code is None:
                    n_missing += 1
                    if len(missing) < 5:
                        missing.append(cell_id)
                    self.codes[lo + offset] = -1
                else:
                    self.codes[lo + offset] = code
        del lookup, seen
        if n_missing:
            detail = (
                f'{n_missing:,} of {n_dst:,} expression cell IDs missing from annotation H5AD; '
                f'examples: {missing}. Try --expression-id-column newBC or inspect '
                'the ID fields in both files.'
            )
            if not allow_unmatched or n_missing == n_dst:
                raise ValueError(detail + (' Zero matching cells.' if n_missing == n_dst else
                                           ' Use --allow-unmatched to exclude unannotated cells.'))
            print('WARNING: ' + detail + ' Excluding those cells.', file=sys.stderr)
        print(f'Matched {n_dst-n_missing:,} of {n_dst:,} expression cells to annotations',
              file=sys.stderr)

    def read_codes(self, lo, hi):
        return self.codes[lo:hi]


def read_gene_names(f, matrix_path, requested):
    var_path = 'raw/var' if matrix_path.startswith('raw/') else 'var'
    if var_path not in f:
        raise ValueError(f'Missing gene metadata: {var_path}')
    var = f[var_path]
    if requested == '_index':
        key = text_value(var.attrs.get('_index', '_index'))
    else:
        key = requested
    if key not in var:
        raise ValueError(f'Gene column {key!r} missing from {var_path}; available: {list(var.keys())}')
    node = var[key]
    if isinstance(node, h5py.Group) and 'codes' in node and 'categories' in node:
        cats = [text_value(x) for x in node['categories'][:]]
        return [cats[i] if i >= 0 else '' for i in node['codes'][:]]
    return [text_value(x) for x in node[:]]


def aggregate_rows(f, matrix, labels, args, means, counts, encoding, n_genes):
    n_cells = matrix_shape(matrix)[0]
    chunk = args.chunk_cells
    for lo in range(0, n_cells, chunk):
        hi = min(lo + chunk, n_cells)
        codes = labels.read_codes(lo, hi)
        valid = codes >= 0
        if not np.any(valid):
            continue
        counts += np.bincount(codes[valid], minlength=len(labels.names))
        if encoding == 'csr_matrix':
            ptr = matrix['indptr'][lo:hi+1]
            p0, p1 = int(ptr[0]), int(ptr[-1])
            data = matrix['data'][p0:p1]
            indices = matrix['indices'][p0:p1]
            block = sparse.csr_matrix((data, indices, ptr - p0), shape=(hi-lo, n_genes))
            if args.normalize_total is not None:
                # Scale each cell's raw UMI counts while preserving sparsity.
                totals = np.asarray(block.sum(axis=1)).ravel()
                factors = (args.normalize_total / np.maximum(totals, 1.0)).astype(np.float32)
                block = block.astype(np.float32, copy=False)
                block.data *= np.repeat(factors, np.diff(block.indptr))
            if args.log1p:
                block = block.astype(np.float32, copy=False)
                np.log1p(block.data, out=block.data)
        else:
            block = np.asarray(matrix[lo:hi, :])
            if args.normalize_total is not None:
                totals = block.sum(axis=1, dtype=np.float64)
                block = block.astype(np.float32, copy=False)
                block *= (args.normalize_total / np.maximum(totals, 1.0))[:, None]
            if args.log1p:
                block = block.astype(np.float32, copy=False)
                np.log1p(block, out=block)
        rows = np.flatnonzero(valid)
        onehot = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (codes[valid], rows)),
            shape=(len(labels.names), hi-lo),
        )
        # Only (#cell types * #genes) values are ever densified.
        partial = onehot @ block
        if sparse.issparse(partial):
            partial = partial.toarray()
        means += np.asarray(partial, dtype=np.float64)
        if args.progress and (hi == n_cells or hi % (chunk * 100) == 0):
            print(f'  processed {hi:,}/{n_cells:,} cells', file=sys.stderr, flush=True)


def aggregate_csc(matrix, labels, args, sums, counts, n_cells, n_genes):
    if args.normalize_total is not None:
        raise ValueError('Per-cell total normalization for on-disk CSC is not supported. '
                         'Use the unnormalized CSC matrix or convert to on-disk CSR first.')
    codes = labels.read_codes(0, n_cells)  # ~4-17 MB for 4.27M cells
    valid = codes >= 0
    counts[:] = np.bincount(codes[valid], minlength=len(labels.names))
    ptr_ds = matrix['indptr']
    for start in range(0, n_genes, args.chunk_genes):
        end = min(start + args.chunk_genes, n_genes)
        ptr = ptr_ds[start:end+1]
        p0, p1 = int(ptr[0]), int(ptr[-1])
        data = matrix['data'][p0:p1]
        indices = matrix['indices'][p0:p1]
        for j in range(start, end):
            a, b = int(ptr[j-start]-p0), int(ptr[j-start+1]-p0)
            row_ids = indices[a:b]
            accepted = codes[row_ids] >= 0
            values = data[a:b][accepted]
            if args.log1p:
                values = np.log1p(values)
            sums[:, j] = np.bincount(codes[row_ids][accepted], weights=values,
                                     minlength=len(labels.names))
        if args.progress and (end == n_genes or end % (args.chunk_genes * 100) == 0):
            print(f'  processed {end:,}/{n_genes:,} genes', file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('h5ad', help='H5AD file to stream')
    ap.add_argument('-o', '--output', default='celltype_mean_expression.tsv')
    ap.add_argument('--inspect', action='store_true', help='Show matrix/obs/var choices, then exit')
    ap.add_argument('--group-by', default='cell_type', help='Column in obs with cell type labels')
    ap.add_argument('--annotations-h5ad', default=None,
                    help='Second H5AD holding cell-type labels (matched by unique cell ID)')
    ap.add_argument('--expression-id-column', default='_index',
                    help='Cell ID in expression obs: _index (default) or a column such as newBC')
    ap.add_argument('--annotation-id-column', default='_index',
                    help='Cell ID in annotation obs: _index (default) or a barcode column')
    ap.add_argument('--allow-unmatched', action='store_true',
                    help='Exclude raw cells lacking annotations (use for QC-filtered reference atlas)')
    ap.add_argument('--matrix', default='X', help='Matrix path: X, layers/counts, or raw/X')
    ap.add_argument('--gene-column', default='_index', help='Gene name column in var')
    ap.add_argument('--chunk-cells', type=int, default=1024)
    ap.add_argument('--chunk-genes', type=int, default=16, help='CSC only')
    ap.add_argument('--normalize-total', type=float, default=None,
                    help='Per-cell library normalization for raw counts (e.g. 10000)')
    ap.add_argument('--log1p', action='store_true',
                    help='Apply log1p to expression after optional normalization')
    ap.add_argument('--progress', action='store_true')
    args = ap.parse_args()
    if args.chunk_cells < 1 or args.chunk_genes < 1:
        ap.error('Chunk sizes must be >= 1')
    with h5py.File(args.h5ad, 'r') as f:
        annot = h5py.File(args.annotations_h5ad, 'r') if args.annotations_h5ad else None
        try:
            if args.inspect:
                print(f'Expression file: {args.h5ad}')
                inspect_file(f)
                print('\nExpression cell IDs (first 3):')
                for id_col in ('_index', 'newBC'):
                    if id_col == '_index' or id_col in f['obs']:
                        print(f'  {id_col}: {obs_ids(f, 0, 3, id_col)}')
                if annot is not None:
                    print(f'\nAnnotation file: {args.annotations_h5ad}')
                    inspect_file(annot)
                    print('\nAnnotation cell IDs (first 3):')
                    for id_col in ('_index', 'newBC'):
                        if id_col == '_index' or id_col in annot['obs']:
                            print(f'  {id_col}: {obs_ids(annot, 0, 3, id_col)}')
                return
            if args.matrix not in f:
                raise ValueError(f'Matrix {args.matrix!r} missing; available: {matrix_columns(f)}')
            label_file = annot if annot is not None else f
            if args.group_by not in label_file['obs']:
                raise ValueError(f'Annotation {args.group_by!r} missing; available: {annotation_columns(label_file)}')
            matrix = f[args.matrix]
            encoding = matrix_encoding(matrix)
            n_cells, n_genes = matrix_shape(matrix)
            genes = read_gene_names(f, args.matrix, args.gene_column)
            if len(genes) != n_genes:
                raise ValueError(f'Matrix has {n_genes} columns but gene annotation has {len(genes)} entries')
            if annot is not None and n_cells != len(f['obs'][text_value(f['obs'].attrs.get('_index', '_index'))]):
                raise ValueError('Expression matrix row count does not match its obs index')
            if annot is not None:
                label = AlignedLabelReader(
                    f, annot, args.group_by, args.chunk_cells,
                    args.expression_id_column, args.annotation_id_column,
                    args.allow_unmatched
                )
            else:
                label = LabelReader(f['obs'][args.group_by], args.chunk_cells)
            if len(label.names) == 0:
                raise ValueError('No cell types found')
            if args.normalize_total is not None and args.normalize_total <= 0:
                ap.error('--normalize-total must be > 0')
            print(f'Matrix: {args.matrix}: {n_cells:,} cells x {n_genes:,} genes ({encoding})', file=sys.stderr)
            print(f'Grouping: {args.group_by}: {len(label.names)} categories', file=sys.stderr)
            sums = np.zeros((len(label.names), n_genes), dtype=np.float64)
            counts = np.zeros(len(label.names), dtype=np.int64)
            if encoding == 'csc_matrix':
                aggregate_csc(matrix, label, args, sums, counts, n_cells, n_genes)
            else:
                aggregate_rows(f, matrix, label, args, sums, counts, encoding, n_genes)
        finally:
            if annot is not None:
                annot.close()
    nonempty = counts > 0
    sums[nonempty] /= counts[nonempty, None]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as fp:
        writer = csv.writer(fp, delimiter='\t')
        writer.writerow(['cell_type', *genes])
        for name, row, keep in zip(label.names, sums, nonempty):
            if keep:
                writer.writerow([name, *(format(float(x), '.9g') for x in row)])
    counts_file = out.with_name(out.stem + '.cell_counts.tsv')
    with counts_file.open('w', newline='') as fp:
        writer = csv.writer(fp, delimiter='\t')
        writer.writerow(['cell_type', 'n_cells'])
        writer.writerows((name, int(count)) for name, count in zip(label.names, counts) if count)
    print(f'Wrote {out} and {counts_file}', file=sys.stderr)


if __name__ == '__main__':
    main()
