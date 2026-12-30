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
        if args.inspect:
            inspect_file(f)
            return
        if args.matrix not in f:
            raise ValueError(f'Matrix {args.matrix!r} missing; available: {matrix_columns(f)}')
        if args.group_by not in f['obs']:
            raise ValueError(f'Annotation {args.group_by!r} missing; available: {annotation_columns(f)}')
        matrix = f[args.matrix]
        encoding = matrix_encoding(matrix)
        n_cells, n_genes = matrix_shape(matrix)
        genes = read_gene_names(f, args.matrix, args.gene_column)
        if len(genes) != n_genes:
            raise ValueError(f'Matrix has {n_genes} columns but gene annotation has {len(genes)} entries')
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
