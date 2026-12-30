from typing import Tuple, List
import os
import numpy as np
import anndata
from scipy.sparse import issparse

from modalibpy.deconvolution.metdecode import MetDecode, load_input_file
from modalibpy.gene_expression.data import GeneExpressionData


def load_expression_reference(regions_folder: str) -> Tuple[GeneExpressionData, List[str], List[str]]:
    adata = anndata.read_h5ad(os.path.join(regions_folder, 'ge', 'atlas.h5ad'))
    X = adata.X.toarray() if issparse(adata.X) else np.asarray(adata.X)
    genes = adata.var_names.tolist()
    cell_types = adata.obs['cell_type'].tolist()
    origins = adata.obs['source_atlas'].tolist()
    Z = np.asarray(adata.varm['genept_pca'])
    return GeneExpressionData(X, genes, Z=Z), cell_types, origins


# Cell types of the MetDecode atlas left out of the deconvolution, with their marker DMRs
EXCLUDED_METDECODE_CELL_TYPES = ('BRCA',)


# DMRs of the MetDecode panel, in the order of the extracted features, and mask of those that are kept
def _metdecode_dmrs(regions_folder: str) -> Tuple[List[str], np.ndarray]:
    dmrs = []
    keep = []
    with open(os.path.join(regions_folder, 'metdecode/dmrs.csv'), 'r') as f:
        for line in f:
            elements = line.rstrip().split(',')
            if len(elements) < 3:
                continue
            dmrs.append(f'chr{elements[0]}-{elements[1]}-{elements[2]}')
            is_excluded = (len(elements) > 3) and (elements[3] in EXCLUDED_METDECODE_CELL_TYPES)
            keep.append(not is_excluded)
    return dmrs, np.asarray(keep, dtype=bool)


def metdecode_dmr_mask(regions_folder: str) -> np.ndarray:
    _, keep = _metdecode_dmrs(regions_folder)
    return keep


def load_metdecode_reference(regions_folder: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dmrs, keep = _metdecode_dmrs(regions_folder)
    dmrs = [dmr for dmr, k in zip(dmrs, keep) if k]

    M_atlas, D_atlas, cell_types, marker_names = load_input_file(os.path.join(regions_folder, 'metdecode/atlas.tsv'))
    metdecode_cell_types = np.asarray(cell_types, dtype=object)

    # Remove cervical and ovarian cancers, and the excluded cell types
    mask = np.asarray([1, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=bool)
    mask &= ~np.isin(metdecode_cell_types, EXCLUDED_METDECODE_CELL_TYPES)
    metdecode_cell_types = metdecode_cell_types[mask]
    M_atlas = M_atlas[mask]
    D_atlas = D_atlas[mask]

    marker_dict = {marker_name: i for i, marker_name in enumerate(marker_names)}
    M_atlas, D_atlas = MetDecode.add_pseudo_counts(M_atlas, D_atlas)
    R_atlas = M_atlas / D_atlas

    M_sorted, D_sorted, R_sorted = [], [], []
    for dmr in dmrs:
        k = marker_dict[dmr]
        R_sorted.append(R_atlas[:, k])
        M_sorted.append(M_atlas[:, k])
        D_sorted.append(D_atlas[:, k])
    R_atlas = np.asarray(R_sorted).T
    M_atlas = np.asarray(M_sorted).T
    D_atlas = np.asarray(D_sorted).T
    return R_atlas, M_atlas, D_atlas
