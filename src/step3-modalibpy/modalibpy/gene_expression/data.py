from typing import List, Tuple, Optional

import numpy as np


class GeneExpressionData:

    def __init__(
            self,
            X: np.ndarray,
            gene_names: List[str],
            n: Optional[np.ndarray] = None,
            Z: Optional[np.ndarray] = None,
    ):
        self.X: np.ndarray = X
        self.n: Optional[np.ndarray] = n  # Coverage: samples × genes
        self.Z: Optional[np.ndarray] = Z  # Embeddings: genes × features
        self.gene_names: List[str] = list(gene_names)

        if (X.ndim != 2) or (X.shape[1] != len(self.gene_names)):
            raise ValueError('X must have shape (observations, genes)')
        if (n is not None) and (n.shape != X.shape):
            raise ValueError('n must have the same shape as X')
        if (Z is not None) and ((Z.ndim != 2) or (Z.shape[0] != len(self.gene_names))):
            raise ValueError('Z must have shape (genes, features)')

    def reorder(self, gene_names: List[str]) -> 'GeneExpressionData':
        gene_dict = {gene_name: i for i, gene_name in enumerate(self.gene_names)}
        idx = np.asarray([gene_dict[gene_name] for gene_name in gene_names], dtype=int)
        return GeneExpressionData(
            X=self.X[:, idx],
            gene_names=list(gene_names),
            n=self.n[:, idx] if self.n is not None else None,
            Z=self.Z[idx, :] if self.Z is not None else None,
        )

    def match(self, other: 'GeneExpressionData') -> Tuple['GeneExpressionData', 'GeneExpressionData']:

        # Preserve the ordering of the first dataset
        other_gene_names = set(other.gene_names)
        gene_names = [gene_name for gene_name in self.gene_names if gene_name in other_gene_names]
        if len(gene_names) == 0:
            raise ValueError('No shared genes found')
        return self.reorder(gene_names), other.reorder(gene_names)
