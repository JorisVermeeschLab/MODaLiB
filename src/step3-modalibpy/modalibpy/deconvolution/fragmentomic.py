import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls


# Average composition of the cfDNA of healthy controls, around which the model is linearized. Blood lineages: MetDecode
# estimates. Megakaryocytes and endothelium (not in the MetDecode atlas): typical values
REFERENCE_COMPOSITION = {
    'Granulocytes': 0.357,
    'Monocytes / macrophages': 0.150,
    'T / NK cells': 0.152,
    'B cells': 0.026,
    'Erythroid': 0.172,
    'Megakaryocyte / platelet': 0.088,
    'Endothelium': 0.044
}

# Change in the coverage of a gene (in standard deviations of the controls) when its expression doubles. Set such that
# the granulocyte proportions have the same spread as the neutrophil proportions of MetDecode in controls
COVERAGE_SCALE = 0.055


def default_lineage(cell_type: str) -> str:
    c = cell_type.lower()
    if re.search('trophoblast|syncytio|hofbauer', c):
        return 'Placenta (trophoblast)'
    if re.search('decidual stromal|endometri', c):
        return 'Decidua / endometrium'
    if re.search('colon|enterocyte|tuft|goblet|crypt|malignant', c):
        return 'Colon epithelium'
    if re.search('endotheli|lymphatic', c):
        return 'Endothelium'
    if re.search('fibroblast|pericyte|smooth muscle|reticular|schwann|stromal', c):
        return 'Stroma'
    if 'erythro' in c:
        return 'Erythroid'
    if 'platelet' in c:
        return 'Megakaryocyte / platelet'
    if re.search('neutrophil|eosinophil|mast|granulocyte', c):
        return 'Granulocytes'
    if re.search('monocyte|macrophage|dendritic', c):
        return 'Monocytes / macrophages'
    if re.search('b cell|plasma|plasmablast|b lymphocyte', c):
        return 'B cells'
    return 'T / NK cells'


# Hofbauer cells are the macrophages of the placenta
def lineage_hofbauer_as_macrophage(cell_type: str) -> str:
    if 'hofbauer' in cell_type.lower():
        return 'Monocytes / macrophages'
    return default_lineage(cell_type)


# Minimize ||A x - b|| subject to x >= 0 and sum(x) = 1 (the latter is enforced by an additional row with large weight)
def simplex_least_squares(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    weight = 1e3 * (np.max(np.abs(A)) + 1)
    A_sum1 = np.vstack([A, weight * np.ones((1, A.shape[1]))])
    b_sum1 = np.concatenate([b, [weight]])
    x, _ = nnls(A_sum1, b_sum1, maxiter=50 * A.shape[1])
    return x / np.sum(x)


# Restrict the arrays needed by ExpressionDeconvolution to some of the samples
def _subset(data, mask: np.ndarray) -> Dict[str, np.ndarray]:
    out = {}
    sample_keys = [
        'Coverage | promoters', 'FragDeconv-N', 'Library size', 'Protocol', 'Proportion of long fragments | promoters',
        'FragDeconv-X', 'FragDeconv-neighbourhood-1', 'FragDeconv-neighbourhood-5'
    ]
    for key in sample_keys:
        if key in data:
            out[key] = np.asarray(data[key])[mask]
    for key in ['FragDeconv-gene-idx', 'FragDeconv-R', 'FragDeconv-cell-types']:
        if key in data:
            out[key] = data[key]
    return out


# Proportions of cfDNA from each lineage of an expression atlas: the more a gene is expressed in the cells shedding
# cfDNA, the fewer fragments it has. The z-score of the coverage of gene g relative to controls of composition a0 is
#     z[g] = -scale * sum_k (a[k] - a0[k]) * E[g, k] / (sum_k a0[k] * E[g, k] + eps)
# where E[g, k] is its expression in lineage k. The composition a is the best fit over all genes and all views
class ExpressionDeconvolution:

    def __init__(
            self,
            n_components: int = 10,
            eps: float = 1.0,
            min_coverage: float = 20,
            scale: float = COVERAGE_SCALE,
            reference_composition: Optional[Dict[str, float]] = None,
            lineage_fn=lineage_hofbauer_as_macrophage,
            other: float = 0.005,
            n_markers: Optional[int] = 1000,
            per_protocol: bool = True,
            min_protocol_reference: int = 10,
            fragments: str = 'both',
            neighbourhood: Sequence[int] = (1, 5)
    ):
        if fragments not in ('all', 'long', 'both'):
            raise ValueError(f'Unknown fragments: {fragments}')
        if reference_composition is None:
            reference_composition = REFERENCE_COMPOSITION

        # Views: coverage by all fragments, by long fragments or both, and number of long fragments in the 50 kb bins
        # centred on the gene (number of bins of each view)
        self.fragments: str = fragments
        self.neighbourhood: Tuple[int, ...] = tuple(neighbourhood)

        # Number of axes of variation of the controls (technical variation) removed from the coverage
        self.n_components: int = n_components

        # Only the most specific genes of each lineage are used (None: all genes), if they are sufficiently covered
        self.n_markers: Optional[int] = n_markers
        self.min_coverage: float = min_coverage

        # Samples are compared with the controls of the same protocol, if there are enough of them
        self.per_protocol: bool = per_protocol
        self.min_protocol_reference: int = min_protocol_reference

        self.eps: float = eps
        self.scale: float = scale
        self.reference_composition: Dict[str, float] = dict(reference_composition)
        self.lineage_fn = lineage_fn
        self.other: float = other

        self.models: Dict[int, 'ExpressionDeconvolution'] = {}
        self.good: Optional[np.ndarray] = None
        self.lineages: List[str] = []
        self.a0: Optional[np.ndarray] = None
        self.A: Optional[np.ndarray] = None
        self.stats: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # Logarithm of the number of fragments per million (already corrected for GC-content), samples x genes
    def _views(self, data) -> Dict[str, np.ndarray]:
        idx = np.asarray(data['FragDeconv-gene-idx'], dtype=int)
        promoters = np.asarray(data['Coverage | promoters'], dtype=float)[:, idx]
        genebodies = np.asarray(data['FragDeconv-N'], dtype=float)
        counts = {}
        if self.fragments != 'long':
            counts['promoter'] = promoters
            counts['genebody'] = genebodies
        if self.fragments != 'all':
            long_promoters = np.asarray(data['Proportion of long fragments | promoters'], dtype=float)[:, idx]
            long_genebodies = np.asarray(data['FragDeconv-X'], dtype=float)
            counts['promoter-long'] = promoters * np.nan_to_num(long_promoters)
            counts['genebody-long'] = genebodies * np.nan_to_num(long_genebodies)
        for width in self.neighbourhood:
            counts[f'neighbourhood-{width}'] = np.asarray(data[f'FragDeconv-neighbourhood-{width}'], dtype=float)

        library_size = np.asarray(data['Library size'], dtype=float)[:, np.newaxis]
        views = {}
        for name in counts.keys():
            views[name] = np.log((counts[name] + 0.5) / library_size * 1e6)
        return views

    # Same model, without distinction between protocols
    def _single(self) -> 'ExpressionDeconvolution':
        return ExpressionDeconvolution(
            n_components=self.n_components,
            eps=self.eps,
            min_coverage=self.min_coverage,
            scale=self.scale,
            reference_composition=self.reference_composition,
            lineage_fn=self.lineage_fn,
            other=self.other,
            n_markers=self.n_markers,
            per_protocol=False,
            fragments=self.fragments,
            neighbourhood=self.neighbourhood
        )

    def fit(self, data, reference: np.ndarray) -> 'ExpressionDeconvolution':
        reference = np.asarray(reference, dtype=bool)

        # One model per protocol
        self.models = {}
        if self.per_protocol and ('Protocol' in data):
            protocols = np.asarray(data['Protocol'])
            for protocol in np.unique(protocols[reference]):
                mask = reference & (protocols == protocol)
                if np.sum(mask) >= self.min_protocol_reference:
                    self.models[protocol] = self._single()._fit(data, mask)

        # All controls, for the protocols without enough of them
        self._fit(data, reference)
        return self

    # Average expression (counts per million) of the cell types of each lineage, genes x lineages
    def _lineage_signatures(self, data) -> np.ndarray:
        R = np.asarray(data['FragDeconv-R'], dtype=float)
        R = R / np.clip(np.sum(R, axis=1)[:, np.newaxis], 1e-12, None) * 1e6
        lineages = np.asarray([self.lineage_fn(cell_type) for cell_type in data['FragDeconv-cell-types']])
        self.lineages = list(dict.fromkeys(lineages))
        E = [np.mean(R[lineages == lineage], axis=0) for lineage in self.lineages]
        return np.stack(E, axis=1)

    def _fit(self, data, reference: np.ndarray) -> 'ExpressionDeconvolution':

        # Gene selection
        coverage = np.asarray(data['FragDeconv-N'], dtype=float)[reference]
        self.good = np.median(coverage, axis=0) >= self.min_coverage
        E = self._lineage_signatures(data)
        if self.n_markers is not None:
            specificity = np.log((E + 1) / (np.mean(E, axis=1)[:, np.newaxis] + 1))
            markers = np.zeros(len(E), dtype=bool)
            for k in range(E.shape[1]):
                idx = np.argsort(-specificity[:, k])
                markers[idx[:self.n_markers]] = True
            self.good &= markers
        E = E[self.good]

        # Composition of the controls
        a0 = np.asarray([self.reference_composition.get(lineage, self.other) for lineage in self.lineages])
        self.a0 = a0 / np.sum(a0)

        # Linearized effect of each lineage on the coverage
        W = E / (E @ self.a0 + self.eps)[:, np.newaxis]

        self.stats = {}
        blocks = []
        for name, X in self._views(data).items():
            X = X[:, self.good]
            mu = np.mean(X[reference], axis=0)
            sigma = np.std(X[reference], axis=0) + 1e-6

            # Ignore the genes whose bins are not covered
            if name.startswith('neighbourhood'):
                coverage = np.asarray(data[f'FragDeconv-{name}'], dtype=float)[reference][:, self.good]
                missing = np.median(coverage, axis=0) < self.min_coverage
                mu[missing] = np.mean(mu[~missing])
                sigma[missing] = np.inf

            # Nuisance: global shift, reference level of each gene and main axes of variation of the controls
            nuisance = [np.ones(len(mu)), (mu - np.mean(mu)) / np.std(mu)]
            if self.n_components > 0:
                Z = (X[reference] - mu) / sigma
                Z = Z - np.mean(Z, axis=1)[:, np.newaxis]
                _, _, Vt = np.linalg.svd(Z, full_matrices=False)
                for k in range(min(self.n_components, len(Vt))):
                    nuisance.append(Vt[k])
            Q, _ = np.linalg.qr(np.column_stack(nuisance))
            self.stats[name] = (mu, sigma, Q)

            # Remove nuisance from the model
            A = -self.scale * W / sigma[:, np.newaxis]
            blocks.append(A - Q @ (Q.T @ A))
        self.A = np.vstack(blocks)
        return self

    # Z-scores of the coverage without nuisance, samples x (views x genes)
    def deviations(self, data) -> np.ndarray:
        out = []
        for name, X in self._views(data).items():
            mu, sigma, Q = self.stats[name]
            Z = (X[:, self.good] - mu) / sigma
            out.append(Z - (Z @ Q) @ Q.T)
        return np.hstack(out)

    def _transform(self, data) -> np.ndarray:
        Y = self.deviations(data) + self.A @ self.a0
        return np.asarray([simplex_least_squares(self.A, y) for y in Y])

    def transform(self, data) -> pd.DataFrame:
        if (len(self.models) == 0) or ('Protocol' not in data):
            return pd.DataFrame(self._transform(data), columns=self.lineages)
        protocols = np.asarray(data['Protocol'])
        out = np.zeros((len(data['Library size']), len(self.lineages)))
        for protocol in np.unique(protocols):
            mask = (protocols == protocol)
            model = self.models.get(protocol, self)
            out[mask] = model._transform(_subset(data, mask))
        return pd.DataFrame(out, columns=self.lineages)
