#!/usr/bin/env python3
"""Merge cell-type mean-expression TSVs on shared, nonzero genes into compressed H5AD.

Input TSVs are produced by mean_celltype_h5ad.py / mean_placenta_celltypes.py:
first column = cell-type label; remaining columns = gene symbols; rows = mean profiles.
The CRC TSV should already have been mapped from Ensembl IDs to symbols.

Expression values are *not* renormalized. Genes with zero expression in all
cell types across both atlases are removed. Shared gene order follows CRC TSV.
The output AnnData has rows (observations) = cell types, columns (variables) = genes.
Each observation is annotated with source_atlas ("crc" or "maternal-fetal"),
and atlas is retained as an alias for backward compatibility.

GenePT ada-text embeddings are matched by uppercase gene symbol. Genes without
embeddings are excluded by default. The first 10 PCA scores are stored in
AnnData.varm["genept_pca"] (genes x 10), with explained variance in .uns.
"""

import argparse
import csv
import pickle
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def read_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        header = next(csv.reader(fh, delimiter="\t"), None)
    if not header or len(header) < 2:
        raise ValueError(f"{path}: expected a TSV with cell types in column 1 and genes in the header")
    genes = header[1:]
    if any(not g.strip() for g in genes):
        raise ValueError(f"{path}: contains an empty gene label")
    if len(genes) != len(set(genes)):
        from collections import Counter
        dupes = [g for g, n in Counter(genes).items() if n > 1]
        raise ValueError(f"{path}: duplicate gene labels (first few): {dupes[:10]}")
    return genes


def count_profiles(path: Path) -> int:
    # The TSV writers used for both atlases write exactly one row per line.
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        next(fh)  # header
        return sum(bool(line.strip()) for line in fh)


def fill_profiles(path: Path, gene_indices: np.ndarray, n_genes_input: int,
                  data: np.ndarray, start: int, atlas_name: str,
                  atlas_labels: list[str], celltypes: list[str]):
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        next(reader)
        count = 0
        seen = set()
        for row_number, fields in enumerate(reader, start=2):
            if not fields or not any(fields):
                continue
            if len(fields) != n_genes_input + 1:
                raise ValueError(
                    f"{path}:{row_number}: expected {n_genes_input+1} columns, "
                    f"found {len(fields)}"
                )
            cell_type = fields[0]
            if not cell_type or cell_type in seen:
                raise ValueError(f"{path}:{row_number}: missing or duplicate cell type {cell_type!r}")
            seen.add(cell_type)
            # Parse one row at a time: never materialize the full input TSV.
            values = np.fromstring("\t".join(fields[1:]), sep="\t", dtype=data.dtype)
            if values.size != n_genes_input:
                raise ValueError(f"{path}:{row_number}: missing or nonnumeric expression value")
            selected = values[gene_indices]
            if not np.all(np.isfinite(selected)):
                raise ValueError(f"{path}:{row_number}: NaN/Inf found in shared genes")
            if start + count >= data.shape[0]:
                raise ValueError(f"{path}: more profiles than expected")
            data[start + count, :] = selected
            atlas_labels.append(atlas_name)
            celltypes.append(cell_type)
            count += 1
    return count


def load_genept_embeddings(path: Path, genes: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return gene indices, aligned finite embeddings, and missing gene names."""
    # Pickle can execute arbitrary code: only load files obtained from trusted sources.
    with path.open("rb") as fh:
        genept = pickle.load(fh)
    if not isinstance(genept, dict):
        raise ValueError(f"{path}: expected a gene-symbol -> embedding dictionary")

    # GenePT's published keys are uppercase symbols; tolerate mixed case.
    lookup = {str(k).upper(): v for k, v in genept.items()}
    matched_indices = []
    matched_vectors = []
    missing = []
    embedding_dim = None
    for i, gene in enumerate(genes):
        vec = lookup.get(gene.upper())
        if vec is None:
            missing.append(gene)
            continue
        vec = np.asarray(vec, dtype=np.float32).reshape(-1)
        if embedding_dim is None:
            embedding_dim = vec.size
        if vec.size != embedding_dim or not np.isfinite(vec).all():
            raise ValueError(f"Invalid or inconsistent GenePT embedding for {gene!r}")
        matched_indices.append(i)
        matched_vectors.append(vec)
    if not matched_vectors:
        raise ValueError("No retained genes have a GenePT embedding")
    return (np.asarray(matched_indices, dtype=np.intp),
            np.stack(matched_vectors), missing)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("crc_tsv", type=Path, help="CRC means TSV with gene symbols as columns")
    ap.add_argument("placenta_tsv", type=Path, help="Placental means TSV with gene symbols as columns")
    ap.add_argument("output_h5ad", type=Path, help="Output .h5ad file")
    ap.add_argument("--genept", type=Path, required=True,
                    help="GenePT_gene_embedding_ada_text.pickle (trusted source only)")
    ap.add_argument("--missing-embeddings", choices=("drop", "error"), default="drop",
                    help="Drop genes without GenePT vectors (default) or raise an error")
    ap.add_argument("--crc-label", default="crc", help="Source label for CRC profiles (default: crc)")
    ap.add_argument("--placenta-label", "--maternal-fetal-label", dest="placenta_label",
                    default="maternal-fetal",
                    help="Source label for maternal-fetal profiles (default: maternal-fetal)")
    ap.add_argument("--float64", action="store_true", help="Retain float64 rather than memory-saving float32")
    ap.add_argument("--storage", choices=("auto", "dense", "sparse"), default="auto",
                    help="auto uses sparse only if <15%% of values are nonzero (default: auto)")
    ap.add_argument("--gzip-level", type=int, default=4, help="HDF5 gzip compression level 0-9 (default 4)")
    args = ap.parse_args()

    if not 0 <= args.gzip_level <= 9:
        ap.error("--gzip-level must be between 0 and 9")
    if args.crc_label == args.placenta_label:
        ap.error("--crc-label and --placenta-label must differ")
    if args.output_h5ad.suffix.lower() != ".h5ad":
        ap.error("output_h5ad must end in .h5ad")
    for path in (args.crc_tsv, args.placenta_tsv, args.genept):
        if path.resolve() == args.output_h5ad.resolve():
            ap.error("Output must differ from input files")

    try:
        import anndata as ad
    except ImportError as exc:
        raise SystemExit("Install required dependencies: pip install anndata numpy pandas scipy h5py") from exc

    crc_genes = read_header(args.crc_tsv)
    placenta_genes = read_header(args.placenta_tsv)
    shared_set = set(placenta_genes)
    # Preserve the CRC atlas gene ordering, rather than sorting alphabetically.
    shared_genes = [gene for gene in crc_genes if gene in shared_set]
    if not shared_genes:
        raise ValueError("No shared gene labels. Check that CRC Ensembl IDs were converted to symbols.")

    crc_lookup = {name: idx for idx, name in enumerate(crc_genes)}
    placenta_lookup = {name: idx for idx, name in enumerate(placenta_genes)}
    crc_cols = np.fromiter((crc_lookup[g] for g in shared_genes), dtype=np.intp)
    placenta_cols = np.fromiter((placenta_lookup[g] for g in shared_genes), dtype=np.intp)
    n_crc = count_profiles(args.crc_tsv)
    n_placenta = count_profiles(args.placenta_tsv)
    if not n_crc or not n_placenta:
        raise ValueError("Both atlases must contain at least one cell-type profile")

    dtype = np.float64 if args.float64 else np.float32
    print(f"CRC: {n_crc} cell types, {len(crc_genes)} genes", file=sys.stderr)
    print(f"Placenta: {n_placenta} cell types, {len(placenta_genes)} genes", file=sys.stderr)
    print(f"Shared genes: {len(shared_genes)}; output dtype: {np.dtype(dtype).name}", file=sys.stderr)

    matrix = np.empty((n_crc + n_placenta, len(shared_genes)), dtype=dtype)
    atlas_labels: list[str] = []
    celltypes: list[str] = []
    got_crc = fill_profiles(args.crc_tsv, crc_cols, len(crc_genes), matrix,
                            0, args.crc_label, atlas_labels, celltypes)
    got_placenta = fill_profiles(args.placenta_tsv, placenta_cols, len(placenta_genes), matrix,
                                 got_crc, args.placenta_label, atlas_labels, celltypes)
    if (got_crc, got_placenta) != (n_crc, n_placenta):
        raise ValueError("Input TSV row counts changed while reading")

    # Remove genes whose expression is exactly zero in every cell type,
    # considering both atlases together. Keep the original gene order.
    expressed = np.any(matrix != 0, axis=0)
    n_removed = int(np.count_nonzero(~expressed))
    if not np.any(expressed):
        raise ValueError("All shared genes have zero expression across both atlases")
    if n_removed:
        matrix = matrix[:, expressed]
        shared_genes = [gene for gene, keep in zip(shared_genes, expressed) if keep]
    print(f"Removed {n_removed} all-zero genes; retained {len(shared_genes)} genes", file=sys.stderr)

    # Match external GenePT embeddings AFTER intersecting and removing zero genes.
    # The same mask is applied to X, var_names and the embedding rows.
    embedding_indices, embeddings, missing_genes = load_genept_embeddings(args.genept, shared_genes)
    if missing_genes and args.missing_embeddings == "error":
        raise ValueError(
            f"GenePT missing embeddings for {len(missing_genes)} genes; "
            f"examples: {missing_genes[:10]}"
        )
    if missing_genes:
        matrix = matrix[:, embedding_indices]
        shared_genes = [shared_genes[i] for i in embedding_indices]
    print(f"GenePT: {len(shared_genes)} matched, {len(missing_genes)} missing "
          f"({'dropped' if missing_genes else 'none'})", file=sys.stderr)

    # PCA gives scores per gene (not the component loadings). These scores are
    # aligned row-for-row with the final var index, in float32 for compactness.
    from sklearn.decomposition import PCA
    n_components = 10
    if min(embeddings.shape) < n_components:
        raise ValueError(
            f"Cannot compute {n_components} PCs from GenePT embeddings with "
            f"shape {embeddings.shape}; need at least {n_components} genes and dimensions"
        )
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
    genept_pcs = pca.fit_transform(embeddings).astype(np.float32)

    # AnnData's observation index must be unique even when both atlases have
    # a generic cell type such as 'T cell'. Retain the original label in obs.
    obs_names = [f"{atlas}::{name}" for atlas, name in zip(atlas_labels, celltypes)]
    if len(set(obs_names)) != len(obs_names):
        raise ValueError("Atlas-prefixed cell-type names are not unique")
    obs = pd.DataFrame(
        {"source_atlas": atlas_labels, "atlas": atlas_labels, "cell_type": celltypes},
        index=obs_names,
    )
    obs.index.name = "celltype_id"
    var = pd.DataFrame(index=pd.Index(shared_genes, name="gene_symbol"))

    density = np.count_nonzero(matrix) / matrix.size
    use_sparse = (args.storage == "sparse" or (args.storage == "auto" and density < 0.15))
    if use_sparse:
        from scipy.sparse import csr_matrix
        matrix = csr_matrix(matrix)
    print(f"Nonzero fraction: {density:.2%}; writing {'CSR sparse' if use_sparse else 'dense'} X", file=sys.stderr)

    result = ad.AnnData(X=matrix, obs=obs, var=var)
    result.varm["genept_pca"] = genept_pcs
    result.uns["genept_pca_explained_variance_ratio"] = (
        pca.explained_variance_ratio_.astype(np.float32)
    )
    result.uns["genept_embedding_source"] = str(args.genept)
    result.uns["genept_missing_gene_count"] = len(missing_genes)
    result.uns["source_files"] = {
        args.crc_label: str(args.crc_tsv),
        args.placenta_label: str(args.placenta_tsv),
    }
    result.uns["note"] = "Mean cell-type expression; input scales were not altered or harmonized."
    args.output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(args.output_h5ad, compression="gzip", compression_opts=args.gzip_level)
    print(f"Saved {args.output_h5ad}: {result.n_obs} cell types x {result.n_vars} genes; "
          f"GenePT PCs: {genept_pcs.shape}", file=sys.stderr)


if __name__ == "__main__":
    main()
