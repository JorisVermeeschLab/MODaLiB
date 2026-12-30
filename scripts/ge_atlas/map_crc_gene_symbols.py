#!/usr/bin/env python3
"""Stream a cell-type-by-gene TSV, relabeling Ensembl columns via ID-symbol map.

Mapping input: whitespace-delimited ENSG_ID SYMBOL [optional extra columns].
Blank lines, comments, and records lacking a symbol are skipped with warnings.
Expression values are copied verbatim; no matrix is loaded into RAM.
"""
import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import sys


def strip_version(value):
    return re.sub(r"\.\d+$", "", value)


def load_mapping(path, strict=False):
    mapping = {}
    skipped = []
    extra = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) < 2:
                skipped.append((line_no, line))
                continue
            if len(fields) > 2:
                extra.append((line_no, line))
            gene_id, symbol = fields[:2]
            gene_id = strip_version(gene_id)
            if gene_id in mapping and mapping[gene_id] != symbol:
                raise ValueError(f"{path}:{line_no}: conflicting symbols for {gene_id}: "
                                 f"{mapping[gene_id]!r} vs {symbol!r}")
            mapping[gene_id] = symbol
    if strict and (skipped or extra):
        problem = skipped[0] if skipped else extra[0]
        raise ValueError(f"{path}:{problem[0]}: unexpected mapping format: {problem[1]!r}")
    for kind, records in (("Skipped incomplete mapping", skipped),
                          ("Ignored extra mapping fields", extra)):
        for line_no, line in records[:10]:
            print(f"WARNING: {kind} at {path}:{line_no}: {line!r}", file=sys.stderr)
        if len(records) > 10:
            print(f"WARNING: {len(records)-10} additional {kind.lower()} lines", file=sys.stderr)
    print(f"Mapping: {len(mapping)} unique Ensembl IDs; "
          f"{len(skipped)} incomplete lines skipped; "
          f"{len(extra)} lines with extra fields", file=sys.stderr)
    return mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="Existing TSV: rows=cell types, columns=Ensembl IDs")
    parser.add_argument("mapping", type=Path, help="Whitespace-delimited ENSG_ID SYMBOL [extras] file")
    parser.add_argument("output", type=Path, help="Output TSV with renamed gene columns")
    parser.add_argument("--strict-mapping", action="store_true",
                        help="Fail on missing or extra fields instead of warning")
    args = parser.parse_args()
    if args.matrix.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")

    mapping = load_mapping(args.mapping, strict=args.strict_mapping)
    with args.matrix.open("rb") as src, args.output.open("wb") as dst:
        header = src.readline().decode("utf-8-sig").rstrip("\r\n").split("\t")
        if len(header) < 2:
            raise ValueError("Expected TSV header with cell-type column and gene columns")
        genes = header[1:]
        symbols = [mapping.get(strip_version(gene), gene) for gene in genes]
        counts = Counter(symbols)
        renamed = [f"{symbol}|{gene}" if counts[symbol] > 1 else symbol
                   for gene, symbol in zip(genes, symbols)]
        if len(renamed) != len(set(renamed)):
            raise ValueError("Output gene labels are not unique")
        dst.write(("\t".join([header[0], *renamed]) + "\n").encode("utf-8"))
        shutil.copyfileobj(src, dst, length=1024 * 1024)

    n_mapped = sum(strip_version(gene) in mapping for gene in genes)
    n_ambig = sum(counts[symbol] > 1 for symbol in symbols)
    print(f"Mapped: {n_mapped}/{len(genes)} gene columns")
    print(f"Unmapped (kept as Ensembl ID): {len(genes) - n_mapped}")
    print(f"Ambiguous-symbol columns (labeled SYMBOL|ENSG): {n_ambig}")
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
