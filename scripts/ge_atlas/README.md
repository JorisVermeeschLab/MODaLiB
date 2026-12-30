# Build the reference atlas for fragmentation-based deconvolution

Download `4a8b9568-965e-46b8-a427-baab6bf018e5.h5ad` from the CRC atlas: https://cellxgene.cziscience.com/collections/3a844375-60ea-474b-adf1-98e76928baee.

Download `scPlacenta_host.h5ad` from the maternal-fetal interface atlas: https://cell.ucsf.edu/snPlacenta.

Download `GenePT_gene_embedding_ada_text.pickle` from the GenePT repository: https://zenodo.org/records/10833191

Run:

```bash
python mean_crc_celltypes.py 4a8b9568-965e-46b8-a427-baab6bf018e5.h5ad --group-by cell_type --matrix X --chunk-cells 2048 --output crc_atlas.tsv
python mean_placenta_celltypes.py scPlacenta_host.h5ad --group-by celltype_fullname --matrix X --chunk-cells 2048 --output mat_atlas.tsv
python map_crc_gene_symbols.py crc_atlas.tsv ../../regions/ensembl-ids.txt crc_atlas_symbols.tsv
python merge_celltype_atlases.py crc_atlas_symbols.tsv mat_atlas.tsv ../../regions/ge/atlas.h5ad --genept GenePT_gene_embedding_ada_text.pickle
```