MODaLiB
=======

Multimodal analysis framework for cancer detection in cell-free DNA (cfDNA) samples.

Installation
------------

```bash
conda env create -f env.yml
conda activate modalib
pip install ensembl-converter qpsolvers[cvxopt] MLstatkit torch scanpy gseapy statsmodels Cython
pip install snakemake pulp==2.7.0
pip install plotly==5.24.1 kaleido==0.2.1
pip install finaletoolkit numpy==1.23
conda install bioconda::methyldackel
```

```bash
finaletoolkit gap-bed hg38 regions/hg38.gaps.bed
```

Install GCparagon dependencies and clone the repository to any location:
[https://github.com/BGSpiegl/GCparagon](https://github.com/BGSpiegl/GCparagon)


Compile the first part of the pipeline (`BAMConvertor`) with:
```bash
export HTSLIB=/lustre1/project/stg_00019/research/Antoine/MODaLiB/step1-bam-processing/dependencies/htslib-1.18/
cd src/step1-bam-processing
make clean
make
cd ../..
```

Compile the Cython extensions with:
```
cd src/step2-fragment-level-analysis
python setup.py install --user
```

Reference gene expression
-------------------------

The fragmentation-based deconvolution uses the expression atlas in `regions/ge/atlas.h5ad`.
It was built from a colorectal cancer atlas and a placenta atlas with the scripts in `scripts/ge_atlas/`.

The Tabula Sapiens dataset is only used for a supplementary figure. First download it (all cell types) from:
[https://datasets.cellxgene.cziscience.com/10df7690-6d10-4029-a47e-0f071bb2df83.h5ad](https://datasets.cellxgene.cziscience.com/10df7690-6d10-4029-a47e-0f071bb2df83.h5ad).
Next, set its location in `config/config.yaml` (`tabula_sapiens`). It is converted to NumPy format by the workflow.

The mapping between Ensembl IDs and gene symbols (`regions/ensembl-ids.txt`) can be obtained from:
[https://www.biotools.fr/human/ensembl_symbol_converter](https://www.biotools.fr/human/ensembl_symbol_converter).


Usage
-----

Run the standard workflow with:

```bash
snakemake --cores 8
```

Next, run the `paper/main.ipynb` notebook to reproduce the figures and tables.

Contender benchmarks
--------------------

To run DELFI, WPS, Griffin, UMaC and THEMIS as well, first install
[Griffin](https://github.com/adoebley/Griffin) and UMaC (v1.2.2), and set their locations in `config/config.yaml`.
The 100 kb bins used by THEMIS are described in `regions/themis/README.md`.
Next, run:

```bash
snakemake --cores 8 --config benchmark=true
```

Results are stored in `results/benchmarks/<sample>/`. By default, only the missing files are computed.
