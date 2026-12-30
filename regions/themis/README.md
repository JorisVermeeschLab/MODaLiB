How the THEMIS marker regions were produced
===========================================

To re-generate the marker regions from THEMIS, first download the `CIN_matrix.txt`, `MFR_matrix.txt`
and `FSI_regions.txt` files available at
[https://github.com/yulongbio/themis/tree/main/Data](https://github.com/yulongbio/themis/tree/main/Data),
and place them in the current directory.

Next, run the `make-marker-lists.py` script to get the 3 list of marker regions.

How the 100 kb bins were converted to hg38
==========================================

`themis-bins-hg38.tsv` contains the 100 kb bins of THEMIS, with the 1 Mb (MFR) and 5 Mb (FSI) windows they belong to.
The 5 Mb windows are in `themis-fsi-regions-paper.csv` (Supplementary Data 5 of the paper, 502 windows).

First install CrossMap, and download the `hic_compartments_100kb_ebv_2014.txt` file (A/B compartments) available at
[https://github.com/Jfortin1/HiC_AB_Compartments](https://github.com/Jfortin1/HiC_AB_Compartments),
and place it in a `hg19/` folder. Next, download the hg19 annotations with:

```bash
cd hg19
wget https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/gap.txt.gz
wget https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/cytoBand.txt.gz
wget https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz
wget https://hgdownload.soe.ucsc.edu/goldenPath/hg19/encodeDCC/wgEncodeMapability/wgEncodeDukeMapabilityRegionsExcludable.bed.gz
cd ..
```

Finally, make the bins with:

```bash
python make-hg38-bins.py hg19
```
