import os


# Write the SLURM job that aligns the samples and removes the duplicates, to be submitted with:
# PICARD_JAR=/path/to/picard.jar sbatch process_gse186007align.slurm

bwa = '/staging/leuven/stg_00019/methylation_data/scripts/meth_analysis_steps/software/bwa-meth/bwameth.py'
ref = '/staging/leuven/stg_00019/research/nextflowPipeline/Resources/methylation_genome/hg38_lambda_puc19/GCA_000001405.15_GRCh38_no_alt_analysis_set_lambda_puc19_combined.fa'
path = '/lustre1/project/stg_00019/research/Antoine/MODaLiB/data/GSE186007/bam'

folders = [
    '/lustre1/project/stg_00019/research/Antoine/MODaLiB/data/GSE186007/GSE186007_fastq/CRC',
    '/lustre1/project/stg_00019/research/Antoine/MODaLiB/data/GSE186007/GSE186007_fastq/Control'
]

HEADER = """#!/bin/bash -l
#SBATCH --cluster=wice
#SBATCH --time=72:00:00
#SBATCH --nodes 1
#SBATCH --ntasks 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task 32
#SBATCH --mem=128G
#SBATCH -A lp_joris_vermeesch
#SBATCH -J align_dedup
#SBATCH -o align_dedup.out
#SBATCH -e align_dedup.err
#SBATCH --mail-user=antoine.passemiers@kuleuven.be
#SBATCH --mail-type=END,FAIL

module --force purge

cd /lustre1/project/stg_00019/research/Antoine/MODaLiB
conda activate /staging/leuven/stg_00019/toolchain/2019a-bioconda/software/Anaconda/4.7.8/anaconda/envs/den/
"""

FUNCTIONS = r"""
set -uo pipefail

BWAMETH=@BWA@
REFERENCE=@REF@
BAM_FOLDER=@PATH@
PICARD_VERSION=2.20.3
PICARD_JAR=${PICARD_JAR:-}   # Path to picard.jar. If empty, the command "picard" of the conda environment is used
N_JOBS=4                     # Samples deduplicated at the same time (each one: up to 20 GB of memory for Java)

export PICARD_JAR
cd "$BAM_FOLDER" || exit 1

run_picard() {
    if [ -n "$PICARD_JAR" ]; then
        java -Xmx20g -XX:ParallelGCThreads=4 -jar "$PICARD_JAR" "$@"
    else
        picard -Xmx20g -XX:ParallelGCThreads=4 "$@"
    fi
}

# Usage: align_sample <sample> <R1 fastq> <R2 fastq>
align_sample() {
    if [ -s "$1.bam" ]; then
        echo "$1: already aligned"
        return 0
    fi
    python "$BWAMETH" --threads 6 --reference "$REFERENCE" "$2" "$3" | samtools sort -m 4G -@ 6 -T "$1.sort" -o "$1.unfinished.bam" - \
        && mv "$1.unfinished.bam" "$1.bam"
}

# Usage: deduplicate_sample <sample>
# READ_NAME_REGEX=null: the read names from SRA have no flow cell coordinates, so optical duplicates cannot be told apart from the
# others (they are removed all the same). The BAM is renamed last: <sample>.rmdup.bam only exists if everything succeeded.
deduplicate_sample() {
    if [ -s "$1.rmdup.bam" ] && [ -s "$1.rmdup.bam.bai" ]; then
        echo "$1: already deduplicated"
        return 0
    fi
    if ! samtools quickcheck "$1.bam"; then
        echo "$1: $1.bam is missing or truncated" >&2
        return 1
    fi
    mkdir -p "$1.picard_tmp" \
        && run_picard MarkDuplicates I="$1.bam" O="$1.unfinished.dedup.bam" M="$1.rmdup.metrics.txt" \
            REMOVE_DUPLICATES=true ASSUME_SORT_ORDER=coordinate READ_NAME_REGEX=null \
            VALIDATION_STRINGENCY=LENIENT TMP_DIR="$1.picard_tmp" > "$1.rmdup.log" 2>&1 \
        && samtools sort -m 4G -@ 4 -T "$1.picard_tmp/sort" -o "$1.unfinished.rmdup.bam" "$1.unfinished.dedup.bam" 2>> "$1.rmdup.log" \
        && samtools quickcheck "$1.unfinished.rmdup.bam" \
        && samtools index "$1.unfinished.rmdup.bam" "$1.rmdup.bam.bai" \
        && mv "$1.unfinished.rmdup.bam" "$1.rmdup.bam" \
        && touch "$1.rmdup.bam.bai" \
        && rm -rf "$1.picard_tmp" "$1.unfinished.dedup.bam" \
        && echo "$1: deduplicated" \
        || { echo "$1: deduplication failed, see $BAM_FOLDER/$1.rmdup.log" >&2; return 1; }
}
export BAM_FOLDER
export -f run_picard deduplicate_sample

# Stop now if Picard is missing or is another version (Picard prints its version on stderr and returns 1)
found=$(run_picard MarkDuplicates --version 2>&1)
if ! grep -qF "$PICARD_VERSION" <<< "$found"; then
    echo "Picard $PICARD_VERSION not found. Set PICARD_JAR to the path of picard.jar. Output of Picard: $found" >&2
    exit 1
fi

failed=0
"""

FOOTER = r"""
# Remove the duplicates
printf '%s\n' "${SAMPLES[@]}" | xargs -P "$N_JOBS" -I{} bash -c 'deduplicate_sample "$1"' _ {} || failed=1

# Proportion of duplicates of each sample
printf 'sample\tpercent_duplication\testimated_library_size\n' > duplication_rates.tsv
for sample in "${SAMPLES[@]}"; do
    [ -s "$sample.rmdup.metrics.txt" ] && awk -F'\t' -v OFS='\t' -v sample="$sample" '
        header { print sample, $dup, $size; exit }
        $1 == "LIBRARY" { for (i = 1; i <= NF; i++) { if ($i == "PERCENT_DUPLICATION") dup = i; if ($i == "ESTIMATED_LIBRARY_SIZE") size = i }; header = 1 }
    ' "$sample.rmdup.metrics.txt" >> duplication_rates.tsv
done

echo "Deduplicated BAM files: $(ls *.rmdup.bam 2> /dev/null | grep -vc unfinished) of ${#SAMPLES[@]}"
exit $failed
"""


# List the samples
samples = []
align_commands = ''
sample_list = ''
for folder in folders:
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith('_1.fastq.gz'):
            continue
        sample = filename.replace('_1.fastq.gz', '')
        r1 = f'{folder}/{filename}'
        r2 = f'{folder}/{sample}_2.fastq.gz'
        samples.append(sample)
        sample_list += f'    {sample}\n'
        align_commands += f'align_sample {sample} {r1} {r2} || failed=1\n'

# Write the job
functions = FUNCTIONS.replace('@BWA@', bwa)
functions = functions.replace('@REF@', ref)
functions = functions.replace('@PATH@', path)
os.makedirs(path, exist_ok=True)
with open('process_gse186007align.slurm', 'w', newline='\n') as f:
    f.write(HEADER)
    f.write(functions)
    f.write('\n# Align the reads (samples without a BAM file only)\n')
    f.write(align_commands)
    f.write('\nSAMPLES=(\n')
    f.write(sample_list)
    f.write(')\n')
    f.write(FOOTER)
print(f'{len(samples)} samples written to process_gse186007align.slurm')
