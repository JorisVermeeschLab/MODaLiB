import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd


sample = str(snakemake.wildcards.sample)
bam = str(Path(snakemake.input.bam).resolve())
reference = str(Path(snakemake.input.reference).resolve())
chain = str(Path(snakemake.input.chain).resolve())
threads = str(snakemake.threads)
out_tsv = Path(snakemake.output.tsv)
out_dir = out_tsv.parent.resolve()
out_dir.mkdir(parents=True, exist_ok=True)
log_path = Path(snakemake.log[0])
log_path.parent.mkdir(parents=True, exist_ok=True)


# Write the uncaught errors to the log file as well
def _log_exception(exc_type, exc, tb):
    try:
        with log_path.open('a', encoding='utf-8') as f:
            f.write(''.join(traceback.format_exception(exc_type, exc, tb)))
    except OSError as e:
        print(f'Could not write to {log_path}: {e}', file=sys.stderr)
    sys.__excepthook__(exc_type, exc, tb)


sys.excepthook = _log_exception


def run(command: list, log) -> None:
    command = [str(arg) for arg in command]
    log.write(f'[umac] {" ".join(command)}\n')
    log.flush()
    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)


umac_root = Path(snakemake.params.umac_root).resolve()
jar = Path(snakemake.params.jar).resolve()
resource = umac_root / 'resource'
converter = Path(snakemake.params.converter).resolve()
java_mem = snakemake.params.get('java_mem', '8g')
java = snakemake.params.get('java', 'java')
rscript = snakemake.params.get('rscript', 'Rscript')

# Check that all the tools are installed
tools = [
    (java, 'umac: java'),
    (rscript, 'umac: rscript'),
    ('CrossMap', None),
    ('samtools', None)
]
for tool, option in tools:
    if shutil.which(str(tool)) is None:
        hint = ''
        if option:
            hint = f' (set "{option}" in the config to its full path, or put it on the PATH)'
        raise FileNotFoundError(f'Executable not found: {tool}{hint}')

# Check the files of UMaC (the .en tables are in the release tarball, but not in the git repository)
umac_files = [jar, umac_root / 'R' / 'uMaC.R', resource / 'format.en']
for prefix in ('Normal', 'Tumor'):
    for i in range(1, 23):
        umac_files.append(resource / f'{prefix}.chr{i}.en')
for path in umac_files:
    if not path.exists():
        raise FileNotFoundError(f'Missing UMaC file: {path}')

bismark_bam = out_dir / 'bismark.hg38.bam'
lifted_prefix = out_dir / 'bismark.hg19'
final_bam = out_dir / 'bismark.hg19.final.bam'
final_bai = Path(f'{final_bam}.bai')
bed = out_dir / f'{sample}.bed'
cna_dir = out_dir / 'cna'

start = time.perf_counter()
with log_path.open('w', encoding='utf-8') as log:

    # Reuse the hg19 BAM file of a previous attempt, if it is complete (its index is written last)
    reusable = False
    if final_bai.is_file() and final_bam.is_file():
        bam_time = final_bam.stat().st_mtime
        reusable = (final_bai.stat().st_mtime >= bam_time) and (bam_time >= Path(bam).stat().st_mtime)

    if reusable:
        log.write(f'[umac] Reusing {final_bam}\n')
    else:

        # Add the tags of Bismark
        run([sys.executable, converter, '--bam', bam, '--reference', reference, '--out', bismark_bam], log)
        run(['samtools', 'index', '-@', threads, bismark_bam], log)

        # Convert to hg19 (the insert size model is lenient, so that cfDNA fragments remain proper pairs)
        run([
            'CrossMap', 'bam',
            '-m', '170',
            '-s', '60',
            '-t', '10',
            '--chromid', 'l',
            chain,
            bismark_bam,
            lifted_prefix
        ], log)
        candidates = [Path(f'{lifted_prefix}.sorted.bam'), Path(f'{lifted_prefix}.bam')]
        lifted = next(path for path in candidates if path.is_file())
        if not Path(f'{lifted}.bai').is_file():
            run(['samtools', 'sort', '-@', threads, '-o', f'{lifted}.tmp.bam', lifted], log)
            Path(f'{lifted}.tmp.bam').replace(lifted)
            run(['samtools', 'index', '-@', threads, lifted], log)

        # Only keep the reads mapped to the autosomes
        autosomes = ' '.join(f'chr{i}' for i in range(1, 23))
        command = (
            f'samtools view -@ {threads} -b -F 4 -o {final_bam} {lifted} {autosomes} && '
            f'samtools sort -@ {threads} -o {final_bam}.tmp {final_bam} && mv {final_bam}.tmp {final_bam} && '
            f'samtools index {final_bam}'
        )
        run(['bash', '-c', command], log)

    # Methylation component
    run([
        java, f'-Xmx{java_mem}', '-jar', jar, 'extract',
        '-I', final_bam,
        '-O', bed,
        '-Window', resource / 'format.en',
        '-Ref', resource / 'Normal',
        '-Tumor', resource / 'Tumor'
    ], log)

    # Copy number component
    # UMaC fails when too few bins have more than 100 tumour-like fragments (low tumour fraction or low depth).
    # In that case, only the tumour fraction of the methylation component is reported.
    cna_dir.mkdir(exist_ok=True)
    try:
        run([
            rscript, umac_root / 'R' / 'uMaC.R',
            '--id', sample,
            '--BED', bed,
            '--outDir', cna_dir,
            '--genomeBuild', 'hg19'
        ], log)
        cna_ok = True
    except subprocess.CalledProcessError:
        log.write('[umac] Copy-number component failed: tumor_fraction and ploidy set to NaN\n')
        cna_ok = False

# Number of tumour-like and normal-like fragments
counts = pd.read_csv(bed, sep='\t', header=None)
n_tumour = counts[5].sum()
n_normal = counts[6].sum()

# Parse the tumour fraction and the ploidy
tf = float('nan')
ploidy = float('nan')
if cna_ok:
    params = cna_dir / sample / f'{sample}.params.txt'
    if not params.is_file():
        params = next(cna_dir.rglob(f'{sample}.params.txt'))
    text = params.read_text()
    tf_match = re.search(r'^Tumor Fraction:\t(\S+)$', text, flags=re.M)
    ploidy_match = re.search(r'^Ploidy:\t(\S+)$', text, flags=re.M)
    if tf_match is None:
        raise RuntimeError(f'No tumour fraction in {params}')
    tf = float(tf_match.group(1))
    if ploidy_match:
        ploidy = float(ploidy_match.group(1))

row = {
    'sample': sample,
    'tumor_fraction': tf,
    'ploidy': ploidy,
    'cna_ok': cna_ok,
    'n_bins_used_by_cna': int((counts[5] > 100).sum()),
    'methylation_tumor_fraction': n_tumour / max(n_tumour + n_normal, 1),
    'n_tumor_fragments': int(n_tumour),
    'n_normal_fragments': int(n_normal),
    'duration_seconds': time.perf_counter() - start,
}
pd.DataFrame([row]).to_csv(out_tsv, sep='\t', index=False)

# Remove the large BAM files
for path in [bismark_bam, Path(f'{bismark_bam}.bai')] + list(out_dir.glob('bismark.hg19*.bam*')):
    path.unlink(missing_ok=True)
shutil.copyfile(bed, out_dir / 'umac.bins.bed')
