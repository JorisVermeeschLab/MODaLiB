import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import yaml


# GRIFFIN calls DataFrame.append and Series.append, which were removed in pandas 2.0. They are restored in every
# Python process started by its workflows, thanks to a sitecustomize module placed first in PYTHONPATH.
SITECUSTOMIZE = '''try:
    import pandas as _pd
    for _cls in (_pd.DataFrame, _pd.Series):
        if not hasattr(_cls, "append"):
            _cls.append = _cls._append
except Exception:
    pass
'''


sample = str(snakemake.wildcards.sample)
bam = str(Path(snakemake.input.bam).resolve())
reference = str(Path(snakemake.input.reference).resolve())
chrom_sizes = str(Path(snakemake.input.chrom_sizes).resolve())
sites = str(Path(snakemake.input.griffin_sites).resolve())
threads = int(snakemake.threads)
out_tsv = Path(snakemake.output.tsv)
griffin_output = out_tsv.parent.resolve()
griffin_output.mkdir(parents=True, exist_ok=True)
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


def read_yaml(path: Path) -> dict:
    with path.open() as f:
        return yaml.safe_load(f)


def write_yaml(data: dict, path: Path) -> None:
    with path.open('w') as f:
        yaml.safe_dump(data, f)


def run_workflow(name: str, work: Path, snakefile: str, log) -> List[str]:
    command = [
        'snakemake',
        '--snakefile', snakefile,
        '--cores', str(threads),
        '--rerun-incomplete',
        '--keep-going',
        '--printshellcmds',
        '--show-failed-logs'
    ]
    log.write(f'[griffin {name}] cwd={work}\n')
    log.write(f'[griffin {name}] {" ".join(command)}\n')
    log.flush()
    subprocess.run(
        ['snakemake', '--snakefile', snakefile, '--unlock'],
        cwd=work,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=workflow_env
    )
    subprocess.run(command, cwd=work, check=True, stdout=log, stderr=subprocess.STDOUT, env=workflow_env)
    return command


# Check the reference files of GRIFFIN
griffin_root = Path(snakemake.params.griffin_root).resolve()
griffin_ref = griffin_root / 'Ref'
griffin_scripts = griffin_root / 'scripts'
ref_files = {
    'mappability_bw': griffin_ref / 'k100.Umap.MultiTrackMappability.bw',
    'encode_exclude': griffin_ref / 'encode_unified_GRCh38_exclusion_list.bed',
    'centromeres': griffin_ref / 'hg38_centromeres.bed',
    'gaps': griffin_ref / 'hg38_gaps.bed',
    'patches': griffin_ref / 'hg38_fix_patches.bed',
    'alternative_haplotypes': griffin_ref / 'hg38_alternative_haplotypes.bed',
}
mappable_regions = griffin_ref / 'k100_minus_exclusion_lists.mappable_regions.hg38.bed'
genome_gc_frequency = griffin_ref / 'genome_GC_frequency'
for path in list(ref_files.values()) + [mappable_regions, genome_gc_frequency]:
    if not path.exists():
        raise FileNotFoundError(
            f'Missing GRIFFIN reference file: {path}. The mappability track is not shipped with GRIFFIN: download '
            f'it into {griffin_ref} (see the GRIFFIN README): wget '
            f'https://hgdownload.soe.ucsc.edu/gbdb/hg38/hoffmanMappability/k100.Umap.MultiTrackMappability.bw')
ref_files = {key: str(path) for key, path in ref_files.items()}

# Environment of the GRIFFIN workflows
shim_dir = griffin_output / 'pyshim'
shim_dir.mkdir(exist_ok=True)
(shim_dir / 'sitecustomize.py').write_text(SITECUSTOMIZE, encoding='utf-8')
workflow_env = dict(os.environ)
python_path = [str(shim_dir)]
if workflow_env.get('PYTHONPATH'):
    python_path.append(workflow_env['PYTHONPATH'])
workflow_env['PYTHONPATH'] = os.pathsep.join(python_path)

started_at = datetime.now(timezone.utc).isoformat()
start = time.perf_counter()
with log_path.open('w', encoding='utf-8') as log:

    # GC bias correction (without mappability correction, as recommended)
    gc_work = griffin_output / 'gc_workflow'
    shutil.copytree(griffin_root / 'snakemakes' / 'griffin_GC_and_mappability_correction', gc_work, dirs_exist_ok=True)
    gc_results = (griffin_output / 'gc_results').resolve()

    config_path = gc_work / 'config' / 'config.yaml'
    config = read_yaml(config_path)
    config.update(ref_files)
    config['griffin_scripts_dir'] = str(griffin_scripts)
    config['reference_genome'] = reference
    config['chrom_sizes'] = chrom_sizes
    config['mappable_regions'] = str(mappable_regions)
    config['genome_GC_frequency'] = str(genome_gc_frequency)
    config['mappability_correction'] = False
    config['out_dir'] = str(gc_results)
    write_yaml(config, config_path)

    write_yaml({'samples': {sample: bam}}, gc_work / 'config' / 'samples.yaml')

    cluster_path = gc_work / 'config' / 'cluster_slurm.yaml'
    cluster = read_yaml(cluster_path)
    cluster['GC_counts']['ncpus'] = threads
    write_yaml(cluster, cluster_path)

    gc_command = run_workflow('GC', gc_work, 'griffin_GC_and_mappability_correction.snakefile', log)
    gc_bias = gc_results / 'GC_bias' / f'{sample}.GC_bias.txt'
    if not gc_bias.is_file() or gc_bias.stat().st_size == 0:
        raise RuntimeError(f'GRIFFIN GC correction failed: {gc_bias}')

    # Nucleosome profiling around the CTCF sites
    np_work = griffin_output / 'np_workflow'
    shutil.copytree(griffin_root / 'snakemakes' / 'griffin_nucleosome_profiling', np_work, dirs_exist_ok=True)
    np_results = (griffin_output / 'np_results').resolve()
    np_tmp = (griffin_output / 'tmp').resolve()
    config_path = np_work / 'config' / 'config.yaml'
    samples_path = np_work / 'config' / 'samples.GC.yaml'
    sites_path = np_work / 'config' / 'sites.yaml'
    cluster_path = np_work / 'config' / 'cluster_slurm.yaml'

    # Chromosomes must be in lexicographic order, otherwise pyBigWig rejects the entries written by GRIFFIN
    sorted_chrom_sizes = np_work / 'config' / 'chrom.sizes.sorted'
    lines = [line for line in Path(chrom_sizes).read_text().splitlines() if line.strip()]
    lines.sort(key=lambda line: line.split()[0])
    sorted_chrom_sizes.write_text(''.join(f'{line}\n' for line in lines))

    config = read_yaml(config_path)
    config.update(ref_files)
    config['griffin_scripts_dir'] = str(griffin_scripts)
    config['reference_genome'] = reference
    config['chrom_sizes_path'] = str(sorted_chrom_sizes)
    config['results_dir'] = str(np_results)
    config['tmp_dir'] = str(np_tmp)
    config['samples_yaml'] = str(samples_path)
    config['sites_yaml'] = str(sites_path)
    config['cluster_slurm'] = str(cluster_path)
    write_yaml(config, config_path)

    write_yaml({'samples': {sample: {'bam': bam, 'GC_bias': str(gc_bias)}}}, samples_path)
    write_yaml({'site_lists': {'CTCF': sites}}, sites_path)

    cluster = read_yaml(cluster_path)
    cluster['calc_cov']['ncpus'] = threads
    cluster['merge_sites']['ncpus'] = threads
    write_yaml(cluster, cluster_path)

    np_command = run_workflow('profiling', np_work, 'griffin_nucleosome_profiling.snakefile', log)
    corrected = np_results / sample / f'{sample}.GC_corrected.coverage.tsv'
    uncorrected = np_results / sample / f'{sample}.uncorrected.coverage.tsv'
    for path in (corrected, uncorrected):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f'Missing GRIFFIN output: {path}')

# Only keep the coverage profiles
shutil.copyfile(uncorrected, griffin_output / 'griffin.uncorrected.coverage.tsv')
shutil.copyfile(gc_bias, griffin_output / 'griffin.GC_bias.txt')
shutil.copyfile(corrected, out_tsv)
for folder in (np_tmp, np_work / '.snakemake', gc_work / '.snakemake', shim_dir):
    shutil.rmtree(folder, ignore_errors=True)

summary = {
    'sample': sample,
    'bam': bam,
    'started_at': started_at,
    'duration_seconds': time.perf_counter() - start,
    'commands': [gc_command, np_command],
}
(griffin_output / 'griffin.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
