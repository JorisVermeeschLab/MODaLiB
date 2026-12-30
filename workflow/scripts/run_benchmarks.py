import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


sample = str(snakemake.wildcards.sample)
bam = str(Path(snakemake.input.bam).resolve())
reference = str(Path(snakemake.input.reference).resolve())
chrom_sizes = str(Path(snakemake.input.chrom_sizes).resolve())
delfi_bins = str(Path(snakemake.input.delfi_bins).resolve())
gap_file = str(Path(snakemake.input.gap_file).resolve())
threads = str(snakemake.threads)
manifest = Path(snakemake.output.manifest)
output_root = manifest.parent.resolve()
output_root.mkdir(parents=True, exist_ok=True)
log_path = Path(snakemake.log[0])
log_path.parent.mkdir(parents=True, exist_ok=True)

results = {}


def run_method(method: str, command: list, output: Path, log) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()

    log.write(f'[{method}] Running: {" ".join(command)}\n')
    log.flush()
    subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)

    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f'{method} did not create a nonempty output: {output}')

    results[method] = {
        'started_at': started_at,
        'duration_seconds': time.perf_counter() - start,
        'outputs': [str(output)],
        'command': command,
    }


# WPS and GRIFFIN have their own rules (benchmark_wps and benchmark_griffin)
with log_path.open('w', encoding='utf-8') as log:

    # DELFI
    delfi_output = output_root / 'delfi' / 'delfi.tsv'
    command = [
        'finaletoolkit', 'delfi',
        bam,
        chrom_sizes,
        reference,
        delfi_bins,
        '--gap-file', gap_file,
        '--no-remove-nocov',
        '--threads', threads,
        '--output', str(delfi_output),
        '--verbose',
    ]
    run_method('delfi', command, delfi_output, log)

# Write the manifest under a temporary name first, so that it is never incomplete
manifest_tmp = manifest.with_name(manifest.name + '.tmp')
manifest_tmp.write_text(json.dumps({'sample': sample, 'methods': results}, indent=2) + '\n', encoding='utf-8')
manifest_tmp.replace(manifest)
