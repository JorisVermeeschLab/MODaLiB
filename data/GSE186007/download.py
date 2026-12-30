import argparse
import csv
import gzip
import hashlib
import io
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

GSE = "GSE186007"
PROJECT = "PRJNA771691"
ENA_FIELDS = (
    "run_accession", "experiment_accession", "sample_accession",
    "library_layout", "scientific_name", "library_strategy",
    "fastq_ftp", "fastq_bytes", "fastq_md5",
)


def fetch_geo_samples():
    url = (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE186nnn/"
        f"{GSE}/soft/{GSE}_family.soft.gz"
    )
    samples = {}
    sample = None
    with urlopen(Request(url, headers={"User-Agent": "GSE186007-downloader/1.0"}), timeout=120) as remote:
        with gzip.GzipFile(fileobj=remote) as gz:
            for raw_line in gz:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line.startswith("^SAMPLE = "):
                    gsm = line.split(" = ", 1)[1].strip()
                    sample = {"gsm": gsm, "title": gsm, "group": "", "srx": set(), "biosample": set(), "organism": ""}
                    samples[gsm] = sample
                elif line.startswith("^"):
                    sample = None
                elif sample is not None:
                    if line.startswith("!Sample_title = "):
                        sample["title"] = line.split(" = ", 1)[1].strip()
                    elif line.startswith("!Sample_organism_ch1 = "):
                        sample["organism"] = line.split(" = ", 1)[1].strip()
                    elif line.startswith("!Sample_characteristics_ch1 = "):
                        char = line.split(" = ", 1)[1].strip()
                        name, sep, value = char.partition(":")
                        if sep and name.strip().lower() == "group":
                            sample["group"] = value.strip()
                    elif line.startswith("!Sample_relation = "):
                        sample["srx"].update(re.findall(r"\bSRX\d+\b", line))
                        sample["biosample"].update(re.findall(r"\bSAMN\d+\b", line))
    if not samples:
        raise RuntimeError("No samples found in GEO family SOFT metadata")
    return samples


def classify_group(raw):
    value = re.sub(r"[\s_\-]+", " ", raw.strip().lower())
    if value in {"crc", "colorectal cancer", "colorectal carcinoma", "colon cancer"}:
        return "CRC"
    if value in {"hea", "control", "controls", "healthy", "healthy control", "normal", "non cancer", "non cancer control", "negative control"}:
        return "Control"
    return None  # PDAC and unrecognized labels excluded explicitly


def fetch_ena_runs():
    params = urlencode({
        "accession": PROJECT,
        "result": "read_run",
        "fields": ",".join(ENA_FIELDS),
        "format": "tsv",
    })
    url = "https://www.ebi.ac.uk/ena/portal/api/filereport?" + params
    with urlopen(Request(url, headers={"User-Agent": "GSE186007-downloader/1.0"}), timeout=120) as resp:
        data = resp.read().decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(data), delimiter="\t"))
    if not rows or "run_accession" not in rows[0]:
        raise RuntimeError("ENA returned no usable run metadata; check accessions/network connection")
    return rows


def split_semicolon(value):
    return [x.strip() for x in (value or "").split(";") if x.strip()]


def safe_name(value):
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return (name[:70] or "sample")


def http_fastq_url(ena_path):
    if ena_path.startswith("https://"):
        return ena_path
    if ena_path.startswith("ftp://"):
        return "https://" + ena_path[6:]
    if ena_path.startswith("ftp.sra.ebi.ac.uk/"):
        return "https://" + ena_path
    if ena_path.startswith("/"):
        return "https://ftp.sra.ebi.ac.uk" + ena_path
    return "https://ftp.sra.ebi.ac.uk/" + ena_path


def plan_downloads(samples, ena_rows, output):
    by_experiment = {}
    by_biosample = {}
    for sample in samples.values():
        if classify_group(sample["group"]) is None:
            continue
        if sample["organism"] and sample["organism"].lower() != "homo sapiens":
            continue
        for srx in sample["srx"]:
            if srx in by_experiment and by_experiment[srx] != sample:
                raise ValueError(f"SRX {srx} mapped to multiple GEO samples")
            by_experiment[srx] = sample
        for samn in sample["biosample"]:
            if samn in by_biosample and by_biosample[samn] != sample:
                raise ValueError(f"BioSample {samn} mapped to multiple GEO samples")
            by_biosample[samn] = sample

    planned = []
    skipped = Counter()
    seen_runs = set()
    for row in ena_rows:
        run = row.get("run_accession", "").strip()
        srx = row.get("experiment_accession", "").strip()
        samn = row.get("sample_accession", "").strip()
        sample = by_experiment.get(srx) or by_biosample.get(samn)
        if sample is None:
            skipped["not CRC/control GEO sample"] += 1
            continue
        if srx and sample["srx"] and srx not in sample["srx"]:
            skipped["SRX mismatch with GEO"] += 1
            continue
        if samn and sample["biosample"] and samn not in sample["biosample"]:
            skipped["BioSample mismatch with GEO"] += 1
            continue
        if row.get("library_layout", "").strip().upper() != "PAIRED":
            skipped["not paired-end"] += 1
            continue
        if row.get("scientific_name", "").strip().lower() not in {"", "homo sapiens"}:
            skipped["not human"] += 1
            continue
        paths = split_semicolon(row.get("fastq_ftp"))
        sizes = split_semicolon(row.get("fastq_bytes"))
        md5s = split_semicolon(row.get("fastq_md5"))
        if len(paths) != 2:
            skipped["not exactly two ENA FASTQs"] += 1
            continue
        if sizes and len(sizes) != 2:
            skipped["FASTQ size metadata mismatch"] += 1
            continue
        if md5s and len(md5s) != 2:
            skipped["FASTQ checksum metadata mismatch"] += 1
            continue
        if run in seen_runs:
            raise ValueError(f"Duplicate run in ENA response: {run}")
        seen_runs.add(run)
        group = classify_group(sample["group"])
        prefix = f"{safe_name(sample['title'])}_{sample['gsm']}_{run}"
        dest_dir = output / group
        files = []
        for i, path in enumerate(paths):
            files.append({
                "url": http_fastq_url(path),
                "path": dest_dir / f"{prefix}_{i+1}.fastq.gz",
                "bytes": int(sizes[i]) if sizes else None,
                "md5": md5s[i].lower() if md5s else "",
            })
        planned.append({
            "gsm": sample["gsm"], "title": sample["title"],
            "group": group, "srx": srx, "samn": samn,
            "run": run, "files": files,
        })
    return sorted(planned, key=lambda r: (r["group"], r["gsm"], r["run"])), skipped


def write_manifest(path, planned):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["group", "gsm", "title", "srx", "biosample", "run", "mate", "url", "path", "bytes", "md5"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for record in planned:
            for i, file in enumerate(record["files"], 1):
                writer.writerow({
                    "group": record["group"], "gsm": record["gsm"],
                    "title": record["title"], "srx": record["srx"],
                    "biosample": record["samn"], "run": record["run"],
                    "mate": i, "url": file["url"], "path": file["path"],
                    "bytes": file["bytes"] if file["bytes"] is not None else "",
                    "md5": file["md5"],
                })


def file_md5(path):
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_valid(path, expected_size, expected_md5, verify_md5):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    if verify_md5 and expected_md5:
        return file_md5(path) == expected_md5
    return True


def download_file(file, attempts, verify_md5):
    destination = file["path"]
    tmp = Path(str(destination) + ".part")
    size, md5 = file["bytes"], file["md5"]
    destination.parent.mkdir(parents=True, exist_ok=True)

    if file_valid(destination, size, md5, verify_md5):
        return "existing"
    if destination.exists():
        destination.replace(tmp)
    for attempt in range(1, attempts + 1):
        try:
            offset = tmp.stat().st_size if tmp.exists() else 0
            if size is not None and offset > size:
                tmp.unlink()
                offset = 0
            if size is not None and offset == size:
                if verify_md5 and md5 and file_md5(tmp) != md5:
                    tmp.unlink()
                    raise IOError("Checksum mismatch on completed partial file")
                tmp.replace(destination)
                return "downloaded"
            headers = {"User-Agent": "GSE186007-downloader/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            req = Request(file["url"], headers=headers)
            with urlopen(req, timeout=90) as response:
                status = response.status
                if offset and status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise IOError(f"Unexpected Content-Range: {content_range}")
                    mode = "ab"
                elif status == 200:
                    # A server may not support Range requests; restart safely.
                    mode = "wb"
                else:
                    raise IOError(f"Unexpected HTTP status: {status}")
                with tmp.open(mode) as output:
                    while True:
                        chunk = response.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
            if size is not None and tmp.stat().st_size != size:
                raise IOError(f"Incomplete file: {tmp.stat().st_size} / {size} bytes")
            if verify_md5 and md5 and file_md5(tmp) != md5:
                tmp.unlink(missing_ok=True)
                raise IOError("Downloaded FASTQ checksum mismatch")
            tmp.replace(destination)
            return "downloaded"
        except (OSError, HTTPError) as exc:
            if attempt == attempts:
                raise RuntimeError(f"Failed to download {destination.name}: {exc}") from exc
            print(f"  retry {attempt}/{attempts - 1}: {destination.name}: {exc}", file=sys.stderr)
            time.sleep(min(30, 2 ** attempt))
    raise AssertionError("unreachable")


def download_pair(record, attempts, verify_md5):
    statuses = [download_file(f, attempts, verify_md5) for f in record["files"]]
    return record["run"], statuses


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("GSE186007_fastq"), help="Output directory")
    parser.add_argument("--workers", type=int, default=3, help="Number of paired runs downloaded concurrently")
    parser.add_argument("--retries", type=int, default=4, help="Attempts per FASTQ")
    parser.add_argument("--max-runs", type=int, default=None, help="Only first N runs (testing)")
    parser.add_argument("--dry-run", action="store_true", help="Create manifest without downloading reads")
    parser.add_argument("--verify-md5", action="store_true", help="Verify MD5 hashes even for existing FASTQs")
    args = parser.parse_args()
    if args.workers < 1 or args.retries < 1 or (args.max_runs is not None and args.max_runs < 1):
        parser.error("--workers, --retries and --max-runs must be positive")

    print("Fetching GEO sample annotations...", flush=True)
    geo = fetch_geo_samples()
    print("GEO group labels:", dict(Counter(s["group"] or "<missing>" for s in geo.values())), flush=True)
    print("Fetching ENA run records...", flush=True)
    ena = fetch_ena_runs()
    planned, skipped = plan_downloads(geo, ena, args.out)
    if args.max_runs is not None:
        planned = planned[: args.max_runs]
    manifest = args.out / "manifest.tsv"
    write_manifest(manifest, planned)
    print(f"GEO samples: {len(geo)} | ENA runs: {len(ena)}", flush=True)
    print(f"Selected paired-end runs: {len(planned)} from {len(set(x['gsm'] for x in planned))} samples", flush=True)
    print("By group (runs):", dict(Counter(x["group"] for x in planned)), flush=True)
    print("Excluded ENA runs:", dict(skipped), flush=True)
    total_bytes = sum(f["bytes"] or 0 for x in planned for f in x["files"])
    print(f"Reported FASTQ volume: {total_bytes / 1e9:.1f} GB | Manifest: {manifest}", flush=True)
    if not planned:
        raise SystemExit("No matching paired-end runs. Inspect GEO group labels and the ENA metadata.")
    if args.dry_run:
        return

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_pair, record, args.retries, args.verify_md5): record for record in planned}
        for idx, future in enumerate(as_completed(futures), 1):
            record = futures[future]
            try:
                run, statuses = future.result()
                print(f"[{idx}/{len(planned)}] {record['group']} {record['gsm']} {run}: {', '.join(statuses)}", flush=True)
            except Exception as exc:
                failures.append(record["run"])
                print(f"[{idx}/{len(planned)}] FAILED {record['run']}: {exc}", file=sys.stderr, flush=True)
    if failures:
        raise SystemExit(f"Failed {len(failures)} runs: {', '.join(failures)}. Re-run to resume.")
    print("All selected paired-end FASTQs downloaded successfully.", flush=True)


if __name__ == "__main__":
    main()
