#!/usr/bin/env python3
"""
geo_data_download.py

Downloads GEO Series Matrix files for a list of GSE datasets, parses the
expression/methylation matrix plus sample metadata, and pickles the result.

Generalized from a notebook originally written for GSE40279.

Usage:
    python geo_data_download.py

Just edit the GSE_LIST below (and RAW_DIR / PROCESSED_DIR if needed) and run.
"""
import re
import gzip
import pickle
import traceback
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse, unquote
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------

# List every GSE accession you want to fetch/process here.
GSE_LIST = [
    "GSE42861",
]

RAW_DIR = Path("/work/gr-fe/bryan/EpiHydra/data/01_raw")
PROCESSED_DIR = Path("/work/gr-fe/bryan/EpiHydra/data/02_processed")

# Network resilience: NCBI's FTP-over-HTTPS endpoint occasionally drops the
# TLS handshake (SSLEOFError) or resets connections. These settings retry
# transient failures with backoff instead of aborting the whole run.
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2  # doubles each attempt: 2s, 4s, 8s
REQUEST_TIMEOUT = (30, 300)  # (connect timeout, read timeout) in seconds
REQUEST_HEADERS = {
    "User-Agent": "curl/7.76.1",
    "Accept": "*/*",
}


# def _make_session() -> requests.Session:
#     """Build a requests Session with retry/backoff for transient errors."""
#     session = requests.Session()
#     retry = Retry(
#         total=MAX_RETRIES,
#         backoff_factor=RETRY_BACKOFF_SECONDS,
#         status_forcelist=[429, 500, 502, 503, 504],
#     )
#     adapter = HTTPAdapter(max_retries=retry)
#     session.mount("https://", adapter)
#     return session


# --------------------------------------------------------------------------
# HELPERS
# --------------------------------------------------------------------------
    
def series_matrix_url(gse: str) -> str:
    """Build the NCBI FTP URL for a GSE series matrix file.

    GEO buckets series into folders named after the accession with the
    last 3 digits replaced by 'nnn', e.g. GSE40279 -> GSE40nnn.
    """
    prefix = gse[:-3] + "nnn" 
    return (
        f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/matrix/"
        f"{gse}_series_matrix.txt.gz"
    )

def curl_download(url: str, filepath: Path) -> None:
    """Download a file using curl, with retries and validation."""

    filepath.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = filepath.with_name(filepath.name + ".part")

    if tmp_path.exists():
        tmp_path.unlink()

    cmd = [
        "curl",
        "-fL",
        "--retry", "5",
        "--retry-delay", "5",
        "--retry-connrefused",
        "--connect-timeout", "60",
        "--max-time", "7200",
        "--progress-bar",
        "-o", str(tmp_path),
        url,
    ]

    try:
        subprocess.run(cmd, check=True)

        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise ValueError("Downloaded file is empty.")

        # Validate compressed files
        if filepath.name.lower().endswith(".gz"):
            with gzip.open(tmp_path, "rb") as f:
                f.read(1024)

        tmp_path.rename(filepath)

        print(f"Successfully downloaded: {filepath}")

    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

def download_series_matrix(gse: str, filepath: Path) -> None:
    """Download the GEO series matrix, skipping existing files."""

    if filepath.exists() and filepath.stat().st_size > 0:
        print(f"{gse}: series matrix already exists, skipping download.")
        return

    url = series_matrix_url(gse)

    if gse == "GSE157131":
        url = url.replace(
            "GSE157131_series_matrix.txt.gz",
            "GSE157131-GPL21145_series_matrix.txt.gz"
        )

    print(f"{gse}: downloading series matrix...")
    curl_download(url, filepath)

def supplementary_url(gse: str) -> str:
    """Build the NCBI GEO supplementary directory URL."""

    prefix = gse[:-3] + "nnn"

    return (
        f"https://ftp.ncbi.nlm.nih.gov/geo/series/"
        f"{prefix}/{gse}/suppl/"
    )

def find_supplementary_beta(gse):
    """
    Find a suitable supplementary methylation matrix for a GEO series.

    Searches for filenames containing beta, normalised or normalized.
    Prioritises normalised beta files, then other normalised files,
    followed by beta files.
    """

    class HrefParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.hrefs = []

        def handle_starttag(self, tag, attrs):
            if tag.lower() == "a":
                for key, value in attrs:
                    if key.lower() == "href" and value:
                        self.hrefs.append(value)

    # Construct GEO supplementary directory URL
    prefix = gse[:-3] + "nnn"

    supp_url = (
        f"https://ftp.ncbi.nlm.nih.gov/geo/series/"
        f"{prefix}/{gse}/suppl/"
    )

    print(f"{gse}: searching supplementary files at {supp_url}")

    # Retrieve directory listing
    try:
        result = subprocess.run(
            [
                "curl",
                "-fLsS",
                "--connect-timeout", "60",
                "--max-time", "300",
                supp_url,
            ],
            capture_output=True,
            text=True,
            check=True,
        )

    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Could not retrieve supplementary directory for {gse}. "
            f"curl exit code: {e.returncode}. Error: {e.stderr}"
        )

    # Extract filenames from HTML listing
    parser = HrefParser()
    parser.feed(result.stdout)

    include_terms = ("beta", "normalised", "normalized")

    exclude_terms = (
        "detection", "pvalue", "p-value", "intensity",
        "methylated", "unmethylated", "annotation",
        "manifest", "control", "idat",
    )

    valid_extensions = (
        ".txt", ".txt.gz",
        ".tsv", ".tsv.gz",
        ".csv", ".csv.gz",
    )

    candidates = []

    for href in parser.hrefs:
        filename = unquote(href).split("/")[-1]
        lower = filename.lower()

        if not lower.endswith(valid_extensions):
            continue

        if any(term in lower for term in exclude_terms):
            continue

        if not any(term in lower for term in include_terms):
            continue

        # Rank candidate files
        if "beta" in lower and (
            "normalised" in lower or "normalized" in lower
        ):
            score = 100
        elif "normalised" in lower or "normalized" in lower:
            score = 80
        elif "beta" in lower:
            score = 60
        else:
            score = 0

        candidates.append({
            "score": score,
            "filename": filename,
            "url": urljoin(supp_url, href),
        })

    if not candidates:
        raise RuntimeError(
            f"No beta or normalised/normalized candidate files "
            f"found for {gse}."
        )

    candidates.sort(key=lambda x: x["score"], reverse=True)

    print(f"{gse}: supplementary candidates found:")

    for candidate in candidates:
        print(f"  Score {candidate['score']}: {candidate['filename']}")

    # Select highest-ranked candidate
    best_score = candidates[0]["score"]

    best_candidates = [
        candidate for candidate in candidates
        if candidate["score"] == best_score
    ]

    if len(best_candidates) > 1:
        raise RuntimeError(
            f"Multiple equally ranked supplementary files found "
            f"for {gse}: "
            f"{[x['filename'] for x in best_candidates]}. "
            f"Please select the correct file manually."
        )

    selected = best_candidates[0]

    print(
        f"{gse}: selected supplementary file: "
        f"{selected['filename']}"
    )

    return selected["url"]

def download_supplementary_beta(gse: str, directory: Path) -> Path:
    """Find and download supplementary beta values."""

    filename, url = find_supplementary_beta(gse)

    filepath = directory / filename

    if filepath.exists() and filepath.stat().st_size > 0:
        print(f"{gse}: supplementary beta file already exists, skipping.")
        return filepath

    print(f"{gse}: downloading supplementary beta values...")

    curl_download(url, filepath)

    return filepath

def parse_supplementary_beta(
    filepath: Path,
    sample_ids: list
) -> pd.DataFrame:
    """Parse supplementary beta values and align them with GEO sample IDs."""

    print(f"Parsing supplementary beta file: {filepath.name}")

    # Detect delimiter from the first line
    opener = gzip.open if filepath.name.lower().endswith(".gz") else open

    with opener(filepath, "rt", encoding="utf-8", errors="replace") as f:
        header = f.readline()

    delimiter = "," if header.count(",") > header.count("\t") else "\t"

    df = pd.read_csv(
        filepath,
        sep=delimiter,
        index_col=0,
        compression="infer",
        low_memory=False,
    )

    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)

    sample_ids = [str(s) for s in sample_ids]

    column_matches = sum(s in df.columns for s in sample_ids)
    index_matches = sum(s in df.index for s in sample_ids)

    if column_matches == 0 and index_matches == 0:
        raise ValueError(
            "Could not identify GEO sample IDs in supplementary beta file. "
            f"First columns: {list(df.columns[:5])}; "
            f"first index values: {list(df.index[:5])}"
        )

    if column_matches >= index_matches:
        # CpGs in rows, samples in columns
        expr = df

    else:
        # Samples in rows, CpGs in columns
        expr = df.T

    missing_samples = [
        s for s in sample_ids if s not in expr.columns
    ]

    if missing_samples:
        raise ValueError(
            f"{len(missing_samples)} GEO samples missing from beta file. "
            f"Examples: {missing_samples[:5]}"
        )

    # Preserve the metadata sample ordering
    expr = expr.loc[:, sample_ids]

    expr = expr.apply(pd.to_numeric, errors="coerce")

    print(
        f"Loaded supplementary methylation matrix: "
        f"{expr.shape[0]} CpGs x {expr.shape[1]} samples"
    )

    return expr

# def download_series_matrix(gse: str, filepath: Path) -> None:
#     """Download the series matrix file, skipping if it already exists."""
#     if filepath.exists() and filepath.stat().st_size > 0:
#         print(f"{gse}: file already exists at {filepath}, skipping download.")
#         return

#     filepath.parent.mkdir(parents=True, exist_ok=True)
#     url = series_matrix_url(gse)
#     if gse == 'GSE157131' : 
#         url = url.replace('GSE157131_series_matrix.txt.gz', 'GSE157131-GPL21145_series_matrix.txt.gzss')
#     tmp_path = filepath.with_suffix(filepath.suffix + ".part")

#     session = _make_session()
#     try:
#         response = session.get(url, headers=REQUEST_HEADERS, stream=True, timeout=REQUEST_TIMEOUT)
#         response.raise_for_status()

#         total_size = int(response.headers.get("content-length", 0))
#         downloaded = 0
#         bar_length = 40

#         with open(tmp_path, "wb") as f:
#             for chunk in response.iter_content(chunk_size=8192):
#                 f.write(chunk)
#                 downloaded += len(chunk)

#                 if total_size > 0:
#                     filled = int(bar_length * downloaded / total_size)
#                     bar = "█" * filled + "░" * (bar_length - filled)
#                     percent = downloaded / total_size * 100
#                     done_mb = downloaded / (1024 ** 2)
#                     total_mb = total_size / (1024 ** 2)
#                     print(
#                         f"\r{gse}: |{bar}| {percent:.1f}% "
#                         f"({done_mb:.1f}/{total_mb:.1f} MB)",
#                         end="",
#                         flush=True,
#                     )
#                 else:
#                     done_mb = downloaded / (1024 ** 2)
#                     print(f"\r{gse}: downloaded {done_mb:.1f} MB", end="", flush=True)

#         tmp_path.rename(filepath)
#         print(f"\nDownloaded to: {filepath}")

#     except Exception:
#         # Don't leave a half-written file behind to be mistaken for
#         # complete on a future run.
#         if tmp_path.exists():
#             tmp_path.unlink()
#         raise
#     finally:
#         session.close()


def parse_expression_matrix(filepath: Path) -> pd.DataFrame:
    """Read the actual data table (probes x samples) from the series matrix."""
    return pd.read_csv(filepath, sep="\t", comment="!", index_col=0, compression="gzip")


# Characteristic names that hold a chronological age. The trailing boundary
# stops this matching derived fields whose names merely begin with "age",
# such as "ageaccelerationresidual" or "ageaccelerationvscontrols". Names
# that merely contain "age" elsewhere, such as "dnamage", never match since
# the pattern is anchored at the start.
AGE_FIELD_RE = re.compile(r"^age($|[\s_\-(.:])", re.IGNORECASE)

# Value of a numeric characteristic, allowing a sign and exponent.
NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def normalise_field_name(name: str) -> str:
    """Turn a characteristic label into a plain lower-case key."""
    name = name.strip().strip('"').lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def parse_age_value(text: str, field: str) -> float:
    """Return an age in years, converting months, weeks and days.

    Returns NaN when no number is present, which covers entries such as
    "age: NA" or a blank field.
    """
    match = NUMBER_RE.search(text)
    if not match:
        return float("nan")
    value = float(match.group(0))
    if re.search(r"\bmonth", field, re.IGNORECASE):
        return round(value / 12, 3)
    if re.search(r"\bweek", field, re.IGNORECASE):
        return round(value / 52, 3)
    if re.search(r"\bday", field, re.IGNORECASE):
        return round(value / 365, 3)
    return value


def split_characteristic(entry: str):
    """Split one sample's "name: value" entry into (name, value).

    Returns (None, raw) when the entry carries no name, which happens when a
    sample's field is blank or malformed.
    """
    entry = entry.strip().strip('"').strip()
    if ":" not in entry:
        return None, entry
    name, value = entry.split(":", 1)
    return name.strip(), value.strip()


def parse_metadata(filepath: Path) -> dict:
    """Parse the '!'-prefixed metadata header lines into a flat dict.

    Ordinary header lines are kept as raw tab-joined strings. Each
    Sample_characteristics_ch1 line is stored instead as a list with one
    entry per sample, keyed by that line's own characteristic name, so a
    series carrying several characteristics (age, gender, hivstatus,
    dnamage, and so on) keeps them all rather than collapsing them onto one
    key. Age fields are converted to years as floats; every other field is
    kept as text.

    A series that repeats a characteristic name across lines gets the second
    and later ones suffixed (`age_2`), so nothing is silently overwritten.
    """
    metadata = {}

    with gzip.open(filepath, "rt") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
            if not line.startswith("!"):
                continue

            line = line.rstrip("\n").lstrip("!")
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue

            key, value = parts

            if key != "Sample_characteristics_ch1":
                metadata[key] = value.strip().strip('"')
                continue

            entries = [split_characteristic(e) for e in value.split("\t")]

            # Name the line after the first sample that actually carries a
            # label; some series leave the first few samples blank.
            field = next((name for name, _ in entries if name), None)
            if field is None:
                continue
            field_key = normalise_field_name(field)

            if AGE_FIELD_RE.match(field):
                values = [
                    parse_age_value(raw, name or field)
                    for name, raw in entries
                ]
            else:
                values = [raw for _, raw in entries]

            if field_key in metadata:
                suffix = 2
                while f"{field_key}_{suffix}" in metadata:
                    suffix += 1
                field_key = f"{field_key}_{suffix}"

            metadata[field_key] = values

    return metadata


# Sample-level characteristics copied into the metadata table, with the type
# each is cast to. Add a row here to pull another field through.
META_FIELDS = (
    ("age", np.float32),
    ("gender", str),
    ("sex", str),
    ("tissue", str),
    ("disease_state", str),
    ("smoking_status", str),
)


def build_meta_df(metadata: dict) -> pd.DataFrame:
    """Build the sample-level metadata DataFrame.

    Only pulls fields that are present. A field the series does not carry is
    skipped with a note rather than raising, so the script degrades
    gracefully across differing GSEs.
    """
    idx = [i.replace('"', "") for i in metadata["Sample_geo_accession"].split("\t")]
    organism = [i.replace('"', "") for i in metadata["Sample_organism_ch1"].split("\t")]
    platform = [i.replace('"', "") for i in metadata["Sample_platform_id"].split("\t")]

    data = {
        "ID": idx,
        "Organism": organism,
        "platform": platform,
    }

    for field, caster in META_FIELDS:
        if field not in metadata:
            print(f"  note: metadata field '{field}' not found, skipping column.")
            continue

        values = metadata[field]
        if not isinstance(values, list):
            # A non-characteristic header line that happens to share the name.
            values = values.split("\t")

        if len(values) != len(idx):
            print(
                f"  warning: field '{field}' has {len(values)} values for "
                f"{len(idx)} samples, skipping column."
            )
            continue

        try:
            data[field] = [caster(v) for v in values]
        except (ValueError, TypeError):
            # Fall back to raw values if casting fails.
            data[field] = values

    meta = pd.DataFrame(data)

    for field, _ in META_FIELDS:
        if field in meta.columns and meta[field].dtype == object:
            meta[field] = meta[field].str.strip()

    if "age" in meta.columns:
        n_missing = int(meta["age"].isna().sum())
        if n_missing:
            print(f"  note: age missing for {n_missing} of {len(meta)} samples.")

    characteristics = [k for k, v in metadata.items() if isinstance(v, list)]
    print(f"  characteristics found: {', '.join(characteristics)}")

    return meta


def impute_missing_median(expr: pd.DataFrame) -> pd.DataFrame:
    """Median-impute missing values, per CpG (row), across samples.

    Any CpG site with a missing value gets that value replaced by the
    median of the non-missing values for that same CpG across all samples.
    A CpG that is missing for every sample has no median to impute with and
    is left as NaN (reported so it can be reviewed/dropped separately).
    """
    n_missing_before = expr.isna().sum().sum()
    if n_missing_before == 0:
        print("  no missing values found, skipping imputation.")
        return expr

    row_medians = expr.median(axis=1, skipna=True)
    # Note: DataFrame.fillna(Series) aligns the Series on *columns*, not
    # rows, so filling per-CpG (per-row) requires transposing, filling
    # (which then aligns row_medians against the transposed columns, i.e.
    # the original CpG index), and transposing back.
    expr_imputed = expr.T.fillna(row_medians).T

    n_missing_after = expr_imputed.isna().sum().sum()
    n_unfillable = expr_imputed.isna().any(axis=1).sum()

    print(
        f"  median imputation: {n_missing_before} missing values found, "
        f"{n_missing_before - n_missing_after} imputed."
    )
    if n_unfillable:
        print(
            f"  warning: {n_unfillable} CpG site(s) missing for ALL samples "
            f"could not be imputed and remain NaN."
        )

    return expr_imputed


def process_gse(gse: str) -> None:
    print(f"\n=== Processing {gse} ===")

    raw_directory = RAW_DIR / gse

    raw_filepath = raw_directory / f"{gse}_series_matrix.txt.gz"

    processed_filepath = PROCESSED_DIR / gse / "methylation.pkl"

    if processed_filepath.exists():
        print(
            f"{gse}: processed pickle already exists at "
            f"{processed_filepath}, skipping entirely."
        )
        return

    # Download series matrix
    download_series_matrix(gse, raw_filepath)

    # Parse metadata from the series matrix
    metadata = parse_metadata(raw_filepath)
    meta = build_meta_df(metadata)

    # Decide where to obtain methylation measurements
    threshold = 10 * 1024 * 1024

    matrix_size = raw_filepath.stat().st_size

    print(
        f"{gse}: series matrix size = "
        f"{matrix_size / (1024**2):.2f} MB"
    )

    if matrix_size < threshold:

        print(
            f"{gse}: series matrix below 10 MB. "
            "Searching for supplementary beta values."
        )

        beta_filepath = download_supplementary_beta(
            gse,
            raw_directory,
        )

        expr = parse_supplementary_beta(
            beta_filepath,
            meta["ID"].tolist(),
        )

    else:

        print(
            f"{gse}: series matrix above 10 MB. "
            "Using series matrix methylation data."
        )

        df = parse_expression_matrix(raw_filepath)

        expr = df.loc[:, meta["ID"]]

    # Existing processing
    #expr = impute_missing_median(expr)

    processed_filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(processed_filepath, "wb") as file:
        pickle.dump(
            {
                "meta": meta,
                "CpG": expr,
            },
            file,
        )

    print(
        f"{gse}: saved processed data to {processed_filepath}"
    )


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

def main():
    succeeded = []
    failed = []

    for gse in GSE_LIST:
        try:
            process_gse(gse)
            succeeded.append(gse)
        except Exception as e:
            print(f"\n{gse}: FAILED — {type(e).__name__}: {e}")
            traceback.print_exc()
            failed.append(gse)
            continue

    print("\n=== Summary ===")
    print(f"Succeeded ({len(succeeded)}): {succeeded}")
    if failed:
        print(f"Failed ({len(failed)}): {failed}")
        print("Re-run the script to retry only the failed datasets "
              "(completed ones are skipped automatically).")


if __name__ == "__main__":
    main()