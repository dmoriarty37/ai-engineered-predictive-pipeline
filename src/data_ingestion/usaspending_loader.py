"""
usaspending_loader.py — Download and parse USASpending.gov contract award data.

Two modes:
  1. Bulk download: pre-downloaded CSV files in data/raw/usaspending/
  2. API mode: fetch awards via the USASpending API (v2)

Produces a normalized DataFrame:
    recipient_name, award_date, award_amount, naics_code, award_id
"""

import io
import time
import zipfile
import requests
import pandas as pd
from pathlib import Path
from typing import Optional

from src.config import CFG

# ---------------------------------------------------------------------------
# USASpending API constants
# ---------------------------------------------------------------------------

_API_BASE = "https://api.usaspending.gov/api/v2"
_AWARDS_ENDPOINT = f"{_API_BASE}/search/spending_by_award/"

# NAICS codes for key sectors (defense, aerospace, health, energy, infrastructure)
_DEFAULT_NAICS = [
    "336411",  # Aircraft manufacturing
    "336412",  # Aircraft engine/parts
    "332992",  # Small arms/ammunition
    "334511",  # Search/nav/guidance instruments
    "541712",  # R&D in physical sciences (defense-adjacent)
    "621111",  # Physicians / medical
    "325412",  # Pharmaceutical
    "211120",  # Crude petroleum extraction
    "237310",  # Highway/street construction
    "237110",  # Water/sewer line construction
]

# ---------------------------------------------------------------------------
# Bulk file loader (preferred — avoids rate limits)
# ---------------------------------------------------------------------------

def load_contracts_from_csv(directory: Optional[str] = None) -> pd.DataFrame:
    """
    Load USASpending contract CSVs from a local directory.

    Download bulk files from:
      https://www.usaspending.gov/download_center/award_data_archive

    Files are typically named like:
      FY2020_All_Contracts_Full_20240101.csv.zip
    """
    raw_dir = Path(directory or CFG["paths"]["raw_usaspending"])
    files = list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.csv.zip"))

    if not files:
        raise FileNotFoundError(
            f"No USASpending CSV files found in {raw_dir}.\n"
            "Download from https://www.usaspending.gov/download_center/award_data_archive"
        )

    frames = []
    for fpath in sorted(files):
        print(f"Loading {fpath.name}...")
        try:
            if fpath.suffix == ".zip":
                with zipfile.ZipFile(fpath) as zf:
                    csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
                    for csv_name in csv_names:
                        with zf.open(csv_name) as f:
                            chunk = _parse_usaspending_csv(io.TextIOWrapper(f))
                            frames.append(chunk)
            else:
                frames.append(_parse_usaspending_csv(fpath))
        except Exception as e:
            print(f"  Warning: could not parse {fpath.name}: {e}")

    if not frames:
        raise ValueError("No valid data parsed from USASpending files.")

    df = pd.concat(frames, ignore_index=True)
    df = _filter_date_range(df)
    return df.sort_values("award_date").reset_index(drop=True)


def _parse_usaspending_csv(path_or_buffer) -> pd.DataFrame:
    """
    Read a USASpending contract CSV and extract key columns.

    USASpending bulk files have many columns; we select the relevant subset.
    Column names may vary across fiscal year exports — we handle both conventions.
    """
    # Read with low_memory=False to avoid mixed-type warnings on large files
    raw = pd.read_csv(path_or_buffer, low_memory=False, encoding="utf-8-sig")
    raw.columns = [c.strip().lower().replace(" ", "_") for c in raw.columns]

    # Column aliases across different USASpending export versions
    col_candidates = {
        "recipient_name": [
            "recipient_name", "awardee_or_recipient_legal_entity_name",
            "recipient_legal_entity_name",
        ],
        "award_date": [
            "action_date", "period_of_performance_start_date",
            "award_base_action_date",
        ],
        "award_amount": [
            "federal_action_obligation", "total_obligated_amount",
            "award_amount",
        ],
        "naics_code": [
            "naics_code", "naics", "principal_naics_code",
        ],
        "award_id": [
            "award_id_piid", "piid", "contract_award_unique_key", "award_id",
        ],
        "award_type": [
            "award_type", "contract_award_type",
        ],
    }

    out = {}
    for canonical, candidates in col_candidates.items():
        for cand in candidates:
            if cand in raw.columns:
                out[canonical] = raw[cand]
                break
        else:
            out[canonical] = pd.NA

    df = pd.DataFrame(out)

    # Filter to contracts only (exclude grants, loans, etc.)
    if "award_type" in df.columns and df["award_type"].notna().any():
        contract_types = {"A", "B", "C", "D"}  # FPDS contract type codes
        df = df[
            df["award_type"].astype(str).str[:1].isin(contract_types)
            | df["award_type"].astype(str).str.lower().str.contains("contract", na=False)
        ]

    df["award_date"] = pd.to_datetime(df["award_date"], errors="coerce")
    df["award_amount"] = pd.to_numeric(df["award_amount"], errors="coerce")
    df["naics_code"] = df["naics_code"].astype(str).str[:6]
    df["recipient_name"] = df["recipient_name"].astype(str).str.strip().str.upper()

    return df.dropna(subset=["recipient_name", "award_date"]).copy()


def _filter_date_range(df: pd.DataFrame) -> pd.DataFrame:
    start = pd.Timestamp(CFG["dates"]["start"])
    end   = pd.Timestamp(CFG["dates"]["end"])
    return df[(df["award_date"] >= start) & (df["award_date"] <= end)].copy()


# ---------------------------------------------------------------------------
# API mode (for targeted queries — subject to rate limits)
# ---------------------------------------------------------------------------

def fetch_contracts_api(
    start: str,
    end: str,
    min_amount: float = 10_000_000,
    naics_codes: Optional[list] = None,
    max_pages: int = 50,
) -> pd.DataFrame:
    """
    Fetch contract awards via the USASpending v2 Awards Search API.

    Args:
        start: Start date YYYY-MM-DD
        end:   End date YYYY-MM-DD
        min_amount: Minimum award value in USD
        naics_codes: List of 6-digit NAICS codes to filter (None = all)
        max_pages: Safety limit on pagination

    Returns normalized DataFrame with the same schema as load_contracts_from_csv.
    """
    naics = naics_codes or _DEFAULT_NAICS

    payload = {
        "filters": {
            "award_type_codes": ["A", "B", "C", "D"],
            "time_period": [{"start_date": start, "end_date": end}],
            "naics_codes": naics,
        },
        "fields": [
            "Award ID", "Recipient Name", "Action Date",
            "Award Amount", "NAICS Code",
        ],
        "sort": "Action Date",
        "order": "asc",
        "limit": 100,
        "page": 1,
    }

    records = []
    for page in range(1, max_pages + 1):
        payload["page"] = page
        try:
            resp = requests.post(_AWARDS_ENDPOINT, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            print(f"API error on page {page}: {e}")
            break

        results = data.get("results", [])
        if not results:
            break

        records.extend(results)
        print(f"  Fetched page {page}: {len(results)} records (total: {len(records)})")

        if not data.get("hasNext", False):
            break

        time.sleep(0.5)  # Be polite to the API

    if not records:
        return pd.DataFrame(columns=["recipient_name", "award_date", "award_amount",
                                     "naics_code", "award_id"])

    df = pd.DataFrame(records)
    df = df.rename(columns={
        "Award ID":       "award_id",
        "Recipient Name": "recipient_name",
        "Action Date":    "award_date",
        "Award Amount":   "award_amount",
        "NAICS Code":     "naics_code",
    })
    df["award_date"]   = pd.to_datetime(df["award_date"], errors="coerce")
    df["award_amount"] = pd.to_numeric(df["award_amount"], errors="coerce")
    df["recipient_name"] = df["recipient_name"].astype(str).str.strip().str.upper()
    df = df[df["award_amount"] >= min_amount]

    return df.sort_values("award_date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Aggregate to issuer-day level (for event study)
# ---------------------------------------------------------------------------

def aggregate_by_recipient_day(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse individual contract actions to one row per (recipient, award_date),
    summing award_amount. Useful for event study windows.
    """
    return (
        df.groupby(["recipient_name", "award_date"], as_index=False)
        .agg(total_award=("award_amount", "sum"), num_awards=("award_id", "count"))
        .sort_values("award_date")
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    raw_dir = CFG["paths"]["raw_usaspending"]
    if list(Path(raw_dir).glob("*.csv*")):
        df = load_contracts_from_csv()
        print(f"Loaded {len(df):,} contract actions")
        print(df.dtypes)
        print(df.head())
    else:
        print("No bulk files found — testing API for a small date range...")
        df = fetch_contracts_api(
            start="2024-01-01",
            end="2024-01-31",
            min_amount=50_000_000,
            max_pages=2,
        )
        print(f"Fetched {len(df):,} rows via API")
        print(df.head())
