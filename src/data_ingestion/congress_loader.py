"""
congress_loader.py — Download and parse congressional trading data.

Primary sources (no API key required):
  Senate: efdsearch.senate.gov — official Senate PTR search API
  House:  disclosures-clerk.house.gov — official House PTR search

Both sources are scraped directly from government websites, respecting
rate limits. Results are cached as JSON files in data/raw/congress/.

Normalized output schema:
    politician, chamber, ticker, trans_date, disclosure_date,
    transaction_type, amount_range, owner, asset_description
"""

import re
import io
import json
import time
import requests
import pandas as pd
from pathlib import Path
from typing import Optional

from src.config import CFG

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*",
}

_PURCHASE_RE = re.compile(r"\bpurchase\b|\bbuy\b|\bacquisition\b", re.IGNORECASE)
_SELL_RE     = re.compile(r"\bsale\b|\bsell\b|\bsold\b",           re.IGNORECASE)

_BOND_RE = re.compile(
    r"bond|note|treasury|municipal|muni|preferred\s+stock|option|warrant|"
    r"crypto|bitcoin|fund|etf|reit|trust|commodity|future|certificate",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Senate data — efdsearch.senate.gov
# ---------------------------------------------------------------------------

_SENATE_SEARCH_URL   = "https://efdsearch.senate.gov/search/report/data/"
_SENATE_LANDING_URL  = "https://efdsearch.senate.gov/search/"
_SENATE_AGREE_URL    = "https://efdsearch.senate.gov/search/home/"
_SENATE_PTR_BASE     = "https://efdsearch.senate.gov"


def _get_senate_session() -> tuple[requests.Session, str]:
    """Create an authenticated session for efdsearch.senate.gov."""
    session = requests.Session()
    session.headers.update(_HEADERS)

    # Get CSRF token
    r = session.get(_SENATE_LANDING_URL, timeout=15)
    r.raise_for_status()
    m = re.search(r'name="csrfmiddlewaretoken" value="([\w]+)"', r.text)
    if not m:
        raise RuntimeError("Could not find CSRF token on Senate search page")
    csrf = m.group(1)

    # Accept the prohibition agreement (required by the site)
    session.post(
        _SENATE_AGREE_URL,
        data={"csrfmiddlewaretoken": csrf, "prohibition_agreement": "1"},
        headers={"Referer": _SENATE_LANDING_URL},
        timeout=10,
    )
    return session, csrf


def _search_senate_ptrs(
    session: requests.Session,
    csrf: str,
    start_date: str,
    end_date: str,
) -> list[dict]:
    """
    Search for all Senate PTR filings in a date range.

    Returns list of dicts with: senator, disclosure_date, ptr_url
    """
    all_records = []
    page_start  = 0
    page_size   = 100

    while True:
        payload = {
            "draw":               str(len(all_records) // page_size + 1),
            "start":              str(page_start),
            "length":             str(page_size),
            "report_types":       "[11]",       # 11 = Periodic Transaction Report
            "submitted_start_date": f"{start_date} 00:00:00",
            "submitted_end_date":   f"{end_date} 23:59:59",
            "csrfmiddlewaretoken":  csrf,
        }
        r = session.post(
            _SENATE_SEARCH_URL,
            data=payload,
            headers={
                "Referer":           _SENATE_LANDING_URL,
                "X-Requested-With":  "XMLHttpRequest",
                "Content-Type":      "application/x-www-form-urlencoded; charset=UTF-8",
            },
            timeout=20,
        )
        r.raise_for_status()
        result      = r.json()
        batch       = result.get("data", [])
        total       = result.get("recordsTotal", 0)

        for row in batch:
            # row = [first_name, last_name, office, link_html, date_filed]
            ptr_link_m = re.search(r'href="(/search/view/ptr/[^"]+)"', row[3])
            if not ptr_link_m:
                continue
            all_records.append({
                "senator":          f"{row[0]} {row[1]}".strip(),
                "disclosure_date":  row[4],
                "ptr_url":          _SENATE_PTR_BASE + ptr_link_m.group(1),
            })

        page_start += len(batch)
        if page_start >= total or not batch:
            break

        time.sleep(0.3)

    return all_records


def _parse_ptr_page(
    session: requests.Session,
    ptr_meta: dict,
    retries: int = 2,
) -> list[dict]:
    """
    Fetch a single PTR filing page and extract its transactions.
    Retries on timeout. Returns list of transaction dicts.
    """
    for attempt in range(retries + 1):
        try:
            r = session.get(
                ptr_meta["ptr_url"],
                headers={"Referer": _SENATE_LANDING_URL},
                timeout=25,
            )
            if r.status_code != 200:
                return []
            break
        except requests.exceptions.Timeout:
            if attempt < retries:
                time.sleep(2)
                continue
            return []
        except Exception:
            return []

    # Parse the transaction table with pandas (use StringIO to avoid FutureWarning)
    try:
        tables = pd.read_html(io.StringIO(r.text))
    except Exception:
        return []

    if not tables:
        return []

    # The first table is the transaction table
    df = tables[0]
    df.columns = [str(c).lower().strip().replace(" ", "_") for c in df.columns]

    rows = []
    for _, row in df.iterrows():
        rows.append({
            "senator":           ptr_meta["senator"],
            "disclosure_date":   ptr_meta["disclosure_date"],
            "transaction_date":  str(row.get("transaction_date", "")),
            "owner":             str(row.get("owner", "")),
            "ticker":            str(row.get("ticker", "")),
            "asset_description": str(row.get("asset_name", row.get("asset_description", ""))),
            "asset_type":        str(row.get("asset_type", "")),
            "type":              str(row.get("type", "")),
            "amount":            str(row.get("amount", "")),
        })
    return rows


def fetch_senate_trades(
    start_year: int,
    end_year: int,
    cache_path: Optional[Path] = None,
    rate_limit: float = 0.35,
) -> list[dict]:
    """
    Scrape all Senate PTR filings between start_year and end_year inclusive.

    Uses per-year checkpoint files so partial runs are never lost.
    Full cache is merged and saved to cache_path when all years complete.
    Returns a flat list of transaction dicts.
    """
    # Full cache hit
    if cache_path and cache_path.exists() and cache_path.stat().st_size > 1000:
        print(f"  Loading cached Senate data from {cache_path.name}")
        with open(cache_path, "r") as f:
            return json.load(f)

    print(f"  Fetching Senate PTR filings {start_year}–{end_year} from efdsearch.senate.gov ...")
    cache_dir      = cache_path.parent if cache_path else Path(".")
    all_transactions: list[dict] = []
    session, csrf  = _get_senate_session()

    for year in range(start_year, end_year + 1):
        year_cache = cache_dir / f"senate_{year}_cache.json"

        # Per-year cache hit
        if year_cache.exists() and year_cache.stat().st_size > 10:
            with open(year_cache, "r") as f:
                year_txns = json.load(f)
            print(f"    {year}: loaded {len(year_txns):,} transactions from cache")
            all_transactions.extend(year_txns)
            continue

        start_dt = f"01/01/{year}"
        end_dt   = f"12/31/{year}"
        print(f"    Searching {year}...", end=" ", flush=True)

        try:
            ptr_list = _search_senate_ptrs(session, csrf, start_dt, end_dt)
        except Exception as e:
            print(f"search failed ({e}), skipping {year}")
            continue

        print(f"{len(ptr_list)} filings", flush=True)

        year_txns = []
        for i, ptr_meta in enumerate(ptr_list):
            txns = _parse_ptr_page(session, ptr_meta)
            year_txns.extend(txns)
            time.sleep(rate_limit)
            if (i + 1) % 25 == 0:
                print(f"      {i+1}/{len(ptr_list)} filings, {len(year_txns)} txns", flush=True)

        # Save per-year checkpoint immediately
        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(year_cache, "w") as f:
            json.dump(year_txns, f)
        print(f"    {year}: {len(year_txns):,} transactions → saved to {year_cache.name}")
        all_transactions.extend(year_txns)

    print(f"  Total Senate transactions: {len(all_transactions):,}")

    # Merge all years into the main cache
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(all_transactions, f)
        print(f"  Full cache saved → {cache_path}")

    return all_transactions


def _parse_senate_transactions(raw: list[dict]) -> pd.DataFrame:
    """Convert raw transaction dicts to a normalized DataFrame."""
    if not raw:
        return pd.DataFrame()

    df = pd.DataFrame(raw)
    df = df.rename(columns={
        "senator":           "politician",
        "transaction_date":  "trans_date_raw",
        "disclosure_date":   "disclosure_raw",
        "type":              "transaction_type",
        "amount":            "amount_range",
        "asset_description": "asset_description",
    })
    df["chamber"] = "Senate"
    return df


# ---------------------------------------------------------------------------
# House data — disclosures-clerk.house.gov
# ---------------------------------------------------------------------------

_HOUSE_SEARCH_URL  = "https://disclosures-clerk.house.gov/FinancialDisclosure/ViewMemberSearchResult"
_HOUSE_LANDING_URL = "https://disclosures-clerk.house.gov/FinancialDisclosure"
_HOUSE_PTR_BASE    = "https://disclosures-clerk.house.gov"


def _search_house_ptrs(
    session: requests.Session,
    year: int,
) -> list[dict]:
    """
    Search for House PTR filings for a given year.
    Returns list of dicts with: representative, disclosure_date, ptr_url
    Parses HTML directly to avoid pd.read_html deprecation issues.
    """
    r = session.post(
        _HOUSE_SEARCH_URL,
        data={
            "LastName":   "",
            "FirstName":  "",
            "FilingYear": str(year),
            "State":      "",
            "District":   "",
            "FilerType":  "F",     # F = Member
            "FilingType": "P",     # P = Periodic Transaction Report
            "submitted":  "search",
        },
        headers={
            "Referer":      _HOUSE_LANDING_URL,
            "Content-Type": "application/x-www-form-urlencoded",
        },
        timeout=30,
    )
    if r.status_code != 200:
        return []

    # Parse each <tr> row to extract name, date, and PDF link together
    # Row pattern: ...>Last, First</...  ...>MM/DD/YYYY</...  ..href="...ptr-pdfs/YYYY/DOCID.pdf"...
    _ROW_RE = re.compile(
        r'<tr[^>]*>.*?'
        r'<td[^>]*>\s*([^<]{3,60})</td>.*?'   # name
        r'<td[^>]*>\s*(\d{2}/\d{2}/\d{4})\s*</td>.*?'  # date
        r'href="([^"]*ptr-pdfs/[^"]+\.pdf)"',  # PDF link
        re.DOTALL | re.IGNORECASE,
    )

    records = []
    for m in _ROW_RE.finditer(r.text):
        name, date_filed, pdf_path = m.groups()
        name = name.strip()
        # Convert "Last, First" → "First Last"
        if "," in name:
            parts = name.split(",", 1)
            name = f"{parts[1].strip()} {parts[0].strip()}"
        records.append({
            "representative":  name,
            "disclosure_date": date_filed,
            "ptr_url":         _HOUSE_PTR_BASE + "/" + pdf_path.lstrip("/"),
        })

    return records


def _parse_house_pdf(session: requests.Session, ptr_url: str,
                     representative: str, disclosure_date: str,
                     retries: int = 2) -> list[dict]:
    """
    Download a single House PTR PDF and extract transaction rows.
    Uses pdfplumber for text extraction.
    """
    try:
        import pdfplumber
        import io as _io
    except ImportError:
        return []

    for attempt in range(retries + 1):
        try:
            r = session.get(ptr_url, timeout=25)
            if r.status_code != 200 or b'%PDF' not in r.content[:10]:
                return []
            break
        except requests.exceptions.Timeout:
            if attempt < retries:
                time.sleep(2)
            else:
                return []
        except Exception:
            return []

    # Regex to match transaction rows in extracted PDF text.
    # Format: OWNER_CODE  Asset Name (TICKER) [ST]  P/S  MM/DD/YYYY  MM/DD/YYYY  $amount
    _TXN_RE = re.compile(
        r'(?:SP|JT|OL|DC|OP|[A-Z]{2})?\s*'   # owner code (optional)
        r'.+?\(([A-Z0-9\.\-]{1,6})\)'          # ticker in parens
        r'\s*\[ST\]'                            # stock type tag
        r'\s+(P|S|Purchase|Sale|Buy|Sell)'      # transaction type
        r'\s+(\d{1,2}/\d{1,2}/\d{4})'          # transaction date
        r'\s+(\d{1,2}/\d{1,2}/\d{4})',         # notification/disclosure date
        re.IGNORECASE,
    )

    rows = []
    try:
        with pdfplumber.open(_io.BytesIO(r.content)) as pdf:
            full_text = "\n".join(
                p.extract_text() or "" for p in pdf.pages
            )
    except Exception:
        return []

    for m in _TXN_RE.finditer(full_text):
        ticker, txn_type, tran_date, notif_date = m.groups()
        rows.append({
            "politician":        representative,
            "disclosure_date":   notif_date,       # notification date = disclosure
            "transaction_date":  tran_date,
            "ticker":            ticker.upper(),
            "type":              txn_type,
            "amount":            "",
            "owner":             "",
            "asset_description": "",
            "asset_type":        "Stock",
        })
    return rows


def fetch_house_trades(
    start_year: int,
    end_year: int,
    cache_path: Optional[Path] = None,
    rate_limit: float = 0.4,
) -> list[dict]:
    """
    Scrape all House PTR filings from disclosures-clerk.house.gov.

    Downloads individual PTR PDFs and extracts transaction rows via pdfplumber.
    Uses per-year checkpoint files so partial runs are never lost.
    """
    try:
        import pdfplumber  # noqa — just check it's available
    except ImportError:
        print("  pdfplumber not installed. Run: pip install pdfplumber")
        return []

    if cache_path and cache_path.exists() and cache_path.stat().st_size > 1000:
        print(f"  Loading cached House data from {cache_path.name}")
        with open(cache_path, "r") as f:
            return json.load(f)

    print(f"  Fetching House PTR filings {start_year}–{end_year} "
          f"from disclosures-clerk.house.gov ...")
    cache_dir = cache_path.parent if cache_path else Path(".")

    session = requests.Session()
    session.headers.update(_HEADERS)
    session.get(_HOUSE_LANDING_URL, timeout=10)   # warm up session/cookies

    all_transactions: list[dict] = []

    for year in range(start_year, end_year + 1):
        year_cache = cache_dir / f"house_{year}_cache.json"

        if year_cache.exists() and year_cache.stat().st_size > 10:
            with open(year_cache, "r") as f:
                year_txns = json.load(f)
            print(f"    {year}: loaded {len(year_txns):,} transactions from cache")
            all_transactions.extend(year_txns)
            continue

        print(f"    Searching {year}...", end=" ", flush=True)
        ptr_list = _search_house_ptrs(session, year)
        print(f"{len(ptr_list)} filings", flush=True)

        year_txns = []
        for i, meta in enumerate(ptr_list):
            if not meta.get("ptr_url"):
                continue
            txns = _parse_house_pdf(
                session,
                meta["ptr_url"],
                meta["representative"],
                meta["disclosure_date"],
            )
            year_txns.extend(txns)
            time.sleep(rate_limit)
            if (i + 1) % 50 == 0:
                print(f"      {i+1}/{len(ptr_list)} filings, "
                      f"{len(year_txns)} txns so far", flush=True)

        cache_dir.mkdir(parents=True, exist_ok=True)
        with open(year_cache, "w") as f:
            json.dump(year_txns, f)
        print(f"    {year}: {len(year_txns):,} transactions → {year_cache.name}")
        all_transactions.extend(year_txns)

    print(f"  Total House transactions: {len(all_transactions):,}")
    if cache_path and all_transactions:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(all_transactions, f)
        print(f"  Full cache saved → {cache_path}")

    return all_transactions


# ---------------------------------------------------------------------------
# Normalize raw transaction data
# ---------------------------------------------------------------------------

def _extract_ticker(raw_val: str) -> str:
    """
    Extract a clean ticker symbol.
    Senate data embeds HTML: <A HREF="...Q?S=AAPL">AAPL</A>
    """
    s = str(raw_val).strip()
    # URL param: Q?S=AAPL
    m = re.search(r"[?&]s=([A-Z0-9\.\-]{1,10})", s, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # HTML inner text: >AAPL</A>
    m = re.search(r">([A-Z0-9\.\-]{1,10})<", s, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # Plain text
    plain = re.sub(r"[:\-][A-Z]{2,3}$", "", s.upper().strip())
    return plain if plain not in {"NAN", "NONE", "--", "N/A", "", "TICKER"} else ""


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and normalize raw DataFrame into the canonical output schema.
    """
    if df.empty:
        return df

    # Parse dates
    df["trans_date"]      = pd.to_datetime(df["trans_date_raw"],  errors="coerce")
    df["disclosure_date"] = pd.to_datetime(df["disclosure_raw"],  errors="coerce")

    # Fill missing disclosure_date with trans_date + 45d (STOCK Act maximum)
    missing_disc = df["disclosure_date"].isna()
    if missing_disc.any():
        df.loc[missing_disc, "disclosure_date"] = (
            df.loc[missing_disc, "trans_date"] + pd.Timedelta(days=45)
        )

    # Extract ticker
    df["ticker"] = df["ticker"].apply(_extract_ticker).replace("", pd.NA)

    # Politician name
    df["politician"] = df["politician"].astype(str).str.strip().str.title()

    # Filter: remove non-equity asset types
    df = df[~df["asset_type"].astype(str).str.contains(_BOND_RE, na=False)].copy()
    # House Clerk asset codes: keep common stock (ST); drop options, other
    # securities, corporate bonds, ETFs and the like.
    df = df[~df["asset_type"].astype(str).str.upper().isin(
        {"OP", "OT", "CS", "HN", "CT", "ET", "GS", "PS", "OI", "EF", "MF", "AB", "OL"})].copy()

    # Drop rows missing required fields
    df = df.dropna(subset=["ticker", "trans_date"])
    df = df[df["ticker"].astype(str).str.len().between(1, 5)]

    # Remove ETFs/funds
    exclusions = set(CFG.get("etf_exclusions", []))
    df = df[~df["ticker"].isin(exclusions)]

    # Fix: disclosure_date must be >= trans_date
    too_early = df["disclosure_date"] < df["trans_date"]
    df.loc[too_early, "disclosure_date"] = (
        df.loc[too_early, "trans_date"] + pd.Timedelta(days=1)
    )

    out_cols = [
        "politician", "chamber", "ticker", "trans_date", "disclosure_date",
        "transaction_type", "amount_range", "owner", "asset_description",
    ]
    existing = [c for c in out_cols if c in df.columns]
    for c in out_cols:
        if c not in df.columns:
            df[c] = ""
    return df[out_cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def download_senate_trades(use_cache: bool = True) -> pd.DataFrame:
    """
    Download Senate trades from efdsearch.senate.gov.
    Covers the full date range in config.yaml.
    """
    raw_dir    = Path(CFG["paths"]["raw_congress_senate"]).parent
    cache_path = raw_dir / "senate_trades_cache.json"

    start_year = int(CFG["dates"]["start"][:4])
    end_year   = int(CFG["dates"]["end"][:4])

    raw  = fetch_senate_trades(start_year, end_year,
                               cache_path=cache_path if use_cache else None)
    df   = _parse_senate_transactions(raw)
    return _normalize(df)


def download_house_trades(use_cache: bool = True) -> pd.DataFrame:
    """
    Scrape House PTR filings from disclosures-clerk.house.gov.
    Parses individual PTR PDFs via pdfplumber.
    """
    raw_dir    = Path(CFG["paths"]["raw_congress_house"]).parent
    cache_path = raw_dir / "house_trades_cache.json"

    raw = fetch_house_trades(
        int(CFG["dates"]["start"][:4]),
        int(CFG["dates"]["end"][:4]),
        cache_path=cache_path if use_cache else None,
    )
    if not raw:
        return pd.DataFrame()

    df = pd.DataFrame(raw)
    df = df.rename(columns={
        "transaction_date": "trans_date_raw",
        "disclosure_date":  "disclosure_raw",
        "type":             "transaction_type",
        "amount":           "amount_range",
    })
    df["chamber"] = "House"
    return _normalize(df)


def load_all_congress_trades(
    use_cache: bool = True,
    transaction_filter: str = "purchase",
) -> pd.DataFrame:
    """
    Download, parse, and combine congressional trading data.

    Parameters
    ----------
    use_cache         : Reuse cached downloads (avoids re-scraping).
    transaction_filter: "purchase" | "sale" | "all"

    Returns
    -------
    Normalized DataFrame filtered to the date range in config.yaml.
    """
    frames = []

    # Senate (primary source — fully automated)
    try:
        print("Fetching Senate trades from efdsearch.senate.gov ...")
        senate = download_senate_trades(use_cache=use_cache)
        print(f"  Senate rows: {len(senate):,}")
        if not senate.empty:
            frames.append(senate)
    except Exception as e:
        print(f"  Senate fetch failed: {e}")

    # House — try CSV first (manual export), then automated PDF scraper
    house_csv = Path(CFG["paths"]["raw_congress_house"])
    if house_csv.exists():
        print("Loading House trades from CSV ...")
        try:
            house = load_from_csv(house_path=str(house_csv))
            print(f"  House CSV rows: {len(house):,}")
            if not house.empty:
                frames.append(house)
        except Exception as e:
            print(f"  House CSV load failed: {e}")
    else:
        print("Fetching House trades from disclosures-clerk.house.gov (PDF scraper)...")
        print("  First run: 20-40 minutes. Subsequent runs: <5 seconds (cached).")
        try:
            house = download_house_trades(use_cache=use_cache)
            print(f"  House rows: {len(house):,}")
            if not house.empty:
                frames.append(house)
        except Exception as e:
            print(f"  House fetch failed: {e}")

    if not frames:
        raise RuntimeError(
            "No congressional trading data could be loaded.\n"
            "Senate source (efdsearch.senate.gov) failed and no CSV files found.\n"
            "Check your internet connection."
        )

    combined = pd.concat(frames, ignore_index=True)

    # Date range filter
    start = pd.Timestamp(CFG["dates"]["start"])
    end   = pd.Timestamp(CFG["dates"]["end"])
    combined = combined[
        (combined["trans_date"] >= start) &
        (combined["trans_date"] <= end)
    ].copy()

    # Transaction type filter
    if transaction_filter == "purchase":
        combined = combined[
            combined["transaction_type"].str.contains(_PURCHASE_RE, na=False)
        ]
    elif transaction_filter == "sale":
        combined = combined[
            combined["transaction_type"].str.contains(_SELL_RE, na=False)
        ]

    return combined.sort_values("trans_date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# CSV fallback loader (Capitol Trades export, Quiver Quant, etc.)
# ---------------------------------------------------------------------------

def load_from_csv(
    house_path: Optional[str] = None,
    senate_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load congress trades from manually-supplied CSV files.
    Accepts Capitol Trades CSV export format or any CSV with compatible columns.
    """
    _HOUSE_MAP = {
        "representative": "politician", "name": "politician", "member": "politician",
        "ticker": "ticker", "type": "transaction_type", "transaction": "transaction_type",
        "transaction_date": "trans_date_raw", "disclosure_date": "disclosure_raw",
        "amount": "amount_range", "asset_description": "asset_description",
        "owner": "owner", "asset_type": "asset_type",
    }
    _SENATE_MAP = {
        "senator": "politician", "name": "politician",
        "first_name": "_first", "last_name": "_last",
        "ticker": "ticker", "type": "transaction_type",
        "transaction_date": "trans_date_raw",
        "date_received": "disclosure_raw", "date_recieved": "disclosure_raw",
        "disclosure_date": "disclosure_raw",
        "amount": "amount_range", "asset_name": "asset_description",
        "asset_description": "asset_description",
        "owner": "owner", "asset_type": "asset_type",
    }
    # Capitol Trades export columns
    _CAPITOL_MAP = {
        "politician": "politician", "ticker": "ticker",
        "published": "disclosure_raw", "traded": "trans_date_raw",
        "type": "transaction_type", "size": "amount_range",
        "asset": "asset_description", "owner": "owner",
    }

    frames = []
    for fpath, col_maps, chamber in [
        (house_path  or CFG["paths"]["raw_congress_house"],  [_HOUSE_MAP,  _CAPITOL_MAP], "House"),
        (senate_path or CFG["paths"]["raw_congress_senate"], [_SENATE_MAP, _CAPITOL_MAP], "Senate"),
    ]:
        p = Path(str(fpath))
        if not p.exists():
            continue

        raw = pd.read_csv(p, low_memory=False)
        raw.columns = [c.strip().lower().replace(" ", "_") for c in raw.columns]

        # Try each column map until one produces a recognizable schema
        df = None
        for col_map in col_maps:
            candidate = raw.rename(columns={k.lower(): v for k, v in col_map.items()})
            if "trans_date_raw" in candidate.columns and "ticker" in candidate.columns:
                df = candidate
                break
        if df is None:
            print(f"  Warning: could not map columns in {p.name}")
            continue

        if "_first" in df.columns and "_last" in df.columns:
            df["politician"] = (
                df["_first"].fillna("").str.strip()
                + " " + df["_last"].fillna("").str.strip()
            ).str.strip()
            df.drop(columns=["_first", "_last"], inplace=True)

        for col, default in [("asset_type", "stock"), ("owner", "")]:
            if col not in df.columns:
                df[col] = default

        if "disclosure_raw" not in df.columns:
            df["disclosure_raw"] = ""

        df["chamber"] = chamber
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    return _normalize(pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------------------
# Write README for data/raw/congress/
# ---------------------------------------------------------------------------

def write_congress_readme() -> None:
    readme = Path(CFG["paths"]["raw_congress_house"]).parent / "README.md"
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text("""# Congressional Trading Data

## Senate (automatic)
Senate PTR data is fetched automatically from efdsearch.senate.gov.
Cache file: senate_trades_cache.json

## House (manual download required)
House PTR data is stored as PDFs on disclosures-clerk.house.gov and cannot
be automatically parsed without a PDF reader dependency.

**To add House data:**

Option A — Capitol Trades CSV export:
  1. Go to https://www.capitoltrades.com/trades?chamber=house
  2. Filter by date range 2020-2025
  3. Export as CSV → save as house_trades.csv in this folder

Option B — Quiver Quantitative:
  1. Sign up at https://www.quiverquant.com
  2. Download the House trading CSV
  3. Save as house_trades.csv in this folder

The CSV must have at minimum: politician/representative, ticker,
transaction_date/traded, disclosure_date/published, type columns.
""")
    print(f"Wrote {readme}")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    write_congress_readme()
    print("\nTesting congressional trade download...")
    df = load_all_congress_trades(transaction_filter="purchase")
    if df.empty:
        print("No data loaded.")
    else:
        print(f"\nTotal purchases: {len(df):,}")
        print(f"Date range: {df['trans_date'].min().date()} → {df['trans_date'].max().date()}")
        print(f"Chambers:   {df['chamber'].value_counts().to_dict()}")
        print(f"Tickers:    {df['ticker'].nunique():,} unique")
        print(df[["politician", "chamber", "ticker", "trans_date",
                  "disclosure_date", "transaction_type"]].head(10).to_string(index=False))
