"""
data_ingestion/house_clerk.py — House stock trades from the official Clerk filings.

Source: disclosures-clerk.house.gov (public, no key).
  1. Yearly index  public_disc/financial-pdfs/{YEAR}FD.zip lists every filing;
     FilingType "P" is a Periodic Transaction Report (PTR).
  2. Each PTR PDF  public_disc/ptr-pdfs/{YEAR}/{DocID}.pdf
     DocIDs starting with 2 are electronic filings with extractable text.
     DocIDs starting with 8 or 9 are scanned paper forms; they are counted and skipped.

The public disclosure date is the index FilingDate (when the report became
public), not the "notification date" printed in the PDF.

Output: data/raw/congress/house_trades.csv in the column names that
congress_loader.load_from_csv() already maps:
    representative, ticker, type, transaction_date, disclosure_date,
    amount, owner, asset_description, asset_type, doc_id

Usage (from the project root):
    python -m src.data_ingestion.house_clerk            # 2020–2025
    python -m src.data_ingestion.house_clerk 2020 2024
"""

import io
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import pdfplumber
import requests

from src.config import CFG

BASE = "https://disclosures-clerk.house.gov/public_disc"
RAW_DIR = Path(CFG["paths"]["raw_congress_house"]).parent
CACHE = RAW_DIR / "house_clerk"
OUT_CSV = Path(CFG["paths"]["raw_congress_house"])

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (academic research; overlap_strategy)"})

# One transaction ends at a "Filing Status" line. The PDF font scrambles case
# ("FIlINg STATuS", "(AlB)"), so matching is case-insensitive and tickers are
# upper-cased afterwards.
# From 2022 the PDFs render small-caps headings as a capital plus NUL padding
# ("F\x00\x00\x00 S\x00\x00: New"); NULs are stripped before matching.
_BLOCK_SPLIT = re.compile(r"(?:filing\s+status|\bF\s+S)\s*:\s*\w+", re.IGNORECASE)
_TXN = re.compile(
    r"(?:^|\s)(?:(SP|JT|DC)\s+)?"                    # owner code
    r"(?P<asset>[^\n]*?)\((?P<ticker>[A-Za-z0-9.\-]{1,8})\)"
    r"(?P<mid>.*?)\s"
    r"(?P<type>P|S \(partial\)|S|E)\s+"
    r"(?P<tdate>\d{2}/\d{2}/\d{4})\s+(?P<ndate>\d{2}/\d{2}/\d{4})",
    re.IGNORECASE | re.DOTALL,
)
_ASSET_TAG = re.compile(r"\[([A-Za-z]{2,4})\]")
_DOLLARS = re.compile(r"\$([\d,]+)")
_TYPE_NAME = {"P": "Purchase", "S": "Sale", "S (PARTIAL)": "Sale (Partial)", "E": "Exchange"}


def _get(url: str, retries: int = 3) -> bytes | None:
    for attempt in range(retries):
        try:
            r = SESSION.get(url, timeout=30)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def load_index(year: int) -> pd.DataFrame:
    """PTR rows from the yearly filing index (cached as the raw txt)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    txt = CACHE / f"{year}FD.txt"
    if not txt.exists():
        blob = _get(f"{BASE}/financial-pdfs/{year}FD.zip")
        if blob is None:
            raise RuntimeError(f"Could not download {year}FD.zip")
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            txt.write_bytes(z.read(f"{year}FD.txt"))
    idx = pd.read_csv(txt, sep="\t", dtype=str, encoding="latin-1").fillna("")
    idx.columns = [c.strip() for c in idx.columns]
    idx = idx[idx["FilingType"].str.strip() == "P"].copy()
    idx["DocID"] = idx["DocID"].str.strip()
    idx["year"] = year
    idx["representative"] = (idx["First"].str.strip() + " " + idx["Last"].str.strip()).str.strip()
    return idx


def fetch_pdf(year: int, doc_id: str) -> Path | None:
    path = CACHE / str(year) / f"{doc_id}.pdf"
    if path.exists() and path.stat().st_size > 0:
        return path
    blob = _get(f"{BASE}/ptr-pdfs/{year}/{doc_id}.pdf")
    if not blob or not blob.startswith(b"%PDF"):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return path


def parse_pdf(path: Path) -> list[dict]:
    """Extract transaction rows from one electronic PTR."""
    with pdfplumber.open(path) as pdf:
        text = "\n".join(p.extract_text() or "" for p in pdf.pages)
    text = text.replace("\x00", "")
    # Drop repeated table headers; everything before the first one is filer info.
    text = re.sub(r"ID\s+Owner\s+Asset.*?\$200\?", "\n", text, flags=re.IGNORECASE | re.DOTALL)

    rows = []
    for block in _BLOCK_SPLIT.split(text):
        matches = list(_TXN.finditer(block))
        for i, m in enumerate(matches):
            seg_end = matches[i + 1].start() if i + 1 < len(matches) else len(block)
            seg = block[m.start():seg_end]
            tail = block[m.end():seg_end]
            tag = _ASSET_TAG.search(seg)
            dollars = _DOLLARS.findall(tail)[:2]
            if len(dollars) == 2:
                amount = f"${dollars[0]} - ${dollars[1]}"
            elif dollars:
                amount = f"Over ${dollars[0]}" if re.search(r"over", tail, re.I) else f"${dollars[0]}"
            else:
                amount = ""
            rows.append({
                "owner": (m.group(1) or "").upper(),
                "asset_description": " ".join(m.group("asset").split()),
                "ticker": m.group("ticker").upper(),
                "asset_type": tag.group(1).upper() if tag else "",
                "type": _TYPE_NAME.get(m.group("type").upper(), m.group("type")),
                "transaction_date": m.group("tdate"),
                "notification_date": m.group("ndate"),
                "amount": amount,
            })
    return rows


def build(start_year: int, end_year: int, workers: int = 4) -> pd.DataFrame:
    filings = pd.concat([load_index(y) for y in range(start_year, end_year + 1)], ignore_index=True)
    electronic = filings[filings["DocID"].str.startswith("2")]
    paper = len(filings) - len(electronic)
    print(f"PTR filings {start_year}-{end_year}: {len(filings):,} "
          f"({len(electronic):,} electronic, {paper:,} scanned paper skipped)")

    rows, failed, done = [], 0, 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_pdf, r.year, r.DocID): r for r in electronic.itertuples()}
        for fut in as_completed(futures):
            r = futures[fut]
            done += 1
            path = fut.result()
            if path is None:
                failed += 1
                continue
            try:
                txns = parse_pdf(path)
            except Exception:
                failed += 1
                continue
            for t in txns:
                t.update(representative=r.representative, disclosure_date=r.FilingDate.strip(),
                         doc_id=r.DocID, state_district=r.StateDst)
            rows.extend(txns)
            if done % 250 == 0:
                print(f"  {done:,}/{len(electronic):,} filings, {len(rows):,} transactions", flush=True)

    df = pd.DataFrame(rows)
    before = len(df)
    df = df.drop_duplicates(subset=["representative", "ticker", "type", "transaction_date",
                                    "amount", "owner"])
    print(f"Parsed {before:,} transactions ({before - len(df):,} duplicates from amended "
          f"filings removed); {failed:,} filings failed to download or parse")
    return df


if __name__ == "__main__":
    years = [int(a) for a in sys.argv[1:3]] or [2020, 2025]
    out = build(years[0], years[-1])
    cols = ["representative", "ticker", "type", "transaction_date", "disclosure_date", "amount",
            "owner", "asset_description", "asset_type", "notification_date", "state_district", "doc_id"]
    out[cols].to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(out):,} rows -> {OUT_CSV}")
    print(out["asset_type"].value_counts().head(8).to_string())
    print(out["type"].value_counts().to_string())
