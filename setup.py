"""
setup.py — One-command data download and environment check.

Run from the project root:
    python setup.py

What it does:
  1. Verifies all Python dependencies are installed
  2. Tests WRDS connection (non-fatal — WRDS is only needed for notebooks)
  3. Downloads and caches Senate congressional trading data (efdsearch.senate.gov)
  4. Verifies data directories
  5. Prints a checklist of what's ready
"""

import sys
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Step 1: Dependency check
# ---------------------------------------------------------------------------

REQUIRED = [
    "pandas", "numpy", "wrds", "statsmodels", "scipy",
    "jellyfish", "requests", "pyarrow", "yaml", "matplotlib",
    "seaborn", "tqdm", "lxml",
]

print("=" * 60)
print("  Overlap Strategy — Setup & Data Download")
print("=" * 60)
print("\n[1/5] Checking dependencies...")

missing = []
for pkg in REQUIRED:
    try:
        importlib.import_module(pkg)
        print(f"  ✓  {pkg}")
    except ImportError:
        print(f"  ✗  {pkg}  ← MISSING")
        missing.append(pkg)

if missing:
    # Map import names back to pip names
    _pip_names = {"yaml": "pyyaml", "lxml": "lxml"}
    pip_install = [_pip_names.get(m, m) for m in missing]
    print(f"\nInstall missing packages with:")
    print(f"  pip install {' '.join(pip_install)}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Step 2: Config
# ---------------------------------------------------------------------------

print("\n[2/5] Loading config...")
from src.config import CFG

wrds_user = CFG["wrds"].get("username", "")
if not wrds_user:
    print("  ⚠  WRDS username not set in config.yaml")
    print("     Edit config.yaml → wrds.username: 'your_username'")
    print("     (Required for notebooks, not for congressional data download)")
else:
    print(f"  ✓  WRDS username: {wrds_user}")
print(f"  ✓  Date range: {CFG['dates']['start']} → {CFG['dates']['end']}")

# ---------------------------------------------------------------------------
# Step 3: Test WRDS connection (non-fatal)
# ---------------------------------------------------------------------------

print("\n[3/5] Testing WRDS connection...")
wrds_ok = False
if not wrds_user:
    print("  ○  Skipped (no username configured)")
else:
    try:
        from src.data_ingestion.wrds_loader import get_db, close_db
        db = get_db()
        test = db.raw_sql("SELECT COUNT(*) FROM ff.factors_daily WHERE date > '2024-01-01'")
        print(f"  ✓  WRDS connected (FF factors: {test.iloc[0,0]:,} recent rows)")
        close_db()
        wrds_ok = True
    except Exception as e:
        print(f"  ⚠  WRDS connection failed: {e}")
        print("     Check your username in config.yaml and your network/VPN connection.")
        print("     The congressional data download will still proceed.")

# ---------------------------------------------------------------------------
# Step 4: Download congressional data (Senate — fully automated)
# ---------------------------------------------------------------------------

print("\n[4/5] Downloading congressional trading data...")
print("      Source: efdsearch.senate.gov (official Senate PTR search)")
print("      First run: 5-10 minutes (scrapes individual PTR filings).")
print("      Subsequent runs: <5 seconds (reads local JSON cache).")

try:
    from src.data_ingestion.congress_loader import load_all_congress_trades, write_congress_readme

    # Write README for data/raw/congress/ directory
    write_congress_readme()

    purchases = load_all_congress_trades(use_cache=True, transaction_filter="purchase")
    print(f"  ✓  Purchases loaded: {len(purchases):,} rows")
    if not purchases.empty:
        print(f"     Date range: {purchases['trans_date'].min().date()} → "
              f"{purchases['trans_date'].max().date()}")
        print(f"     Chambers: {purchases['chamber'].value_counts().to_dict()}")
        print(f"     Unique tickers: {purchases['ticker'].nunique():,}")
except Exception as e:
    print(f"  ✗  Congressional data download failed: {e}")
    print("     Check your internet connection.")
    print("     You can also manually supply CSV files — see data/raw/congress/README.md")

# ---------------------------------------------------------------------------
# Step 5: Check directories and print summary
# ---------------------------------------------------------------------------

print("\n[5/5] Checking data directories...")
dirs = {
    "data/raw/congress":     "Senate JSON cache + optional House CSV",
    "data/raw/usaspending":  "USASpending bulk files (optional)",
    "data/processed":        "Processed parquet files (populated by notebooks)",
}
for rel_path, desc in dirs.items():
    full = ROOT / rel_path
    full.mkdir(parents=True, exist_ok=True)
    contents = list(full.iterdir())
    status = f"✓  {len(contents)} file(s)" if contents else "○  empty"
    print(f"  {status:20s}  {rel_path}/  — {desc}")

# ---------------------------------------------------------------------------
# Final checklist
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("  Setup complete. Next steps:")
print("=" * 60)

if not wrds_ok:
    print("""
  ⚠  WRDS not connected — you'll need it for Notebook 01.
     1. Ensure your WRDS username is set in config.yaml
     2. Run on a network with WRDS access, or connect via VPN
     3. On first WRDS connection, enter your password when prompted
""")

print("""
  Congressional data:
  ✓  Senate trades are automatically downloaded via efdsearch.senate.gov
  ○  House trades require a manual CSV export (see data/raw/congress/README.md)
     → Capitol Trades: https://www.capitoltrades.com/trades?chamber=house

  Notebooks (run in order):

  1. notebooks/01_data_exploration.ipynb   [requires WRDS]
     - Pulls CRSP daily, insider filings, and FF factors from WRDS
     - Maps congress/insider trades to PERMNO
     - Saves processed parquet files to data/processed/

  2. notebooks/02_signal_analysis.ipynb
     - Generates overlap signals
     - Signal frequency, top politicians, disclosure lag charts

  3. notebooks/03_backtest_results.ipynb
     - Runs the backtest and plots equity curves
     - Compares vs. pure insider / pure congress benchmarks

  4. notebooks/04_factor_regression.ipynb
     - Fama-French 3-factor alpha regression
     - Event studies: earnings SUE, M&A proximity, contract awards

  Optional — USASpending contract data:
    Download bulk award CSV files from:
    https://www.usaspending.gov/download_center/award_data_archive
    → Save .csv.zip files to data/raw/usaspending/
""")
