"""
wrds_loader.py — Pull all required datasets from WRDS.

Datasets:
  - CRSP daily stock file (crsp.dsf)
  - CRSP stock names / identifiers (crsp.stocknames)
  - Thomson Reuters insider purchases (tfn.table1)
  - Fama-French 3 factors daily (ff.factors_daily)
  - I/B/E/S earnings estimates and actuals
  - SDC M&A announcements (sdc.ma)
"""

import pandas as pd
import numpy as np
import wrds
from pathlib import Path
from typing import Optional

from src.config import CFG

# ---------------------------------------------------------------------------
# Connection helper
# ---------------------------------------------------------------------------

_DB: Optional[wrds.Connection] = None


def get_db() -> wrds.Connection:
    """Return a cached WRDS connection, creating it if necessary."""
    global _DB
    if _DB is None:
        username = CFG["wrds"]["username"]
        if not username:
            raise ValueError(
                "WRDS username not set. Edit config.yaml → wrds.username"
            )
        _DB = wrds.Connection(wrds_username=username)
    return _DB


def close_db() -> None:
    global _DB
    if _DB is not None:
        _DB.close()
        _DB = None


# ---------------------------------------------------------------------------
# CRSP daily stock file
# ---------------------------------------------------------------------------

def load_crsp_daily(
    start: str,
    end: str,
    min_price: float = 5.0,
) -> pd.DataFrame:
    """
    Pull CRSP daily stock data for common equity (SHRCD 10/11).

    Returns columns: permno, date, prc, ret, vol, shrcd, exchcd
    - prc  : closing price (absolute value; CRSP uses negative for bid/ask avg)
    - ret  : holding period return (decimal)
    - vol  : daily volume (shares)
    """
    db = get_db()

    sql = f"""
        SELECT
            a.permno,
            a.date,
            ABS(a.prc)   AS prc,
            a.ret,
            a.vol,
            b.shrcd,
            b.exchcd
        FROM crsp.dsf AS a
        JOIN crsp.msenames AS b
            ON a.permno = b.permno
            AND a.date BETWEEN b.namedt AND b.nameendt
        WHERE
            a.date BETWEEN '{start}' AND '{end}'
            AND b.shrcd IN (10, 11)
            AND ABS(a.prc) >= {min_price}
        ORDER BY a.permno, a.date
    """
    df = db.raw_sql(sql, date_cols=["date"])
    df["prc"] = df["prc"].astype(float)
    df["ret"] = pd.to_numeric(df["ret"], errors="coerce")
    df["vol"] = pd.to_numeric(df["vol"], errors="coerce")

    # Apply 20-day rolling average dollar volume filter
    df = df.sort_values(["permno", "date"])
    df["dollar_vol"] = df["prc"] * df["vol"]
    df["avg_dollar_vol_20d"] = (
        df.groupby("permno")["dollar_vol"]
        .transform(lambda x: x.rolling(20, min_periods=10).mean())
    )
    min_vol = float(CFG["strategy"]["min_avg_volume"])
    df = df[df["avg_dollar_vol_20d"] >= min_vol].copy()
    df.drop(columns=["dollar_vol", "avg_dollar_vol_20d"], inplace=True)

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# CRSP stock names — identifier mapping table
# ---------------------------------------------------------------------------

def load_crsp_stocknames() -> pd.DataFrame:
    """
    Pull crsp.stocknames for CUSIP / ticker → PERMNO mapping.

    Returns: permno, ncusip, ticker, comnam, namedt, nameenddt, shrcd
    """
    db = get_db()
    sql = """
        SELECT
            permno,
            ncusip,
            ticker,
            comnam,
            namedt,
            nameenddt,
            shrcd
        FROM crsp.stocknames
        WHERE shrcd IN (10, 11)
        ORDER BY permno, namedt
    """
    df = db.raw_sql(sql, date_cols=["namedt", "nameenddt"])
    # Fill open-ended names with far-future date
    df["nameenddt"] = df["nameenddt"].fillna(pd.Timestamp("2099-12-31"))
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Thomson Reuters / Refinitiv insider purchases (TFN)
# ---------------------------------------------------------------------------

def load_insider_purchases(start: str, end: str) -> pd.DataFrame:
    """
    Pull open-market purchases (TRAN_CODE = 'P') from tfn.table1.

    Returns: personid, cusip, ticker, tran_date, file_date,
             shares, trade_value, tran_code
    """
    db = get_db()
    min_size = CFG["strategy"]["min_trade_size"]

    sql = f"""
        SELECT
            t.personid,
            t.cusip6 || t.cusip2  AS cusip8,
            t.ticker,
            t.trandate            AS tran_date,
            t.fdate               AS file_date,
            t.shares,
            t.shares * t.tprice   AS trade_value,
            t.trancode            AS tran_code
        FROM tfn.table1 AS t
        WHERE
            t.trancode = 'P'
            AND t.trandate BETWEEN '{start}' AND '{end}'
            AND t.shares * t.tprice >= {min_size}
            AND t.cusip6 IS NOT NULL
        ORDER BY t.trandate
    """
    df = db.raw_sql(sql, date_cols=["tran_date", "file_date"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Fama-French 3 factors (daily)
# ---------------------------------------------------------------------------

def load_ff_factors(start: str, end: str) -> pd.DataFrame:
    """
    Pull daily Fama-French 3 factors from ff.factors_daily.

    Returns: date, mktrf, smb, hml, rf  (all in decimal form)
    """
    db = get_db()
    sql = f"""
        SELECT date, mktrf, smb, hml, rf
        FROM ff.factors_daily
        WHERE date BETWEEN '{start}' AND '{end}'
        ORDER BY date
    """
    df = db.raw_sql(sql, date_cols=["date"])
    # ff.factors_daily is already in decimal form (e.g. 0.01 = 1%)
    return df.set_index("date")


# ---------------------------------------------------------------------------
# I/B/E/S earnings — consensus estimates and actuals
# ---------------------------------------------------------------------------

def load_ibes_earnings(start: str, end: str) -> pd.DataFrame:
    """
    Pull I/B/E/S EPS consensus estimates and actuals to compute SUE.

    Returns one row per (ticker, announce_date) with:
        ticker, announce_date, actual_eps, mean_estimate, std_estimate, sue
    """
    db = get_db()

    # Actuals
    sql_act = f"""
        SELECT
            ticker,
            anndats   AS announce_date,
            value     AS actual_eps,
            curr_act
        FROM ibes.act_epsus
        WHERE
            pdicity = 'QTR'
            AND anndats BETWEEN '{start}' AND '{end}'
            AND curr_act = 'USD'
    """
    act = db.raw_sql(sql_act, date_cols=["announce_date"])

    # Consensus (most recent estimate before announcement)
    sql_est = f"""
        SELECT
            ticker,
            statpers  AS estimate_date,
            fpi,
            mean      AS mean_estimate,
            stdev     AS std_estimate,
            numest
        FROM ibes.statsum_epsus
        WHERE
            fpi = '6'          -- next quarter (FPI=6 is current quarter consensus)
            AND statpers BETWEEN '{start}' AND '{end}'
            AND curr = 'USD'
    """
    est = db.raw_sql(sql_est, date_cols=["estimate_date"])

    # Merge actuals with the most recent estimate per ticker
    # Use merge_asof: for each announcement, find the latest estimate prior to it
    act = act.sort_values(["ticker", "announce_date"])
    est = est.sort_values(["ticker", "estimate_date"])

    merged = pd.merge_asof(
        act,
        est[["ticker", "estimate_date", "mean_estimate", "std_estimate"]],
        left_on="announce_date",
        right_on="estimate_date",
        by="ticker",
        direction="backward",
        tolerance=pd.Timedelta("90 days"),
    )

    # Standardized Unexpected Earnings (SUE)
    merged["sue"] = (
        (merged["actual_eps"] - merged["mean_estimate"])
        / merged["std_estimate"].replace(0, np.nan)
    )

    return merged[
        ["ticker", "announce_date", "actual_eps", "mean_estimate", "std_estimate", "sue"]
    ].dropna(subset=["actual_eps", "mean_estimate"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# SDC M&A announcements
# ---------------------------------------------------------------------------

def load_sdc_ma(start: str, end: str) -> pd.DataFrame:
    """
    Pull M&A announcements from SDC Platinum.

    Returns: announce_date, target_cusip, acquiror_cusip, deal_value
    """
    db = get_db()
    sql = f"""
        SELECT
            da            AS announce_date,
            tcusip        AS target_cusip,
            acusip        AS acquiror_cusip,
            val           AS deal_value
        FROM sdc.ma
        WHERE
            da BETWEEN '{start}' AND '{end}'
            AND stat = 'C'          -- completed deals
        ORDER BY da
    """
    df = db.raw_sql(sql, date_cols=["announce_date"])
    df["target_cusip8"]   = df["target_cusip"].str[:8]
    df["acquiror_cusip8"] = df["acquiror_cusip"].str[:8]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Persist helpers — save/load parquet to avoid repeated WRDS queries
# ---------------------------------------------------------------------------

def save_parquet(df: pd.DataFrame, name: str) -> Path:
    out = Path(CFG["paths"]["processed"]) / f"{name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} rows → {out}")
    return out


def load_parquet(name: str) -> pd.DataFrame:
    path = Path(CFG["paths"]["processed"]) / f"{name}.parquet"
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    start, end = CFG["dates"]["start"], CFG["dates"]["end"]
    print("Loading FF factors (small query to test connection)...")
    ff = load_ff_factors("2024-01-01", "2024-03-31")
    print(ff.head())
    print("Connection OK.")
