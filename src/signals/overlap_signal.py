"""
overlap_signal.py — Core Overlap Signal generation.

Algorithm:
  For each congressional purchase (permno, trans_date, disclosure_date):
    Find insider purchases on the same permno where:
      |insider.tran_date - congress.trans_date| <= overlap_window_days

    For each matching insider trade:
      entry_date = next_trading_day(max(congress.disclosure_date, insider.file_date))
      exit_date  = next_trading_day(entry_date + holding_period calendar days)
      emit signal row

Also generates:
  - "anti_overlap": insider buy + congress sell (counter-factual benchmark)
"""

import pandas as pd
import numpy as np
from typing import Optional

from src.config import CFG


# ---------------------------------------------------------------------------
# Trading calendar helper
# ---------------------------------------------------------------------------

def build_trading_calendar(crsp_daily: pd.DataFrame) -> pd.DatetimeIndex:
    """
    Extract the set of trading days from CRSP daily data.
    Returns a sorted DatetimeIndex of all dates that appear in crsp.dsf.
    """
    return pd.DatetimeIndex(sorted(crsp_daily["date"].unique()))


def next_trading_day(
    date: pd.Timestamp,
    trading_calendar: pd.DatetimeIndex,
) -> Optional[pd.Timestamp]:
    """
    Return the first trading day strictly after `date`.
    Returns None if no future trading day is found in the calendar.
    """
    future = trading_calendar[trading_calendar > date]
    return future[0] if len(future) > 0 else None


def nth_trading_day_after(
    date: pd.Timestamp,
    n_calendar_days: int,
    trading_calendar: pd.DatetimeIndex,
) -> Optional[pd.Timestamp]:
    """
    Return the first trading day on or after (date + n_calendar_days).
    """
    target = date + pd.Timedelta(days=n_calendar_days)
    future = trading_calendar[trading_calendar >= target]
    return future[0] if len(future) > 0 else None


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def generate_signals(
    congress_df: pd.DataFrame,
    insider_df: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    overlap_window: Optional[int] = None,
    holding_period: Optional[int] = None,
) -> pd.DataFrame:
    """
    Generate Overlap Buy signals.

    Parameters
    ----------
    congress_df : Congress purchases with columns:
                    permno, politician, chamber, ticker,
                    trans_date, disclosure_date
    insider_df  : Insider purchases with columns:
                    permno, personid, cusip8, tran_date, file_date, trade_value
    trading_calendar : DatetimeIndex of all valid trading dates
    overlap_window   : Max days between trade dates (default: config value)
    holding_period   : Calendar days to hold (default: config value)

    Returns
    -------
    DataFrame with columns:
        signal_id, permno, entry_date, exit_date,
        c_politician, c_trans_date, c_disclosure_date,
        i_personid, i_tran_date, i_file_date, i_trade_value,
        signal_type   ('overlap' | 'anti_overlap')
    """
    window  = overlap_window  or CFG["strategy"]["overlap_window_days"]
    holding = holding_period  or CFG["strategy"]["holding_period_days"]

    congress_df = congress_df.copy()
    insider_df  = insider_df.copy()

    congress_df["trans_date"]      = pd.to_datetime(congress_df["trans_date"])
    congress_df["disclosure_date"] = pd.to_datetime(congress_df["disclosure_date"])
    insider_df["tran_date"]        = pd.to_datetime(insider_df["tran_date"])
    insider_df["file_date"]        = pd.to_datetime(insider_df["file_date"])

    # Sort for merge_asof
    congress_df = congress_df.sort_values(["permno", "trans_date"])
    insider_df  = insider_df.sort_values(["permno", "tran_date"])

    records = []
    permnos = set(congress_df["permno"].unique()) & set(insider_df["permno"].unique())
    total   = len(permnos)
    print(f"Scanning {total:,} unique PERMNOs for overlap pairs (window={window}d, hold={holding}d)...")

    for i, permno in enumerate(sorted(permnos)):
        if i % 500 == 0 and i > 0:
            print(f"  {i:,}/{total:,} processed, {len(records):,} signals so far")

        c_trades = congress_df[congress_df["permno"] == permno]
        i_trades = insider_df[insider_df["permno"] == permno]

        for _, c in c_trades.iterrows():
            c_date = c["trans_date"]
            window_td = pd.Timedelta(days=window)

            # Insider trades within the overlap window
            nearby = i_trades[
                (i_trades["tran_date"] >= c_date - window_td) &
                (i_trades["tran_date"] <= c_date + window_td)
            ]

            for _, ins in nearby.iterrows():
                entry_raw = max(c["disclosure_date"], ins["file_date"])
                entry_date = next_trading_day(entry_raw, trading_calendar)
                if entry_date is None:
                    continue

                exit_date = nth_trading_day_after(entry_date, holding, trading_calendar)
                if exit_date is None:
                    continue

                records.append({
                    "permno":            permno,
                    "entry_date":        entry_date,
                    "exit_date":         exit_date,
                    "c_politician":      c.get("politician", ""),
                    "c_chamber":         c.get("chamber", ""),
                    "c_trans_date":      c_date,
                    "c_disclosure_date": c["disclosure_date"],
                    "i_personid":        ins.get("personid", ""),
                    "i_tran_date":       ins["tran_date"],
                    "i_file_date":       ins["file_date"],
                    "i_trade_value":     ins.get("trade_value", np.nan),
                    "signal_type":       "overlap",
                })

    signals = pd.DataFrame(records)
    if signals.empty:
        print("Warning: No overlap signals generated. Check data alignment.")
        return signals

    # De-duplicate: one active position per (permno, entry_date)
    signals = (
        signals
        .sort_values(["permno", "entry_date", "i_trade_value"], ascending=[True, True, False])
        .drop_duplicates(subset=["permno", "entry_date"], keep="first")
        .reset_index(drop=True)
    )

    signals.insert(0, "signal_id", range(len(signals)))
    print(f"Generated {len(signals):,} unique overlap signals.")
    return signals


def generate_anti_signals(
    congress_df_sells: pd.DataFrame,
    insider_df_buys: pd.DataFrame,
    trading_calendar: pd.DatetimeIndex,
    overlap_window: Optional[int] = None,
    holding_period: Optional[int] = None,
) -> pd.DataFrame:
    """
    Generate Anti-Overlap signals: insider BUYS while congress SELLS.
    Used as a counter-factual benchmark.

    Expects congress_df_sells to be pre-filtered for SELL transactions
    and insider_df_buys to be pre-filtered for BUY transactions.
    """
    # Reuse the same logic; just tag as 'anti_overlap'
    signals = generate_signals(
        congress_df_sells,
        insider_df_buys,
        trading_calendar,
        overlap_window,
        holding_period,
    )
    if not signals.empty:
        signals["signal_type"] = "anti_overlap"
    return signals


# ---------------------------------------------------------------------------
# Signal diagnostics
# ---------------------------------------------------------------------------

def summarize_signals(signals: pd.DataFrame) -> None:
    """Print a summary of signal characteristics."""
    if signals.empty:
        print("No signals to summarize.")
        return

    print("\n=== Signal Summary ===")
    print(f"Total signals:       {len(signals):,}")
    print(f"Unique PERMNOs:      {signals['permno'].nunique():,}")
    print(f"Date range:          {signals['entry_date'].min().date()} – "
          f"{signals['entry_date'].max().date()}")

    by_year = (
        signals.set_index("entry_date")
        .resample("YE")
        .size()
        .rename("count")
    )
    print("\nSignals by year:")
    print(by_year.to_string())

    if "c_chamber" in signals.columns:
        print("\nSignals by chamber:")
        print(signals["c_chamber"].value_counts().to_string())

    if "c_politician" in signals.columns:
        print("\nTop 10 politicians by signal count:")
        print(signals["c_politician"].value_counts().head(10).to_string())


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Build minimal synthetic data to verify logic
    trading_days = pd.bdate_range("2023-01-01", "2023-12-31")

    congress = pd.DataFrame([
        {
            "permno": 14593,
            "politician": "Test Senator",
            "chamber": "Senate",
            "ticker": "AAPL",
            "trans_date": pd.Timestamp("2023-03-01"),
            "disclosure_date": pd.Timestamp("2023-03-30"),
        }
    ])

    insider = pd.DataFrame([
        {
            "permno": 14593,
            "personid": "P001",
            "cusip8": "03783310",
            "tran_date": pd.Timestamp("2023-03-10"),
            "file_date": pd.Timestamp("2023-03-13"),
            "trade_value": 250_000,
        }
    ])

    sigs = generate_signals(congress, insider, trading_days)
    print(sigs[["permno", "entry_date", "exit_date", "signal_type"]])
