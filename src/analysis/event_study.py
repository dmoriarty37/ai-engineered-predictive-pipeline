"""
event_study.py — Event alignment analysis for the Overlap Strategy.

Three event types:
  1. Earnings alignment  — Do overlap signals precede positive SUE?
  2. M&A alignment       — Do overlap signals cluster before M&A announcements?
  3. Contract alignment  — Do stocks with prior overlap signals earn
                           abnormal returns around government contract awards?
"""

import pandas as pd
import numpy as np
from typing import Optional
from scipy import stats


# ---------------------------------------------------------------------------
# 1. Earnings alignment
# ---------------------------------------------------------------------------

def analyze_earnings_alignment(
    signals: pd.DataFrame,
    ibes_df: pd.DataFrame,
    stocknames: pd.DataFrame,
    event_window_days: int = 90,
) -> pd.DataFrame:
    """
    For each overlap signal, find the next earnings announcement within
    `event_window_days` and record the SUE.

    Compares mean SUE of overlap stocks vs. a random control sample.

    Parameters
    ----------
    signals          : Overlap signals (permno, entry_date)
    ibes_df          : IBES data with (ticker, announce_date, sue)
    stocknames       : CRSP stocknames for ticker → permno mapping
    event_window_days: Maximum days after entry to look for earnings

    Returns
    -------
    DataFrame with permno, entry_date, announce_date, sue, days_to_event
    """
    # Map IBES tickers to PERMNO using stocknames
    ibes = ibes_df.copy()
    ibes["ticker"] = ibes["ticker"].str.upper().str.strip()
    ibes["announce_date"] = pd.to_datetime(ibes["announce_date"])

    sn = stocknames[["ticker", "permno", "namedt", "nameenddt"]].dropna(subset=["ticker"])
    sn["ticker"] = sn["ticker"].str.upper().str.strip()

    ibes_mapped = pd.merge(
        ibes, sn, on="ticker", how="left"
    )
    # Restrict to records where announce_date is within the valid ticker window
    ibes_mapped = ibes_mapped[
        (ibes_mapped["announce_date"] >= ibes_mapped["namedt"]) &
        (ibes_mapped["announce_date"] <= ibes_mapped["nameenddt"])
    ].drop_duplicates(subset=["permno", "announce_date"]).copy()

    results = []
    for _, sig in signals.iterrows():
        perm  = sig["permno"]
        entry = pd.Timestamp(sig["entry_date"])

        # Next earnings announcement for this stock after entry
        upcoming = ibes_mapped[
            (ibes_mapped["permno"] == perm) &
            (ibes_mapped["announce_date"] > entry) &
            (ibes_mapped["announce_date"] <= entry + pd.Timedelta(days=event_window_days))
        ].sort_values("announce_date")

        if upcoming.empty:
            continue

        next_earn = upcoming.iloc[0]
        results.append({
            "permno":        perm,
            "entry_date":    entry,
            "announce_date": next_earn["announce_date"],
            "sue":           next_earn["sue"],
            "actual_eps":    next_earn.get("actual_eps", np.nan),
            "mean_estimate": next_earn.get("mean_estimate", np.nan),
            "days_to_event": (next_earn["announce_date"] - entry).days,
        })

    result_df = pd.DataFrame(results)

    if result_df.empty:
        print("No earnings events found within window.")
        return result_df

    _print_earnings_summary(result_df, ibes_mapped)
    return result_df


def _print_earnings_summary(result_df: pd.DataFrame, ibes_full: pd.DataFrame) -> None:
    overlap_sue  = result_df["sue"].dropna()
    control_sue  = ibes_full["sue"].dropna().sample(
        min(len(overlap_sue) * 5, len(ibes_full)), random_state=42
    )

    t_stat, p_val = stats.ttest_ind(overlap_sue, control_sue, equal_var=False)

    print("\n=== Earnings Alignment ===")
    print(f"Overlap signals with earnings event:   {len(result_df):,}")
    print(f"Mean SUE  (overlap):    {overlap_sue.mean():+.4f}")
    print(f"Mean SUE  (control):    {control_sue.mean():+.4f}")
    print(f"Diff in means:          {overlap_sue.mean() - control_sue.mean():+.4f}")
    print(f"Welch t-test:           t={t_stat:.2f}, p={p_val:.4f}")
    beat_rate = (result_df["sue"] > 0).mean()
    print(f"Beat rate (SUE > 0):    {beat_rate:.1%}")


# ---------------------------------------------------------------------------
# 2. M&A alignment
# ---------------------------------------------------------------------------

def analyze_ma_alignment(
    signals: pd.DataFrame,
    sdc_df: pd.DataFrame,
    stocknames: pd.DataFrame,
    pre_window: int  = 30,
    post_window: int = 5,
) -> pd.DataFrame:
    """
    Test whether overlap signals cluster in the pre-announcement window
    of M&A deals.

    Parameters
    ----------
    signals      : Overlap signals (permno, entry_date, c_trans_date)
    sdc_df       : SDC M&A table (target_cusip8, acquiror_cusip8, announce_date)
    stocknames   : CRSP stocknames for CUSIP → PERMNO
    pre_window   : Days before announcement to consider
    post_window  : Days after announcement to consider

    Returns
    -------
    DataFrame of matched (signal, M&A deal) pairs
    """
    # Map SDC CUSIPs to PERMNO
    sn = stocknames[["ncusip", "permno", "namedt", "nameenddt"]].dropna(subset=["ncusip"])
    sdc = sdc_df.copy()
    sdc["announce_date"] = pd.to_datetime(sdc["announce_date"])

    # Map target PERMNO
    sdc = pd.merge(
        sdc,
        sn.rename(columns={"ncusip": "target_cusip8", "permno": "target_permno"}),
        on="target_cusip8", how="left",
    )
    date_ok = (
        (sdc["announce_date"] >= sdc["namedt"]) &
        (sdc["announce_date"] <= sdc["nameenddt"])
    )
    sdc = sdc[date_ok].drop_duplicates(subset=["target_cusip8", "announce_date"]).copy()
    sdc = sdc.dropna(subset=["target_permno"])
    sdc["target_permno"] = sdc["target_permno"].astype(int)

    matches = []
    for _, sig in signals.iterrows():
        perm  = int(sig["permno"])
        # Use congress transaction date as the reference (trade, not disclosure)
        trade_date = pd.Timestamp(sig.get("c_trans_date", sig["entry_date"]))

        deals = sdc[
            (sdc["target_permno"] == perm) &
            (sdc["announce_date"] >= trade_date - pd.Timedelta(days=pre_window)) &
            (sdc["announce_date"] <= trade_date + pd.Timedelta(days=post_window))
        ]

        for _, deal in deals.iterrows():
            days_prior = (deal["announce_date"] - trade_date).days
            matches.append({
                "permno":       perm,
                "entry_date":   sig["entry_date"],
                "c_trans_date": trade_date,
                "announce_date":deal["announce_date"],
                "deal_value":   deal.get("deal_value", np.nan),
                "days_prior":   days_prior,
            })

    match_df = pd.DataFrame(matches)

    total_signals = len(signals)
    n_matched     = len(match_df)
    base_rate     = len(sdc) / max(1, total_signals * 60)  # rough base rate

    print("\n=== M&A Alignment ===")
    print(f"Total overlap signals:    {total_signals:,}")
    print(f"Signals near M&A event:   {n_matched:,}  ({n_matched/total_signals:.2%})")
    print(f"Window: [{-pre_window}, +{post_window}] days around announcement")
    if n_matched > 0:
        print(f"Avg days prior to ann:    {match_df['days_prior'].mean():.1f}")

    return match_df


# ---------------------------------------------------------------------------
# 3. Government contract alignment — CAR analysis
# ---------------------------------------------------------------------------

def analyze_contract_alignment(
    signals: pd.DataFrame,
    contracts_df: pd.DataFrame,
    crsp_daily: pd.DataFrame,
    pre_window:  int = 5,
    post_window: int = 30,
    min_award:   float = 10_000_000,
) -> pd.DataFrame:
    """
    Compute Cumulative Abnormal Return (CAR) around government contract awards
    for stocks that had a prior Overlap Signal.

    Abnormal return = stock return − market return (simple market-adjusted model).

    Parameters
    ----------
    signals      : Overlap signals with (permno, entry_date)
    contracts_df : Contracts with (permno, award_date, total_award)
    crsp_daily   : CRSP daily data (permno, date, ret)
    pre_window   : Days before award date to start CAR window
    post_window  : Days after award date to end CAR window
    min_award    : Minimum contract size to include

    Returns
    -------
    DataFrame with permno, award_date, car, prior_signal_days
    """
    contracts = contracts_df[
        contracts_df["award_amount"] >= min_award
    ].copy()
    contracts["award_date"] = pd.to_datetime(contracts["award_date"])

    # Build daily market return (equal-weighted)
    market_ret = (
        crsp_daily.groupby("date")["ret"]
        .mean()
        .rename("market_ret")
    )

    # For fast lookup, index crsp_daily by (permno, date)
    ret_lookup = crsp_daily.set_index(["permno", "date"])["ret"].astype(float)

    # Find signals that occurred before each contract award (within 90 days)
    prior_window = 90
    results = []

    for _, contract in contracts.iterrows():
        perm       = int(contract.get("permno", -1))
        award_date = contract["award_date"]

        if perm == -1:
            continue

        # Check if there is a prior overlap signal for this stock
        prior_signals = signals[
            (signals["permno"] == perm) &
            (signals["entry_date"] <= award_date) &
            (signals["entry_date"] >= award_date - pd.Timedelta(days=prior_window))
        ]
        has_prior_signal  = len(prior_signals) > 0
        prior_signal_days = (
            (award_date - prior_signals["entry_date"].max()).days
            if has_prior_signal else np.nan
        )

        # Compute CAR over the event window
        event_start = award_date - pd.Timedelta(days=pre_window)
        event_end   = award_date + pd.Timedelta(days=post_window)

        stock_rets  = ret_lookup.loc[
            ret_lookup.index.get_level_values("permno") == perm
        ].loc[
            lambda s: (s.index.get_level_values("date") >= event_start) &
                      (s.index.get_level_values("date") <= event_end)
        ]

        mkt_window = market_ret.loc[
            (market_ret.index >= event_start) & (market_ret.index <= event_end)
        ]

        if len(stock_rets) < 5:
            continue

        # Align on date
        ar = stock_rets.reset_index(level="permno", drop=True) - mkt_window
        car = ar.sum()

        results.append({
            "permno":            perm,
            "award_date":        award_date,
            "award_amount":      contract["total_award"] if "total_award" in contract else contract.get("award_amount"),
            "has_prior_signal":  has_prior_signal,
            "prior_signal_days": prior_signal_days,
            "car":               car,
            "n_event_days":      len(stock_rets),
        })

    result_df = pd.DataFrame(results)

    if result_df.empty:
        print("No contract events found.")
        return result_df

    _print_contract_summary(result_df)
    return result_df


def _print_contract_summary(df: pd.DataFrame) -> None:
    overlap_car   = df[df["has_prior_signal"]]["car"].dropna()
    no_signal_car = df[~df["has_prior_signal"]]["car"].dropna()

    print("\n=== Contract Award Alignment ===")
    print(f"Total contract events analyzed:          {len(df):,}")
    print(f"Events with prior overlap signal:        {df['has_prior_signal'].sum():,}")
    print(f"Mean CAR (prior overlap signal):         {overlap_car.mean():+.4f}")
    print(f"Mean CAR (no prior overlap signal):      {no_signal_car.mean():+.4f}")

    if len(overlap_car) >= 5 and len(no_signal_car) >= 5:
        t_stat, p_val = stats.ttest_ind(overlap_car, no_signal_car, equal_var=False)
        print(f"Welch t-test (overlap vs. no signal):    t={t_stat:.2f}, p={p_val:.4f}")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("event_study.py loaded OK — run via notebooks for live data.")
