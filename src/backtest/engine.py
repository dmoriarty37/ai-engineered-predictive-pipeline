"""
backtest/engine.py — Event-driven portfolio backtest engine.

Design:
  - Daily rebalancing: each morning, open new positions and close expired ones.
  - Equal-weighted portfolio: N active positions each get 1/N of capital.
  - Transaction costs: `txn_cost_bps` basis points applied on each open and close.
  - Returns a daily portfolio return series for downstream Fama-French analysis.

Inputs:
  - signals  : DataFrame from overlap_signal.generate_signals()
  - crsp_daily: DataFrame from wrds_loader.load_crsp_daily()

Output:
  - portfolio_returns: pd.Series of daily returns indexed by date
  - trades_log:        DataFrame recording every open/close event
  - metrics:           dict of performance statistics
"""

import pandas as pd
import numpy as np
from typing import Optional

from src.config import CFG


# ---------------------------------------------------------------------------
# Main backtest runner
# ---------------------------------------------------------------------------

def run_backtest(
    signals: pd.DataFrame,
    crsp_daily: pd.DataFrame,
    txn_cost_bps: Optional[float] = None,
) -> tuple[pd.Series, pd.DataFrame, dict]:
    """
    Simulate the Overlap Strategy over the full signal set.

    Parameters
    ----------
    signals     : Output of generate_signals() — must have
                  permno, entry_date, exit_date columns.
    crsp_daily  : CRSP daily stock file with permno, date, ret columns.
    txn_cost_bps: One-way transaction cost in basis points.
                  Defaults to config value.

    Returns
    -------
    portfolio_returns : pd.Series  (daily, decimal)
    trades_log        : pd.DataFrame  (one row per open/close)
    metrics           : dict
    """
    cost_bps = txn_cost_bps if txn_cost_bps is not None else CFG["strategy"]["txn_cost_bps"]
    cost_one_way = cost_bps / 10_000.0

    # Build a (permno, date) → ret lookup for fast access
    ret_lookup = (
        crsp_daily
        .set_index(["permno", "date"])["ret"]
        .astype(float)
    )

    # All trading dates in the CRSP universe
    trading_dates = pd.DatetimeIndex(sorted(crsp_daily["date"].unique()))

    # Restrict to dates within our signal range
    if not signals.empty:
        backtest_start = signals["entry_date"].min()
        backtest_end   = signals["exit_date"].max()
        trading_dates  = trading_dates[
            (trading_dates >= backtest_start) &
            (trading_dates <= backtest_end)
        ]

    # Build signal lookup: entry_date → list of signals opening that day
    sig_by_entry = signals.groupby("entry_date")

    # Active positions: {permno: (signal_id, exit_date)}. A position opened at
    # the close of entry_date earns returns from the next trading day through
    # the close of exit_date. A repeat signal on a held stock is ignored and
    # cannot close the original position early.
    active_positions: dict[int, tuple[int, pd.Timestamp]] = {}

    daily_returns: list[float] = []
    log_rows: list[dict] = []

    for today in trading_dates:
        # --- Earn today's return on positions held coming into today ---
        n = len(active_positions)
        if n == 0:
            port_ret = 0.0
        else:
            stock_rets = []
            for perm in active_positions:
                try:
                    r = ret_lookup.loc[(perm, today)]
                    if pd.isna(r):
                        r = 0.0
                except KeyError:
                    r = 0.0  # Delisted / data gap — treat as flat
                stock_rets.append(float(r))
            port_ret = float(np.mean(stock_rets))

        # --- Close positions expiring today (sold at today's close) ---
        closing = [perm for perm, (_, exit_d) in active_positions.items() if exit_d <= today]
        n_before_close = len(active_positions)
        for perm in closing:
            sid, _ = active_positions.pop(perm)
            log_rows.append({"date": today, "permno": perm, "action": "close",
                             "signal_id": sid, "cost": -cost_one_way})

        # --- Open new positions (bought at today's close) ---
        opened = 0
        if today in sig_by_entry.groups:
            for _, sig in sig_by_entry.get_group(today).iterrows():
                perm = int(sig["permno"])
                if perm not in active_positions:
                    active_positions[perm] = (int(sig["signal_id"]), pd.Timestamp(sig["exit_date"]))
                    opened += 1
                    log_rows.append({"date": today, "permno": perm, "action": "open",
                                     "signal_id": int(sig["signal_id"]), "cost": -cost_one_way})

        # --- Transaction costs, weighted by each traded position's portfolio share ---
        cost = 0.0
        if closing and n_before_close:
            cost += cost_one_way * len(closing) / n_before_close
        if opened:
            cost += cost_one_way * opened / len(active_positions)
        daily_returns.append(port_ret - cost)

    port_series = pd.Series(daily_returns, index=trading_dates)

    trades_log = pd.DataFrame(log_rows) if log_rows else pd.DataFrame(
        columns=["date", "permno", "action", "signal_id", "cost"]
    )

    metrics = compute_metrics(port_series)
    return port_series, trades_log, metrics


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------

def compute_metrics(port_returns: pd.Series) -> dict:
    """
    Compute standard performance metrics for a daily return series.

    Parameters
    ----------
    port_returns : pd.Series of daily decimal returns

    Returns
    -------
    dict with keys: cagr, sharpe, max_drawdown, calmar, win_rate,
                    total_return, annualized_vol, num_days
    """
    r = port_returns.dropna()
    if len(r) == 0:
        return {}

    n_days       = len(r)
    total_return = (1 + r).prod() - 1
    n_years      = n_days / 252.0
    cagr         = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0.0

    ann_vol = r.std() * np.sqrt(252)
    sharpe  = (r.mean() * 252) / ann_vol if ann_vol > 0 else 0.0

    # Max drawdown
    wealth = (1 + r).cumprod()
    peak   = wealth.cummax()
    drawdown = (wealth - peak) / peak
    max_dd = drawdown.min()

    calmar   = cagr / abs(max_dd) if max_dd != 0 else np.nan
    win_rate = (r > 0).mean()

    return {
        "cagr":           round(cagr,         4),
        "total_return":   round(total_return, 4),
        "sharpe":         round(sharpe,       3),
        "max_drawdown":   round(max_dd,       4),
        "calmar":         round(calmar,       3) if not np.isnan(calmar) else np.nan,
        "win_rate":       round(win_rate,     3),
        "annualized_vol": round(ann_vol,      4),
        "num_days":       n_days,
    }


# ---------------------------------------------------------------------------
# Benchmark: pure insider buy strategy
# ---------------------------------------------------------------------------

def run_insider_benchmark(
    insider_df: pd.DataFrame,
    crsp_daily: pd.DataFrame,
    holding_period: Optional[int] = None,
    txn_cost_bps: Optional[float] = None,
) -> tuple[pd.Series, dict]:
    """
    Baseline: buy on insider FILE_DATE, hold for holding_period days.
    No congressional filter applied.
    """
    from src.signals.overlap_signal import (
        build_trading_calendar,
        next_trading_day,
        nth_trading_day_after,
    )

    holding = holding_period or CFG["strategy"]["holding_period_days"]
    calendar = build_trading_calendar(crsp_daily)

    rows = []
    for _, ins in insider_df.iterrows():
        entry = next_trading_day(ins["file_date"], calendar)
        if entry is None:
            continue
        exit_ = nth_trading_day_after(entry, holding, calendar)
        if exit_ is None:
            continue
        rows.append({
            "permno":     int(ins["permno"]),
            "entry_date": entry,
            "exit_date":  exit_,
            "signal_id":  len(rows),
            "signal_type": "insider_only",
        })

    bench_signals = pd.DataFrame(rows)
    port, log, metrics = run_backtest(bench_signals, crsp_daily, txn_cost_bps)
    return port, metrics


# ---------------------------------------------------------------------------
# Benchmark: pure congress buy strategy
# ---------------------------------------------------------------------------

def run_congress_benchmark(
    congress_df: pd.DataFrame,
    crsp_daily: pd.DataFrame,
    holding_period: Optional[int] = None,
    txn_cost_bps: Optional[float] = None,
) -> tuple[pd.Series, dict]:
    """
    Baseline: buy on congress DISCLOSURE_DATE, hold for holding_period days.
    No insider filter applied.
    """
    from src.signals.overlap_signal import (
        build_trading_calendar,
        next_trading_day,
        nth_trading_day_after,
    )

    holding  = holding_period or CFG["strategy"]["holding_period_days"]
    calendar = build_trading_calendar(crsp_daily)

    rows = []
    for _, c in congress_df.iterrows():
        entry = next_trading_day(c["disclosure_date"], calendar)
        if entry is None:
            continue
        exit_ = nth_trading_day_after(entry, holding, calendar)
        if exit_ is None:
            continue
        rows.append({
            "permno":     int(c["permno"]),
            "entry_date": entry,
            "exit_date":  exit_,
            "signal_id":  len(rows),
            "signal_type": "congress_only",
        })

    bench_signals = pd.DataFrame(rows)
    port, log, metrics = run_backtest(bench_signals, crsp_daily, txn_cost_bps)
    return port, metrics


# ---------------------------------------------------------------------------
# Equity curve helpers
# ---------------------------------------------------------------------------

def to_wealth_index(port_returns: pd.Series, initial: float = 1.0) -> pd.Series:
    """Convert a daily return series to a cumulative wealth index."""
    return initial * (1 + port_returns.fillna(0)).cumprod()


def rolling_sharpe(port_returns: pd.Series, window: int = 126) -> pd.Series:
    """Compute rolling annualized Sharpe ratio."""
    roll_mean = port_returns.rolling(window).mean() * 252
    roll_std  = port_returns.rolling(window).std() * np.sqrt(252)
    return roll_mean / roll_std.replace(0, np.nan)


def drawdown_series(port_returns: pd.Series) -> pd.Series:
    """Compute the drawdown series from a daily return series."""
    wealth = to_wealth_index(port_returns)
    peak   = wealth.cummax()
    return (wealth - peak) / peak


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Synthetic test: random returns to verify metric math
    np.random.seed(42)
    n = 500
    fake_dates   = pd.bdate_range("2022-01-01", periods=n)
    fake_returns = pd.Series(
        np.random.normal(0.0005, 0.01, n), index=fake_dates
    )
    metrics = compute_metrics(fake_returns)
    print("Synthetic metrics:")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v}")
