"""
factor_regression.py — Fama-French 3-Factor OLS regression.

Tests whether the Overlap Strategy generates statistically significant
alpha (intercept) beyond market, size, and value factor exposures.

Model:
  Rp - Rf = α + β1(Mkt-Rf) + β2(SMB) + β3(HML) + ε

Outputs a clean summary table and annualized alpha with t-statistic.
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from typing import Optional


# ---------------------------------------------------------------------------
# Main regression function
# ---------------------------------------------------------------------------

def run_ff3_regression(
    portfolio_returns: pd.Series,
    ff_factors: pd.DataFrame,
    label: str = "Overlap Strategy",
) -> dict:
    """
    Run Fama-French 3-Factor regression on a portfolio's daily returns.

    Parameters
    ----------
    portfolio_returns : pd.Series of daily decimal returns, indexed by date.
    ff_factors        : pd.DataFrame with columns [mktrf, smb, hml, rf],
                        indexed by date, values in decimal form.
                        (From wrds_loader.load_ff_factors)
    label             : Name for display purposes.

    Returns
    -------
    dict with keys:
        model, alpha_daily, alpha_annual, alpha_tstat, alpha_pval,
        beta_mkt, beta_smb, beta_hml,
        r_squared, n_obs, summary_text
    """
    # Align series on common dates
    aligned = pd.concat(
        [portfolio_returns.rename("port_ret"), ff_factors],
        axis=1,
        join="inner",
    ).dropna()

    if len(aligned) < 30:
        raise ValueError(
            f"Too few observations for regression: {len(aligned)} rows after alignment. "
            "Check that portfolio_returns and ff_factors share overlapping dates."
        )

    aligned["excess_ret"] = aligned["port_ret"] - aligned["rf"]

    # Newey-West (HAC) standard errors: overlapping 60-day holdings make daily
    # portfolio returns autocorrelated, so plain OLS errors overstate significance.
    model = smf.ols(
        formula="excess_ret ~ mktrf + smb + hml",
        data=aligned,
    ).fit(cov_type="HAC", cov_kwds={"maxlags": 60})

    alpha_daily  = model.params["Intercept"]
    alpha_annual = (1 + alpha_daily) ** 252 - 1
    alpha_tstat  = model.tvalues["Intercept"]
    alpha_pval   = model.pvalues["Intercept"]

    result = {
        "label":        label,
        "model":        model,
        "alpha_daily":  round(alpha_daily,  6),
        "alpha_annual": round(alpha_annual, 4),
        "alpha_tstat":  round(alpha_tstat,  3),
        "alpha_pval":   round(alpha_pval,   4),
        "beta_mkt":     round(model.params.get("mktrf", np.nan), 3),
        "beta_smb":     round(model.params.get("smb",   np.nan), 3),
        "beta_hml":     round(model.params.get("hml",   np.nan), 3),
        "r_squared":    round(model.rsquared, 4),
        "n_obs":        int(model.nobs),
        "summary_text": str(model.summary()),
    }

    _print_result(result)
    return result


def _print_result(r: dict) -> None:
    sig = ""
    if r["alpha_pval"] < 0.01:
        sig = "***"
    elif r["alpha_pval"] < 0.05:
        sig = "**"
    elif r["alpha_pval"] < 0.10:
        sig = "*"

    print(f"\n{'='*55}")
    print(f"  FF3 Regression: {r['label']}")
    print(f"{'='*55}")
    print(f"  α (daily):   {r['alpha_daily']:+.6f}")
    print(f"  α (annual):  {r['alpha_annual']:+.2%}  [t={r['alpha_tstat']:.2f}, p={r['alpha_pval']:.4f}]{sig}")
    print(f"  β(Mkt-Rf):   {r['beta_mkt']:.3f}")
    print(f"  β(SMB):      {r['beta_smb']:.3f}")
    print(f"  β(HML):      {r['beta_hml']:.3f}")
    print(f"  R²:          {r['r_squared']:.4f}")
    print(f"  N obs:       {r['n_obs']:,}")
    print(f"{'='*55}\n")


# ---------------------------------------------------------------------------
# Compare multiple strategies side-by-side
# ---------------------------------------------------------------------------

def compare_strategies(
    strategies: dict[str, pd.Series],
    ff_factors: pd.DataFrame,
) -> pd.DataFrame:
    """
    Run FF3 regression for multiple strategy return series and
    return a comparison table.

    Parameters
    ----------
    strategies : dict mapping label → daily return Series
    ff_factors : Fama-French factors DataFrame (date-indexed, decimal)

    Returns
    -------
    pd.DataFrame with one row per strategy
    """
    rows = []
    for label, rets in strategies.items():
        try:
            r = run_ff3_regression(rets, ff_factors, label=label)
            rows.append({
                "Strategy":    label,
                "α (Annual)":  f"{r['alpha_annual']:+.2%}",
                "t-stat (α)":  r["alpha_tstat"],
                "p-val (α)":   r["alpha_pval"],
                "β(Mkt)":      r["beta_mkt"],
                "β(SMB)":      r["beta_smb"],
                "β(HML)":      r["beta_hml"],
                "R²":          r["r_squared"],
                "N obs":       r["n_obs"],
            })
        except Exception as e:
            print(f"  Could not regress {label!r}: {e}")

    return pd.DataFrame(rows).set_index("Strategy")


# ---------------------------------------------------------------------------
# Rolling alpha
# ---------------------------------------------------------------------------

def rolling_alpha(
    portfolio_returns: pd.Series,
    ff_factors: pd.DataFrame,
    window: int = 252,
) -> pd.Series:
    """
    Compute rolling daily alpha from a rolling FF3 regression.

    Parameters
    ----------
    portfolio_returns : daily return Series
    ff_factors        : FF factors DataFrame
    window            : rolling window in trading days

    Returns
    -------
    pd.Series of daily alpha estimates (one per rolling window end date)
    """
    aligned = pd.concat(
        [portfolio_returns.rename("port_ret"), ff_factors],
        axis=1, join="inner",
    ).dropna()
    aligned["excess_ret"] = aligned["port_ret"] - aligned["rf"]

    alphas = pd.Series(index=aligned.index, dtype=float)

    for i in range(window, len(aligned) + 1):
        sub = aligned.iloc[i - window: i]
        try:
            m = smf.ols("excess_ret ~ mktrf + smb + hml", data=sub).fit()
            alphas.iloc[i - 1] = m.params["Intercept"]
        except Exception:
            pass

    return alphas.dropna()


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    np.random.seed(42)
    n   = 1260  # ~5 years of trading days
    idx = pd.bdate_range("2020-01-01", periods=n)

    # Synthetic strategy returns (positive alpha embedded)
    strategy_rets = pd.Series(
        0.0003 + np.random.normal(0, 0.01, n), index=idx
    )

    # Synthetic FF factors
    ff = pd.DataFrame({
        "mktrf": np.random.normal(0.0003, 0.01, n),
        "smb":   np.random.normal(0.0001, 0.005, n),
        "hml":   np.random.normal(0.0001, 0.005, n),
        "rf":    np.full(n, 0.000018),  # ~4.5% annualized
    }, index=idx)

    result = run_ff3_regression(strategy_rets, ff, label="Synthetic Test")
    print(f"Alpha significant: {result['alpha_pval'] < 0.05}")
