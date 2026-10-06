# Congressional & Insider Trade Overlap Strategy

**Question:** when a member of Congress and a corporate insider buy the same stock at around the same time, do the stock's returns that follow beat what its exposure to standard risk factors would explain?

Corporate insiders know their company. Members of Congress may know about policy. The hypothesis was that the two together are a stronger signal than either one alone.

## Result (2020–2024)

| Strategy | CAGR | Sharpe | FF3 alpha (annual) | t-stat (Newey-West) |
|---|---|---|---|---|
| Insider purchases only | 13.8% | 0.80 | **+4.2%** | **2.20** |
| Congress purchases only | 14.9% | 0.71 | | |
| **Overlap (Congress + insider)** | 9.2% | 0.46 | −3.8% | −0.76 |
| Market (CRSP) | 14.3% | 0.71 | | |

Insider purchases alone earn statistically significant alpha, which matches the academic literature. **Requiring a congressional buy as well adds no reliable alpha** across 587 overlap events. The most likely reasons:

- **Disclosure lag.** Insiders report within 2 business days; members of Congress have up to 45 days and often file late. Waiting for both disclosures means entering after most of the insider signal has been priced in.
- **Selection into large caps.** Stocks bought by both groups skew toward heavily covered large caps (Intel, Exxon, Nvidia), where insider information matters least. The overlap portfolio's market beta is about 1.0, against 0.65 for insider-only.

## Data

| Source | Use |
|---|---|
| CRSP daily stock file (WRDS) | Daily returns, 3M+ stock-days |
| Thomson Reuters insider filings (WRDS) | 57K open-market insider purchases |
| Senate eFD (efdsearch.senate.gov) | Senate periodic transaction reports |
| House Clerk (disclosures-clerk.house.gov) | 13K House trades parsed from official STOCK Act PDFs |
| Fama-French 3 factors (WRDS) | Risk adjustment |

WRDS data is licensed and **not included** in this repository.

## Method

1. **Signal.** A congressional purchase and an insider purchase in the same stock within 30 days of each other. Entry is the next trading day after the *later* of the two public disclosures, so no information is used before it was public.
2. **Backtest** (`src/backtest/engine.py`). Positions are bought at the close and held 60 calendar days, equal-weighted, with 10 bp one-way costs weighted by each position's share of the portfolio.
3. **Attribution** (`src/analysis/factor_regression.py`). A Fama-French 3-factor regression of daily excess returns. Newey-West (60-lag) standard errors account for the autocorrelation created by overlapping holdings.
4. **House data** (`src/data_ingestion/house_clerk.py`). Downloads the Clerk's yearly filing index, fetches every electronic periodic transaction report for 2020–2025, and parses the PDFs. 565 scanned paper filings are skipped.

## Revisions

An earlier version of this repository reported large negative alphas. A review of the code found three problems:

- **Transaction costs.** The full 10 bp was charged to the whole portfolio on every trade instead of being weighted by position size. This drove the insider-only benchmark to −99.6% CAGR.
- **Entry timing.** Positions earned the return of their entry day, a look-ahead bias. They now start earning the following day.
- **Standard errors.** Plain OLS standard errors overstated significance. They are now Newey-West.

House trades were also added; the original sample was Senate-only, with 135 events.

## Running it

```
pip install -r requirements.txt
# notebooks/01 pulls WRDS data (requires a WRDS account), then run 02 → 04
```

Built with Claude as an AI engineering partner.
