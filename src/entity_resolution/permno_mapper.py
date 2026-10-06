"""
permno_mapper.py — Map disparate identifiers to CRSP PERMNO.

Two mapping stages:
  Stage 1: CUSIP (8-digit) → PERMNO  (for insider / TFN data)
  Stage 2: Ticker → PERMNO            (for congressional data)

Both stages use crsp.stocknames as the bridge, respecting date bounds
to correctly handle ticker reuse and corporate name changes.
"""

import pandas as pd
import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# Core mapping engine
# ---------------------------------------------------------------------------

class PermoMapper:
    """
    Encapsulates the stocknames reference table and exposes
    date-aware CUSIP → PERMNO and Ticker → PERMNO lookups.
    """

    def __init__(self, stocknames: pd.DataFrame):
        """
        Parameters
        ----------
        stocknames : DataFrame from wrds_loader.load_crsp_stocknames()
            Expected columns: permno, ncusip, ticker, comnam, namedt, nameenddt
        """
        self.stocknames = stocknames.copy()
        # Ensure datetime columns
        for col in ["namedt", "nameenddt"]:
            self.stocknames[col] = pd.to_datetime(self.stocknames[col])

        # Pre-build lookup indices for speed
        self._cusip_idx  = self._build_cusip_idx()
        self._ticker_idx = self._build_ticker_idx()

    # ------------------------------------------------------------------
    # Index builders
    # ------------------------------------------------------------------

    def _build_cusip_idx(self) -> pd.DataFrame:
        """Return stocknames rows that have a valid CUSIP."""
        return self.stocknames.dropna(subset=["ncusip"]).copy()

    def _build_ticker_idx(self) -> pd.DataFrame:
        """Return stocknames rows that have a valid ticker."""
        return self.stocknames.dropna(subset=["ticker"]).copy()

    # ------------------------------------------------------------------
    # Point-in-time lookups
    # ------------------------------------------------------------------

    def cusip_to_permno(
        self,
        cusip8: str,
        as_of_date: pd.Timestamp,
    ) -> Optional[int]:
        """
        Resolve an 8-digit CUSIP to PERMNO as of a specific date.
        Returns None if no match is found.
        """
        mask = (
            (self._cusip_idx["ncusip"] == cusip8)
            & (self._cusip_idx["namedt"]   <= as_of_date)
            & (self._cusip_idx["nameenddt"] >= as_of_date)
        )
        hits = self._cusip_idx.loc[mask, "permno"]
        return int(hits.iloc[0]) if len(hits) > 0 else None

    def ticker_to_permno(
        self,
        ticker: str,
        as_of_date: pd.Timestamp,
    ) -> Optional[int]:
        """
        Resolve a ticker symbol to PERMNO as of a specific date.
        Returns None if no match is found.
        """
        mask = (
            (self._ticker_idx["ticker"]    == ticker.upper())
            & (self._ticker_idx["namedt"]  <= as_of_date)
            & (self._ticker_idx["nameenddt"]>= as_of_date)
        )
        hits = self._ticker_idx.loc[mask, "permno"]
        return int(hits.iloc[0]) if len(hits) > 0 else None

    # ------------------------------------------------------------------
    # Batch mapping (vectorized where possible)
    # ------------------------------------------------------------------

    def map_insiders(self, insider_df: pd.DataFrame) -> pd.DataFrame:
        """
        Add a 'permno' column to an insider trades DataFrame.

        Expected columns: cusip8, tran_date
        Uses CUSIP → PERMNO (Stage 1).
        Rows that cannot be resolved are dropped with a warning.
        """
        df = insider_df.copy()
        df["tran_date"] = pd.to_datetime(df["tran_date"])
        df["cusip8"] = df["cusip8"].str[:8].str.upper()

        # Vectorized merge approach:
        # For each row, find the stocknames record where ncusip matches
        # and namedt <= tran_date <= nameenddt.
        merged = pd.merge(
            df.reset_index(),
            self._cusip_idx[["ncusip", "permno", "namedt", "nameenddt"]],
            left_on="cusip8",
            right_on="ncusip",
            how="left",
        )
        # Keep only rows where the transaction date falls in the valid window
        date_valid = (
            (merged["namedt"] <= merged["tran_date"])
            & (merged["nameenddt"] >= merged["tran_date"])
        )
        matched = merged[date_valid].copy()

        # If a CUSIP maps to multiple PERMNOs in the window (rare), take the first
        matched = matched.sort_values(["index", "namedt"]).drop_duplicates(
            subset="index", keep="first"
        )
        matched = matched.set_index("index")[["permno"]]

        df = df.join(matched)
        n_total  = len(df)
        n_mapped = df["permno"].notna().sum()
        n_drop   = n_total - n_mapped
        if n_drop:
            print(f"  [permno_mapper] Insider: {n_drop:,}/{n_total:,} rows unmapped (CUSIP not in stocknames)")
        df = df.dropna(subset=["permno"])
        df["permno"] = df["permno"].astype(int)
        return df.reset_index(drop=True)

    def map_congress(self, congress_df: pd.DataFrame) -> pd.DataFrame:
        """
        Add a 'permno' column to a congressional trades DataFrame.

        Expected columns: ticker, trans_date
        Uses Ticker → PERMNO (Stage 2).
        Rows that cannot be resolved are dropped with a warning.
        """
        df = congress_df.copy()
        df["trans_date"] = pd.to_datetime(df["trans_date"])
        df["ticker"] = df["ticker"].str.upper().str.strip()

        merged = pd.merge(
            df.reset_index(),
            self._ticker_idx[["ticker", "permno", "namedt", "nameenddt"]],
            on="ticker",
            how="left",
        )
        date_valid = (
            (merged["namedt"] <= merged["trans_date"])
            & (merged["nameenddt"] >= merged["trans_date"])
        )
        matched = merged[date_valid].copy()

        # Prefer records where shrcd is available and in (10, 11) — already filtered
        matched = matched.sort_values(["index", "namedt"]).drop_duplicates(
            subset="index", keep="first"
        )
        matched = matched.set_index("index")[["permno"]]

        df = df.join(matched)
        n_total  = len(df)
        n_mapped = df["permno"].notna().sum()
        n_drop   = n_total - n_mapped
        if n_drop:
            print(f"  [permno_mapper] Congress: {n_drop:,}/{n_total:,} rows unmapped (ticker not in stocknames)")
        df = df.dropna(subset=["permno"])
        df["permno"] = df["permno"].astype(int)
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Convenience: map CUSIP list to PERMNO (for SDC M&A)
    # ------------------------------------------------------------------

    def cusip_list_to_permno(
        self,
        cusip_series: pd.Series,
        date_series: pd.Series,
    ) -> pd.Series:
        """
        Vectorized CUSIP → PERMNO for a pd.Series of CUSIPs and dates.
        Returns a Series of PERMNOs (int, NaN where unmapped).
        """
        tmp = pd.DataFrame({
            "cusip8": cusip_series.str[:8].str.upper().values,
            "as_of":  pd.to_datetime(date_series).values,
        })
        merged = pd.merge(
            tmp.reset_index(),
            self._cusip_idx[["ncusip", "permno", "namedt", "nameenddt"]],
            left_on="cusip8",
            right_on="ncusip",
            how="left",
        )
        date_valid = (
            (merged["namedt"] <= merged["as_of"])
            & (merged["nameenddt"] >= merged["as_of"])
        )
        matched = (
            merged[date_valid]
            .sort_values(["index", "namedt"])
            .drop_duplicates("index", keep="first")
            .set_index("index")["permno"]
        )
        result = pd.Series(index=tmp.index, dtype="float64")
        result.update(matched)
        return result


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def build_mapper(stocknames: pd.DataFrame) -> PermoMapper:
    return PermoMapper(stocknames)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    from src.data_ingestion.wrds_loader import load_crsp_stocknames

    print("Loading stocknames from WRDS...")
    sn = load_crsp_stocknames()
    mapper = build_mapper(sn)

    # Test CUSIP lookup — Apple's historical CUSIP prefix
    permno = mapper.cusip_to_permno("03783310", pd.Timestamp("2023-01-15"))
    print(f"CUSIP 03783310 → PERMNO: {permno}")  # Should resolve to AAPL

    # Test ticker lookup
    permno2 = mapper.ticker_to_permno("AAPL", pd.Timestamp("2023-01-15"))
    print(f"Ticker AAPL → PERMNO: {permno2}")

    # Test ticker lookup across rename (FB → META)
    permno3 = mapper.ticker_to_permno("META", pd.Timestamp("2023-01-15"))
    permno4 = mapper.ticker_to_permno("FB",   pd.Timestamp("2021-01-15"))
    print(f"META (2023) → {permno3}, FB (2021) → {permno4}  (should be same PERMNO)")
