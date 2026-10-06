"""
company_matcher.py — Fuzzy name matching for USASpending → CRSP PERMNO.

Uses Jaro-Winkler similarity (via jellyfish) to match standardized
USASpending recipient names against CRSP COMNAM.

Output: DataFrame mapping (recipient_name → permno) saved as parquet.
"""

import re
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

try:
    import jellyfish
except ImportError:
    raise ImportError("Install jellyfish: pip install jellyfish")

from src.config import CFG

# ---------------------------------------------------------------------------
# Name standardization
# ---------------------------------------------------------------------------

_NOISE_WORDS = re.compile(
    r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|llc|lp|"
    r"plc|group|holdings|holding|international|intl|enterprises|enterprise|"
    r"technologies|technology|tech|systems|solutions|services|global|"
    r"industries|industry|associates|consulting|partners|ventures)\b",
    re.IGNORECASE,
)
_NON_ALPHA = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE = re.compile(r"\s+")


def standardize_name(name: str) -> str:
    """
    Normalize a company name for fuzzy matching.

    Steps:
      1. Lowercase
      2. Remove punctuation
      3. Remove common corporate suffixes/noise words
      4. Collapse whitespace
      5. Strip
    """
    if not isinstance(name, str):
        return ""
    s = name.lower()
    s = _NON_ALPHA.sub(" ", s)
    s = _NOISE_WORDS.sub(" ", s)
    s = _MULTI_SPACE.sub(" ", s)
    return s.strip()


# ---------------------------------------------------------------------------
# Fuzzy matching engine
# ---------------------------------------------------------------------------

def fuzzy_match_contracts(
    usaspending_df: pd.DataFrame,
    stocknames_df: pd.DataFrame,
    threshold: float = 0.92,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Match USASpending recipient names to CRSP COMNAM via Jaro-Winkler.

    Parameters
    ----------
    usaspending_df : DataFrame with 'recipient_name' column
    stocknames_df  : DataFrame with 'comnam' and 'permno' columns
                     (from crsp.stocknames)
    threshold      : Minimum Jaro-Winkler score to accept a match (0-1)
    save_path      : Optional path to save the mapping table as parquet

    Returns
    -------
    DataFrame with columns:
        recipient_name, permno, matched_comnam, jw_score
    """
    # Build unique name sets
    usaspending_names = (
        usaspending_df["recipient_name"]
        .dropna()
        .unique()
        .tolist()
    )

    # Use unique (comnam, permno) pairs from stocknames
    crsp_names = (
        stocknames_df[["comnam", "permno"]]
        .dropna(subset=["comnam"])
        .drop_duplicates(subset="comnam")
        .copy()
    )
    crsp_names["comnam_std"] = crsp_names["comnam"].apply(standardize_name)
    crsp_std_list = crsp_names["comnam_std"].tolist()
    crsp_permno_list = crsp_names["permno"].tolist()
    crsp_comnam_list = crsp_names["comnam"].tolist()

    results = []
    total = len(usaspending_names)
    print(f"Matching {total:,} unique USASpending names against {len(crsp_std_list):,} CRSP names...")

    for i, uname in enumerate(usaspending_names):
        if i % 1000 == 0 and i > 0:
            print(f"  Progress: {i:,}/{total:,}")

        uname_std = standardize_name(uname)
        if not uname_std:
            continue

        best_score = 0.0
        best_permno = None
        best_comnam = None

        for j, cname_std in enumerate(crsp_std_list):
            if not cname_std:
                continue
            score = jellyfish.jaro_winkler_similarity(uname_std, cname_std)
            if score > best_score:
                best_score = score
                best_permno = crsp_permno_list[j]
                best_comnam = crsp_comnam_list[j]

        if best_score >= threshold:
            results.append({
                "recipient_name":  uname,
                "permno":          int(best_permno),
                "matched_comnam":  best_comnam,
                "jw_score":        round(best_score, 4),
            })

    mapping_df = pd.DataFrame(results)
    n_matched = len(mapping_df)
    n_total   = len(usaspending_names)
    print(f"Matched {n_matched:,}/{n_total:,} recipients ({n_matched/n_total:.1%} match rate)")

    if save_path:
        out = Path(save_path)
    else:
        out = Path(CFG["paths"]["processed"]) / "usaspending_permno_map.parquet"

    out.parent.mkdir(parents=True, exist_ok=True)
    mapping_df.to_parquet(out, index=False)
    print(f"Saved mapping → {out}")

    return mapping_df


def apply_mapping(
    usaspending_df: pd.DataFrame,
    mapping_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join the fuzzy-matched PERMNO mapping back onto the contracts DataFrame.

    Returns contracts DataFrame with added 'permno' column.
    Unmatched rows are dropped.
    """
    merged = usaspending_df.merge(
        mapping_df[["recipient_name", "permno"]],
        on="recipient_name",
        how="left",
    )
    n_total  = len(merged)
    n_mapped = merged["permno"].notna().sum()
    print(f"  [company_matcher] {n_mapped:,}/{n_total:,} contract rows mapped to PERMNO")
    merged = merged.dropna(subset=["permno"])
    merged["permno"] = merged["permno"].astype(int)
    return merged.reset_index(drop=True)


def load_or_build_mapping(
    usaspending_df: pd.DataFrame,
    stocknames_df: pd.DataFrame,
    threshold: float = 0.92,
) -> pd.DataFrame:
    """
    Load an existing mapping from parquet if it exists,
    otherwise run the fuzzy match and save it.
    """
    cache_path = Path(CFG["paths"]["processed"]) / "usaspending_permno_map.parquet"
    if cache_path.exists():
        print(f"Loading cached USASpending→PERMNO mapping from {cache_path}")
        return pd.read_parquet(cache_path)
    return fuzzy_match_contracts(usaspending_df, stocknames_df, threshold)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Quick sanity check of the standardization
    test_names = [
        "LOCKHEED MARTIN CORPORATION",
        "Lockheed Martin Corp.",
        "BOEING CO",
        "The Boeing Company",
        "RAYTHEON TECHNOLOGIES INC",
        "RTX Corporation",
    ]
    for n in test_names:
        print(f"{n!r:45s} → {standardize_name(n)!r}")

    # Quick JW similarity check
    pairs = [
        ("lockheed martin", "lockheed martin"),
        ("boeing", "boeing co"),
        ("raytheon technologies", "rtx"),
    ]
    for a, b in pairs:
        score = jellyfish.jaro_winkler_similarity(a, b)
        print(f"JW({a!r}, {b!r}) = {score:.3f}")
