"""
data_cleaner.py
----------------
Phase 1 - Step 2: Clean Data

Generic, dataset-agnostic cleaning routine for business data (sales,
finance, marketing, etc.). Keeps a log of every change made so the
report can later say "3 duplicate rows removed, 12 missing values
filled" instead of silently mutating the data.
"""

import pandas as pd
import numpy as np


class CleaningReport:
    """Tracks what the cleaner actually did, for transparency in the final report."""

    def __init__(self):
        self.steps: list[str] = []

    def log(self, message: str):
        self.steps.append(message)

    def as_dict(self) -> dict:
        return {"cleaning_steps": self.steps}


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """
    Runs a standard cleaning pipeline:
      1. Strip whitespace from column names & string cells
      2. Drop fully-empty rows/columns
      3. Remove exact duplicate rows
      4. Attempt to parse date-like columns
      5. Coerce numeric-looking object columns to numeric
      6. Fill/flag missing values

    Returns the cleaned DataFrame plus a CleaningReport describing changes.
    """
    report = CleaningReport()
    df = df.copy()
    original_rows = len(df)

    # 1. Normalize column names
    df.columns = [str(c).strip() for c in df.columns]
    report.log("Standardized column names (trimmed whitespace).")

    # Strip whitespace on string cells
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan, "None": np.nan, "": np.nan})

    # 2. Drop fully empty rows/columns
    empty_cols = df.columns[df.isna().all()].tolist()
    if empty_cols:
        df = df.drop(columns=empty_cols)
        report.log(f"Dropped {len(empty_cols)} fully empty column(s): {empty_cols}")

    before = len(df)
    df = df.dropna(how="all")
    if before != len(df):
        report.log(f"Dropped {before - len(df)} fully empty row(s).")

    # 3. Remove duplicates
    dup_count = df.duplicated().sum()
    if dup_count:
        df = df.drop_duplicates()
        report.log(f"Removed {dup_count} duplicate row(s).")

    # 4. Try to parse date-like columns (by name heuristic)
    date_like = [c for c in df.columns if any(k in c.lower() for k in ("date", "time", "created", "updated"))]
    for col in date_like:
        try:
            parsed = pd.to_datetime(df[col], errors="coerce")
            # only keep the conversion if it actually parsed most values
            if parsed.notna().mean() > 0.7:
                df[col] = parsed
                report.log(f"Parsed '{col}' as datetime.")
        except Exception:
            pass

    # 5. Coerce numeric-looking object columns
    remaining_obj_cols = df.select_dtypes(include="object").columns
    for col in remaining_obj_cols:
        coerced = pd.to_numeric(
            df[col].astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False),
            errors="coerce",
        )
        if coerced.notna().mean() > 0.9 and df[col].notna().any():
            df[col] = coerced
            report.log(f"Converted '{col}' to numeric.")

    # 6. Handle remaining missing values
    missing_summary = df.isna().sum()
    missing_summary = missing_summary[missing_summary > 0]
    for col, count in missing_summary.items():
        if pd.api.types.is_numeric_dtype(df[col]):
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            report.log(f"Filled {count} missing value(s) in '{col}' with median ({median_val:.2f}).")
        else:
            df[col] = df[col].fillna("Unknown")
            report.log(f"Filled {count} missing value(s) in '{col}' with 'Unknown'.")

    report.log(f"Final shape: {len(df)} rows x {len(df.columns)} columns (started with {original_rows} rows).")

    return df, report


if __name__ == "__main__":
    import sys
    from data_loader import load_data

    if len(sys.argv) < 2:
        print("Usage: python data_cleaner.py <path_to_file>")
        sys.exit(1)

    raw = load_data(sys.argv[1])
    cleaned, rep = clean_data(raw)
    print("\n".join(rep.steps))
    print(cleaned.head())
