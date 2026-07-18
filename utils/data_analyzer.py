"""
data_analyzer.py
------------------
Phase 1 - Step 3: Analyze Data

Produces a structured, JSON-serializable analysis summary from a cleaned
DataFrame: column types, descriptive stats, correlations, trends over
time, and top categorical breakdowns. This structured dict is what gets
handed to the LLM in Phase 2 (much cheaper/more reliable than dumping
raw rows into a prompt).
"""

import pandas as pd


_ID_LIKE_HINTS = ("id", "_no", "number", "code", "zip", "postal")


def _is_id_like(col_name: str, series: pd.Series) -> bool:
    """Heuristic: columns like customer_id, order_no are identifiers, not measures."""
    name_hits = any(h in col_name.lower() for h in _ID_LIKE_HINTS)
    # near-unique integer columns are usually IDs even without a name hint
    near_unique = series.nunique() > 0.9 * len(series) and pd.api.types.is_integer_dtype(series)
    return name_hits or near_unique


def _detect_column_roles(df: pd.DataFrame) -> dict:
    all_numeric = df.select_dtypes(include="number").columns.tolist()
    numeric_cols = [c for c in all_numeric if not _is_id_like(c, df[c])]
    # fall back to all numeric columns if everything got filtered as ID-like
    if not numeric_cols:
        numeric_cols = all_numeric

    date_cols = df.select_dtypes(include="datetime").columns.tolist()
    categorical_cols = [
        c for c in df.select_dtypes(include="object").columns
        if df[c].nunique() <= max(20, int(len(df) * 0.05))
    ]
    return {"numeric": numeric_cols, "datetime": date_cols, "categorical": categorical_cols}


def analyze_data(df: pd.DataFrame, top_n: int = 5) -> dict:
    """
    Returns a dict summarizing the dataset:
      - shape, column roles
      - descriptive stats for numeric columns
      - top categories for categorical columns
      - correlations between numeric columns
      - trend over time (if a datetime column exists)
    """
    roles = _detect_column_roles(df)
    analysis: dict = {
        "shape": {"rows": len(df), "columns": len(df.columns)},
        "column_roles": roles,
        "numeric_summary": {},
        "categorical_summary": {},
        "correlations": {},
        "time_trend": None,
    }

    # Descriptive stats for numeric columns
    for col in roles["numeric"]:
        s = df[col]
        analysis["numeric_summary"][col] = {
            "mean": round(float(s.mean()), 2),
            "median": round(float(s.median()), 2),
            "std": round(float(s.std()), 2) if len(s) > 1 else 0.0,
            "min": round(float(s.min()), 2),
            "max": round(float(s.max()), 2),
            "sum": round(float(s.sum()), 2),
        }

    # Top categories for categorical columns
    for col in roles["categorical"]:
        counts = df[col].value_counts().head(top_n)
        analysis["categorical_summary"][col] = counts.to_dict()

    # Correlations (only if 2+ numeric columns)
    if len(roles["numeric"]) >= 2:
        corr = df[roles["numeric"]].corr().round(2)
        analysis["correlations"] = corr.to_dict()

    # Time trend: pick first datetime col + first numeric col
    if roles["datetime"] and roles["numeric"]:
        date_col = roles["datetime"][0]
        value_col = roles["numeric"][0]
        trend_df = (
            df[[date_col, value_col]]
            .dropna()
            .set_index(date_col)
            .resample("ME")[value_col]
            .sum()
        )
        analysis["time_trend"] = {
            "date_column": date_col,
            "value_column": value_col,
            "monthly_totals": {str(k.date()): round(float(v), 2) for k, v in trend_df.items()},
        }

    return analysis


if __name__ == "__main__":
    import sys
    import json
    from data_loader import load_data
    from data_cleaner import clean_data

    if len(sys.argv) < 2:
        print("Usage: python data_analyzer.py <path_to_file>")
        sys.exit(1)

    raw = load_data(sys.argv[1])
    cleaned, _ = clean_data(raw)
    result = analyze_data(cleaned)
    print(json.dumps(result, indent=2, default=str))
