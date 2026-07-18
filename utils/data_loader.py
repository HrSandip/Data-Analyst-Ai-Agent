"""
data_loader.py
----------------
Phase 1 - Step 1: Read Data

Responsible for loading raw business data (CSV / Excel) into a pandas
DataFrame, regardless of which file type the user uploads.
"""

from pathlib import Path
import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


class DataLoadError(Exception):
    """Raised when a file can't be read or is an unsupported type."""


def load_data(file_path: str | Path, sheet_name: str | int | None = 0) -> pd.DataFrame:
    """
    Load a CSV or Excel file into a DataFrame.

    Args:
        file_path: path to the uploaded file (e.g. uploads/sales.csv)
        sheet_name: which sheet to read if it's an Excel file
                    (ignored for CSV). Defaults to the first sheet.

    Returns:
        pd.DataFrame with the raw data, unmodified.

    Raises:
        DataLoadError: if the file doesn't exist or the type is unsupported.
    """
    path = Path(file_path)

    if not path.exists():
        raise DataLoadError(f"File not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(
            f"Unsupported file type '{ext}'. Supported types: {SUPPORTED_EXTENSIONS}"
        )

    try:
        if ext == ".csv":
            df = pd.read_csv(path)
        else:  # .xlsx / .xls
            df = pd.read_excel(path, sheet_name=sheet_name)
    except Exception as e:
        raise DataLoadError(f"Failed to read {path.name}: {e}") from e

    if df.empty:
        raise DataLoadError(f"{path.name} was read successfully but contains no rows.")

    return df


def preview(df: pd.DataFrame, n: int = 5) -> dict:
    """Quick structural preview used by the agent / API to summarize a dataset."""
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "head": df.head(n).to_dict(orient="records"),
    }


if __name__ == "__main__":
    # quick manual test: python utils/data_loader.py path/to/file.csv
    import sys

    if len(sys.argv) < 2:
        print("Usage: python data_loader.py <path_to_file>")
        sys.exit(1)

    data = load_data(sys.argv[1])
    print(f"Loaded {len(data)} rows, {len(data.columns)} columns")
    print(data.head())
