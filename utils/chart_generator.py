"""
chart_generator.py
---------------------
Phase 1 - Step 4: Create Charts

Generates a standard set of PNG charts from the cleaned data + the
structured analysis dict (from data_analyzer.py), and saves them to
/charts. Returns the file paths so the report builder (Phase 2/3) can
embed them.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt
import pandas as pd


def generate_charts(df: pd.DataFrame, analysis: dict, output_dir: str | Path = "charts") -> list[str]:
    """
    Creates a handful of standard charts based on what's available in the data:
      - Trend line (if a datetime + numeric column exist)
      - Top-N bar chart for the first categorical column
      - Correlation heatmap (if 2+ numeric columns)
      - Distribution histogram for the primary numeric column

    Returns a list of saved file paths (as strings).
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    roles = analysis["column_roles"]
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Trend line over time
    trend = analysis.get("time_trend")
    if trend:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        months = list(trend["monthly_totals"].keys())
        values = list(trend["monthly_totals"].values())
        ax.plot(months, values, marker="o", linewidth=2, color="#2563eb")
        ax.set_title(f"{trend['value_column']} Over Time")
        ax.set_xlabel("Month")
        ax.set_ylabel(trend["value_column"])
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        path = out_dir / "trend_over_time.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved_paths.append(str(path))

    # 2. Top-N bar chart for first categorical column
    if roles["categorical"]:
        cat_col = roles["categorical"][0]
        counts = analysis["categorical_summary"].get(cat_col, {})
        if counts:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.bar(list(counts.keys()), list(counts.values()), color="#16a34a")
            ax.set_title(f"Top Categories: {cat_col}")
            ax.set_xlabel(cat_col)
            ax.set_ylabel("Count")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            path = out_dir / f"top_{cat_col}.png"
            fig.savefig(path, dpi=150)
            plt.close(fig)
            saved_paths.append(str(path))

    # 3. Correlation heatmap
    if len(roles["numeric"]) >= 2:
        corr_df = pd.DataFrame(analysis["correlations"])
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(corr_df.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr_df.columns)))
        ax.set_yticks(range(len(corr_df.columns)))
        ax.set_xticklabels(corr_df.columns, rotation=45, ha="right")
        ax.set_yticklabels(corr_df.columns)
        for i in range(len(corr_df.columns)):
            for j in range(len(corr_df.columns)):
                ax.text(j, i, f"{corr_df.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title("Correlation Matrix")
        plt.tight_layout()
        path = out_dir / "correlation_heatmap.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved_paths.append(str(path))

    # 4. Distribution histogram of primary numeric column
    if roles["numeric"]:
        num_col = roles["numeric"][0]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(df[num_col].dropna(), bins=30, color="#f59e0b", edgecolor="white")
        ax.set_title(f"Distribution of {num_col}")
        ax.set_xlabel(num_col)
        ax.set_ylabel("Frequency")
        plt.tight_layout()
        path = out_dir / f"distribution_{num_col}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved_paths.append(str(path))

    return saved_paths


if __name__ == "__main__":
    import sys
    from data_loader import load_data
    from data_cleaner import clean_data
    from data_analyzer import analyze_data

    if len(sys.argv) < 2:
        print("Usage: python chart_generator.py <path_to_file>")
        sys.exit(1)

    raw = load_data(sys.argv[1])
    cleaned, _ = clean_data(raw)
    result = analyze_data(cleaned)
    paths = generate_charts(cleaned, result)
    print("Saved charts:")
    for p in paths:
        print(" -", p)
