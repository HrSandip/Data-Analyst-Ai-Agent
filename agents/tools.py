"""
tools.py
----------
Phase 3 - Agent tools.

DataContext binds a set of "tools" to one session's live DataFrame + the
Phase 1 analysis/kpis dicts. The chat agent calls these via OpenAI
function-calling so it can answer follow-up questions ("top 3 regions by
revenue?", "correlation between quantity and cost?") by actually querying
the data, instead of only reasoning over the static analysis summary.
"""

import re
import uuid
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless backend, no display needed
import matplotlib.pyplot as plt

# Deliberately conservative allow-list for query_data — blocks anything
# resembling attribute access, imports, or code execution. This is a
# defense-in-depth measure; df.query() itself is not a general eval().
_SAFE_QUERY_PATTERN = re.compile(r"^[\w\s\.\,'\"=<>!()\-\+\*/%]+$")
_BLOCKED_SUBSTRINGS = ("__", "import", "exec", "eval", "os.", "sys.", "open(")

_CHART_COLORS = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2", "#db2777", "#65a30d"]
_VALID_CHART_TYPES = {"bar", "horizontal_bar", "line", "area", "pie", "scatter", "histogram", "box"}
_VALID_AGGS = {"sum", "mean", "count", "min", "max", "median"}


class ToolError(Exception):
    """Raised when a tool call fails validation or execution."""


class DataContext:
    """Everything the agent's tools need to answer questions about one dataset."""

    def __init__(self, df: pd.DataFrame, analysis: dict, kpis: dict, charts_dir: str | Path = "charts"):
        self.df = df
        self.analysis = analysis
        self.kpis = kpis
        self.charts_dir = Path(charts_dir)
        self.charts_dir.mkdir(parents=True, exist_ok=True)

    # ---- individual tools -------------------------------------------------

    def list_columns(self) -> dict:
        return {"columns": {c: str(t) for c, t in self.df.dtypes.items()}, "row_count": len(self.df)}

    def get_kpis(self) -> dict:
        return self.kpis

    def get_analysis_summary(self) -> dict:
        return self.analysis

    def query_data(self, query: str, limit: int = 10) -> dict:
        if not query or not _SAFE_QUERY_PATTERN.match(query):
            raise ToolError("Query contains characters that aren't allowed. Use simple comparisons, e.g. \"region == 'West' and revenue > 1000\".")
        if any(bad in query for bad in _BLOCKED_SUBSTRINGS):
            raise ToolError("Query contains a disallowed keyword.")
        try:
            result = self.df.query(query, engine="python")
        except Exception as e:
            raise ToolError(f"That query couldn't be run against the data: {e}") from e
        limit = max(1, min(limit, 50))
        return {
            "matching_rows": int(len(result)),
            "preview": result.head(limit).to_dict(orient="records"),
        }

    def aggregate_data(self, group_by: str, value_column: str, agg: str = "sum", top_n: int = 15) -> dict:
        if group_by not in self.df.columns:
            raise ToolError(f"Unknown column '{group_by}'. Call list_columns to see available columns.")
        if value_column not in self.df.columns:
            raise ToolError(f"Unknown column '{value_column}'. Call list_columns to see available columns.")
        if agg not in {"sum", "mean", "count", "min", "max", "median"}:
            raise ToolError(f"Unsupported aggregation '{agg}'. Use one of sum/mean/count/min/max/median.")

        grouped = getattr(self.df.groupby(group_by)[value_column], agg)()
        grouped = grouped.sort_values(ascending=False).head(max(1, min(top_n, 50)))
        return {
            "group_by": group_by,
            "value_column": value_column,
            "agg": agg,
            "result": {str(k): round(float(v), 2) for k, v in grouped.items()},
        }

    def get_correlation(self, column_a: str, column_b: str) -> dict:
        for c in (column_a, column_b):
            if c not in self.df.columns:
                raise ToolError(f"Unknown column '{c}'. Call list_columns to see available columns.")
        corr = self.df[column_a].corr(self.df[column_b])
        return {
            "column_a": column_a,
            "column_b": column_b,
            "correlation": None if pd.isna(corr) else round(float(corr), 3),
        }

    def describe_column(self, column: str) -> dict:
        if column not in self.df.columns:
            raise ToolError(f"Unknown column '{column}'. Call list_columns to see available columns.")
        series = self.df[column]
        result = {"column": column, "dtype": str(series.dtype), "null_count": int(series.isna().sum())}
        if pd.api.types.is_numeric_dtype(series):
            result.update(
                {
                    "min": None if series.dropna().empty else round(float(series.min()), 2),
                    "max": None if series.dropna().empty else round(float(series.max()), 2),
                    "mean": None if series.dropna().empty else round(float(series.mean()), 2),
                    "median": None if series.dropna().empty else round(float(series.median()), 2),
                    "std": None if series.dropna().empty else round(float(series.std()), 2),
                    "unique_count": int(series.nunique()),
                }
            )
        else:
            result.update(
                {
                    "unique_count": int(series.nunique()),
                    "most_common": {str(k): int(v) for k, v in series.value_counts().head(5).items()},
                }
            )
        return result

    def value_counts(self, column: str, top_n: int = 15) -> dict:
        if column not in self.df.columns:
            raise ToolError(f"Unknown column '{column}'. Call list_columns to see available columns.")
        counts = self.df[column].value_counts().head(max(1, min(top_n, 50)))
        return {"column": column, "counts": {str(k): int(v) for k, v in counts.items()}}

    def top_bottom_rows(self, sort_by: str, order: str = "desc", n: int = 10, columns: list[str] | None = None) -> dict:
        if sort_by not in self.df.columns:
            raise ToolError(f"Unknown column '{sort_by}'. Call list_columns to see available columns.")
        if order not in {"asc", "desc"}:
            raise ToolError("order must be 'asc' or 'desc'.")
        subset = self.df
        if columns:
            missing = [c for c in columns if c not in self.df.columns]
            if missing:
                raise ToolError(f"Unknown column(s) {missing}. Call list_columns to see available columns.")
            subset = self.df[columns + [sort_by]] if sort_by not in columns else self.df[columns]
        n = max(1, min(n, 50))
        sorted_df = subset.sort_values(by=sort_by, ascending=(order == "asc")).head(n)
        return {"sort_by": sort_by, "order": order, "rows": sorted_df.to_dict(orient="records")}

    def trend_over_time(self, date_column: str, value_column: str, freq: str = "M", agg: str = "sum") -> dict:
        if date_column not in self.df.columns:
            raise ToolError(f"Unknown column '{date_column}'. Call list_columns to see available columns.")
        if value_column not in self.df.columns:
            raise ToolError(f"Unknown column '{value_column}'. Call list_columns to see available columns.")
        if freq not in {"D", "W", "M", "Q", "Y"}:
            raise ToolError("freq must be one of D (day), W (week), M (month), Q (quarter), Y (year).")
        if agg not in {"sum", "mean", "count", "min", "max", "median"}:
            raise ToolError(f"Unsupported aggregation '{agg}'. Use one of sum/mean/count/min/max/median.")
        try:
            dates = pd.to_datetime(self.df[date_column])
        except Exception as e:
            raise ToolError(f"Column '{date_column}' doesn't look like a date column: {e}") from e
        grouped = getattr(self.df[value_column].groupby(dates.dt.to_period(freq)), agg)()
        return {
            "date_column": date_column,
            "value_column": value_column,
            "freq": freq,
            "agg": agg,
            "result": {str(k): round(float(v), 2) for k, v in grouped.items()},
        }

    def pivot_table(self, row_column: str, col_column: str, value_column: str, agg: str = "sum") -> dict:
        for c in (row_column, col_column, value_column):
            if c not in self.df.columns:
                raise ToolError(f"Unknown column '{c}'. Call list_columns to see available columns.")
        if agg not in {"sum", "mean", "count", "min", "max", "median"}:
            raise ToolError(f"Unsupported aggregation '{agg}'. Use one of sum/mean/count/min/max/median.")
        pivot = pd.pivot_table(self.df, index=row_column, columns=col_column, values=value_column, aggfunc=agg, fill_value=0)
        return {
            "row_column": row_column,
            "col_column": col_column,
            "value_column": value_column,
            "agg": agg,
            "result": {str(r): {str(c): round(float(v), 2) for c, v in row.items()} for r, row in pivot.iterrows()},
        }

    def generate_chart(
        self,
        chart_type: str,
        value_column: str | None = None,
        group_by: str | None = None,
        x_column: str | None = None,
        y_column: str | None = None,
        agg: str = "sum",
        top_n: int = 10,
        title: str | None = None,
    ) -> dict:
        """Builds a chart image from the live data and saves it as a PNG. Returns the file path."""
        if chart_type not in _VALID_CHART_TYPES:
            raise ToolError(f"Unsupported chart_type '{chart_type}'. Use one of {sorted(_VALID_CHART_TYPES)}.")
        if agg not in _VALID_AGGS:
            raise ToolError(f"Unsupported aggregation '{agg}'. Use one of {sorted(_VALID_AGGS)}.")

        def _check(col):
            if col and col not in self.df.columns:
                raise ToolError(f"Unknown column '{col}'. Call list_columns to see available columns.")

        for c in (value_column, group_by, x_column, y_column):
            _check(c)

        top_n = max(1, min(top_n, 50))
        plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=(8, 4.8))
        description = ""

        try:
            if chart_type in {"bar", "horizontal_bar", "line", "area", "pie"}:
                if not group_by or not value_column:
                    raise ToolError(f"chart_type='{chart_type}' requires both group_by and value_column.")
                series = getattr(self.df.groupby(group_by)[value_column], agg)()

                is_time_axis = False
                try:
                    parsed = pd.to_datetime(series.index, errors="raise")
                    is_time_axis = True
                    if len(parsed) > 60:
                        # too many raw points to read (e.g. daily dates) — re-bucket by month
                        raw_dates = pd.to_datetime(self.df[group_by], errors="coerce")
                        series = getattr(self.df[value_column].groupby(raw_dates.dt.to_period("M")), agg)()
                        series.index = series.index.astype(str)
                    else:
                        series.index = parsed
                        series = series.sort_index()
                except Exception:
                    series = series.sort_values(ascending=False)

                if not is_time_axis:
                    series = series.head(top_n)

                labels = [str(i) for i in series.index]
                values = series.values

                if chart_type == "bar":
                    ax.bar(labels, values, color=_CHART_COLORS[0])
                    plt.xticks(rotation=30, ha="right")
                    ax.set_xlabel(group_by)
                    ax.set_ylabel(f"{agg}({value_column})")
                elif chart_type == "horizontal_bar":
                    ax.barh(labels[::-1], values[::-1], color=_CHART_COLORS[0])
                    ax.set_ylabel(group_by)
                    ax.set_xlabel(f"{agg}({value_column})")
                elif chart_type == "line":
                    ax.plot(labels, values, marker="o", linewidth=2, color=_CHART_COLORS[0])
                    plt.xticks(rotation=30, ha="right")
                    ax.set_xlabel(group_by)
                    ax.set_ylabel(f"{agg}({value_column})")
                elif chart_type == "area":
                    ax.fill_between(range(len(labels)), values, color=_CHART_COLORS[0], alpha=0.4)
                    ax.plot(range(len(labels)), values, color=_CHART_COLORS[0], linewidth=2)
                    ax.set_xticks(range(len(labels)))
                    ax.set_xticklabels(labels, rotation=30, ha="right")
                    ax.set_xlabel(group_by)
                    ax.set_ylabel(f"{agg}({value_column})")
                elif chart_type == "pie":
                    ax.pie(values, labels=labels, autopct="%1.1f%%", colors=_CHART_COLORS)
                    ax.set_ylabel("")

                default_title = f"{agg}({value_column}) by {group_by}"
                description = f"{chart_type} chart of {agg}({value_column}) grouped by {group_by}, {len(labels)} categories shown."

            elif chart_type == "scatter":
                if not x_column or not y_column:
                    raise ToolError("chart_type='scatter' requires both x_column and y_column.")
                if group_by and group_by in self.df.columns:
                    groups = list(self.df[group_by].dropna().unique())[:8]
                    for i, g in enumerate(groups):
                        subset = self.df[self.df[group_by] == g]
                        ax.scatter(subset[x_column], subset[y_column], label=str(g), color=_CHART_COLORS[i % len(_CHART_COLORS)], alpha=0.7)
                    ax.legend(title=group_by, fontsize=8)
                else:
                    ax.scatter(self.df[x_column], self.df[y_column], color=_CHART_COLORS[0], alpha=0.6)
                ax.set_xlabel(x_column)
                ax.set_ylabel(y_column)
                default_title = f"{y_column} vs {x_column}"
                description = f"scatter plot of {y_column} vs {x_column}" + (f", colored by {group_by}" if group_by else "")

            elif chart_type == "histogram":
                if not value_column:
                    raise ToolError("chart_type='histogram' requires value_column.")
                ax.hist(self.df[value_column].dropna(), bins=30, color=_CHART_COLORS[2], edgecolor="white")
                ax.set_xlabel(value_column)
                ax.set_ylabel("Frequency")
                default_title = f"Distribution of {value_column}"
                description = f"histogram of {value_column}"

            elif chart_type == "box":
                if not value_column:
                    raise ToolError("chart_type='box' requires value_column.")
                if group_by:
                    groups = self.df[group_by].dropna().unique()[:top_n]
                    data = [self.df.loc[self.df[group_by] == g, value_column].dropna() for g in groups]
                    ax.boxplot(data, tick_labels=[str(g) for g in groups])
                    plt.xticks(rotation=30, ha="right")
                    ax.set_xlabel(group_by)
                else:
                    ax.boxplot(self.df[value_column].dropna())
                    ax.set_xticklabels([value_column])
                ax.set_ylabel(value_column)
                default_title = f"Spread of {value_column}" + (f" by {group_by}" if group_by else "")
                description = f"box plot of {value_column}" + (f" grouped by {group_by}" if group_by else "")

            ax.set_title(title or default_title)
            plt.tight_layout()
        except ToolError:
            plt.close(fig)
            raise
        except Exception as e:
            plt.close(fig)
            raise ToolError(f"Couldn't build that chart: {e}") from e

        filename = f"chat_{chart_type}_{uuid.uuid4().hex[:8]}.png"
        path = self.charts_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)

        return {
            "chart_type": chart_type,
            "chart_path": str(path),
            "description": description,
            "note": "The chart image has already been generated and will be shown to the user automatically. Just briefly describe what it shows.",
        }

    # ---- dispatch -----------------------------------------------------------

    def call_tool(self, name: str, arguments: dict) -> dict:
        dispatch = {
            "list_columns": lambda: self.list_columns(),
            "get_kpis": lambda: self.get_kpis(),
            "get_analysis_summary": lambda: self.get_analysis_summary(),
            "query_data": lambda: self.query_data(**arguments),
            "aggregate_data": lambda: self.aggregate_data(**arguments),
            "get_correlation": lambda: self.get_correlation(**arguments),
            "describe_column": lambda: self.describe_column(**arguments),
            "value_counts": lambda: self.value_counts(**arguments),
            "top_bottom_rows": lambda: self.top_bottom_rows(**arguments),
            "trend_over_time": lambda: self.trend_over_time(**arguments),
            "pivot_table": lambda: self.pivot_table(**arguments),
            "generate_chart": lambda: self.generate_chart(**arguments),
        }
        if name not in dispatch:
            raise ToolError(f"Unknown tool '{name}'.")
        return dispatch[name]()


# OpenAI function-calling tool schemas — passed as `tools=` on each chat call.
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_columns",
            "description": "List all column names and data types available in the dataset, and the row count.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_kpis",
            "description": "Get the pre-calculated business KPIs (revenue, profit, margins, top products, growth, etc.) for this dataset.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_analysis_summary",
            "description": "Get the structured statistical analysis (descriptive stats, correlations, monthly trend) for this dataset.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_data",
            "description": "Run a pandas-style filter against the raw data and return matching rows. Example query: \"region == 'West' and revenue > 1000\".",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "A pandas DataFrame.query() expression using column names from list_columns."},
                    "limit": {"type": "integer", "description": "Max rows to return (default 10, max 50)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "aggregate_data",
            "description": "Group the data by a column and aggregate another column (sum/mean/count/min/max/median). Use for 'top N by X' style questions, e.g. top regions by revenue.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {"type": "string", "description": "Column to group by."},
                    "value_column": {"type": "string", "description": "Column to aggregate."},
                    "agg": {"type": "string", "enum": ["sum", "mean", "count", "min", "max", "median"]},
                    "top_n": {"type": "integer", "description": "How many groups to return (default 15, max 50)."},
                },
                "required": ["group_by", "value_column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_correlation",
            "description": "Compute the exact correlation coefficient between two numeric columns.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column_a": {"type": "string"},
                    "column_b": {"type": "string"},
                },
                "required": ["column_a", "column_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_column",
            "description": "Get summary statistics for a single column: min/max/mean/median/std/nulls/unique count for numeric columns, or most common values for text/categorical columns.",
            "parameters": {
                "type": "object",
                "properties": {"column": {"type": "string", "description": "Column name from list_columns."}},
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "value_counts",
            "description": "Get the frequency of each distinct value in a categorical column, e.g. how many orders per region or per product.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string", "description": "Column name from list_columns."},
                    "top_n": {"type": "integer", "description": "How many distinct values to return (default 15, max 50)."},
                },
                "required": ["column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "top_bottom_rows",
            "description": "Get the top or bottom N individual rows sorted by a column, e.g. 'show me the 5 largest orders' or 'the lowest-margin transactions'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sort_by": {"type": "string", "description": "Column to sort by."},
                    "order": {"type": "string", "enum": ["asc", "desc"], "description": "asc for smallest first, desc for largest first (default desc)."},
                    "n": {"type": "integer", "description": "How many rows to return (default 10, max 50)."},
                    "columns": {"type": "array", "items": {"type": "string"}, "description": "Optional subset of columns to include in the result; omit to return all columns."},
                },
                "required": ["sort_by"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trend_over_time",
            "description": "Aggregate a numeric column over time (by day/week/month/quarter/year) using a date column. Use for questions like 'revenue by month' or 'how did quantity trend over time'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_column": {"type": "string", "description": "The date/datetime column to bucket by."},
                    "value_column": {"type": "string", "description": "The numeric column to aggregate."},
                    "freq": {"type": "string", "enum": ["D", "W", "M", "Q", "Y"], "description": "Bucket size: day, week, month, quarter, or year (default M)."},
                    "agg": {"type": "string", "enum": ["sum", "mean", "count", "min", "max", "median"], "description": "Aggregation to apply within each bucket (default sum)."},
                },
                "required": ["date_column", "value_column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pivot_table",
            "description": "Build a two-dimensional cross-tab, e.g. revenue by region (rows) x product (columns). Use for 'break down X by Y and Z' style questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "row_column": {"type": "string", "description": "Column to use as rows."},
                    "col_column": {"type": "string", "description": "Column to use as columns."},
                    "value_column": {"type": "string", "description": "Numeric column to aggregate in each cell."},
                    "agg": {"type": "string", "enum": ["sum", "mean", "count", "min", "max", "median"], "description": "Aggregation to apply (default sum)."},
                },
                "required": ["row_column", "col_column", "value_column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_chart",
            "description": (
                "Create and display a chart image from the live data. Use this any time the user asks to "
                "'show', 'plot', 'chart', 'visualize', or 'graph' something, or asks to compare, break down, "
                "or see the trend/distribution/relationship of data visually. Always follow up your text answer "
                "with a call to this tool when a visual would help. Choose chart_type based on intent: "
                "'bar'/'horizontal_bar'/'pie' for comparing categories (needs group_by + value_column); "
                "'line'/'area' for trends over time or ordered categories (needs group_by + value_column); "
                "'scatter' for relationships between two numeric columns (needs x_column + y_column, optional "
                "group_by to color by category); 'histogram' for the distribution of one numeric column (needs "
                "value_column); 'box' for spread/outliers of a numeric column, optionally split by category "
                "(needs value_column, optional group_by)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chart_type": {
                        "type": "string",
                        "enum": ["bar", "horizontal_bar", "line", "area", "pie", "scatter", "histogram", "box"],
                    },
                    "value_column": {"type": "string", "description": "Numeric column to aggregate/plot. Required for bar/horizontal_bar/line/area/pie/histogram/box."},
                    "group_by": {"type": "string", "description": "Categorical or date column to group/bucket by. Required for bar/horizontal_bar/line/area/pie; optional for scatter (color) and box (split)."},
                    "x_column": {"type": "string", "description": "Numeric column for the x-axis. Required for scatter."},
                    "y_column": {"type": "string", "description": "Numeric column for the y-axis. Required for scatter."},
                    "agg": {"type": "string", "enum": ["sum", "mean", "count", "min", "max", "median"], "description": "Aggregation to apply when grouping (default sum)."},
                    "top_n": {"type": "integer", "description": "Max categories/groups to show (default 10, max 50)."},
                    "title": {"type": "string", "description": "Optional custom chart title; a sensible default is used if omitted."},
                },
                "required": ["chart_type"],
            },
        },
    },
]
