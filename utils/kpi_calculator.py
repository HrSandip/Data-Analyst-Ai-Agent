"""
kpi_calculator.py
--------------------
Phase 1 - Step 5: Generate KPIs

Derives common business KPIs where the relevant columns can be detected
by name (revenue, profit, cost, quantity, customer, date, etc.).
This is heuristic-based since we don't know the schema in advance;
Phase 2's LLM step can refine / relabel these once it sees the data.
"""

import pandas as pd


# Column-name keywords we look for, in priority order
_COLUMN_HINTS = {
    "revenue": ["revenue", "sales", "amount", "total_price", "income"],
    "cost": ["cost", "expense", "cogs"],
    "profit": ["profit", "margin"],
    "quantity": ["quantity", "qty", "units", "units_sold"],
    "customer": ["customer", "client", "user_id", "customer_id"],
    "date": ["date", "order_date", "created_at", "timestamp"],
    "product": ["product", "item", "sku"],
}


def _find_column(df: pd.DataFrame, hints: list[str]) -> str | None:
    for col in df.columns:
        col_lower = col.lower()
        for hint in hints:
            if hint in col_lower:
                return col
    return None


def calculate_kpis(df: pd.DataFrame) -> dict:
    """
    Returns a dict of detected business KPIs. Only includes a KPI if the
    underlying column could be confidently identified — avoids inventing
    numbers from the wrong column.
    """
    cols = {key: _find_column(df, hints) for key, hints in _COLUMN_HINTS.items()}
    kpis: dict = {"detected_columns": cols, "metrics": {}}

    revenue_col = cols["revenue"]
    cost_col = cols["cost"]
    profit_col = cols["profit"]
    qty_col = cols["quantity"]
    customer_col = cols["customer"]
    date_col = cols["date"]
    product_col = cols["product"]

    metrics = kpis["metrics"]

    if revenue_col:
        total_revenue = float(df[revenue_col].sum())
        metrics["total_revenue"] = round(total_revenue, 2)
        metrics["avg_order_value"] = round(float(df[revenue_col].mean()), 2)

    if cost_col:
        metrics["total_cost"] = round(float(df[cost_col].sum()), 2)

    if revenue_col and cost_col:
        gross_profit = df[revenue_col].sum() - df[cost_col].sum()
        metrics["gross_profit"] = round(float(gross_profit), 2)
        if df[revenue_col].sum() != 0:
            metrics["gross_margin_pct"] = round(float(gross_profit / df[revenue_col].sum() * 100), 2)
    elif profit_col:
        metrics["total_profit"] = round(float(df[profit_col].sum()), 2)

    if qty_col:
        metrics["total_units_sold"] = int(df[qty_col].sum())

    if customer_col:
        metrics["unique_customers"] = int(df[customer_col].nunique())
        if revenue_col:
            metrics["revenue_per_customer"] = round(
                float(df[revenue_col].sum() / df[customer_col].nunique()), 2
            )

    if product_col and revenue_col:
        top_products = (
            df.groupby(product_col)[revenue_col].sum().sort_values(ascending=False).head(5)
        )
        metrics["top_5_products_by_revenue"] = top_products.round(2).to_dict()

    if date_col and revenue_col:
        try:
            df_sorted = df[[date_col, revenue_col]].dropna().sort_values(date_col)
            monthly = df_sorted.set_index(date_col).resample("ME")[revenue_col].sum()
            if len(monthly) >= 2:
                growth_pct = (monthly.iloc[-1] - monthly.iloc[-2]) / monthly.iloc[-2] * 100 if monthly.iloc[-2] != 0 else None
                metrics["latest_month_revenue"] = round(float(monthly.iloc[-1]), 2)
                metrics["month_over_month_growth_pct"] = round(float(growth_pct), 2) if growth_pct is not None else None
        except Exception:
            pass  # date column may not have been parsed as datetime

    return kpis


if __name__ == "__main__":
    import sys
    import json
    from data_loader import load_data
    from data_cleaner import clean_data

    if len(sys.argv) < 2:
        print("Usage: python kpi_calculator.py <path_to_file>")
        sys.exit(1)

    raw = load_data(sys.argv[1])
    cleaned, _ = clean_data(raw)
    result = calculate_kpis(cleaned)
    print(json.dumps(result, indent=2, default=str))
