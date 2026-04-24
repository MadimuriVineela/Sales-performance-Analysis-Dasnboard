from __future__ import annotations

import argparse
import calendar
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


OUTPUT_DIR_DEFAULT = Path("outputs")
DEMO_DATA_FILENAME = "demo_sales_data.csv"
MONTH_NAMES = list(calendar.month_name)[1:]

COLOR_PRIMARY = "#1f4e79"
COLOR_SECONDARY = "#2ca58d"
COLOR_ACCENT = "#f28e2b"
COLOR_ALERT = "#d1495b"
COLOR_MUTED = "#6b7280"
BG_COLOR = "#f7f9fc"

COLUMN_ALIASES = {
    "order_id": ["order_id", "transaction_id", "invoice_id", "sale_id", "sales_id", "id"],
    "order_date": ["order_date", "transaction_date", "invoice_date", "sale_date", "purchase_date", "date", "timestamp"],
    "customer_id": ["customer_id", "customer", "client_id", "buyer_id", "user_id", "account_id"],
    "product_name": ["product_name", "product", "item", "sku", "item_name", "product_desc"],
    "category": ["category", "product_category", "subcategory", "sub_category", "segment", "line"],
    "region": ["region", "state", "territory", "market", "area", "zone"],
    "quantity": ["quantity", "qty", "units", "units_sold"],
    "unit_price": ["unit_price", "price", "sales_price", "rate", "unit_cost", "unitcost"],
    "discount": ["discount", "discount_amount", "rebate", "markdown"],
    "revenue": ["revenue", "sales", "amount", "total", "order_total", "gross_sales", "net_sales"],
    "profit": ["profit", "net_profit", "margin"],
}


@dataclass
class PipelineArtifacts:
    raw: pd.DataFrame
    cleaned: pd.DataFrame
    customer_summary: pd.DataFrame
    monthly_sales: pd.DataFrame
    yearly_sales: pd.DataFrame
    daily_sales: pd.DataFrame
    region_sales: pd.DataFrame
    product_sales: pd.DataFrame
    seasonality: pd.DataFrame
    outliers: pd.DataFrame
    monthly_anomalies: pd.DataFrame
    correlation: pd.DataFrame
    kpis: Dict[str, object]
    insights: List[str]


def snake_case(text: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", str(text).strip())
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned.strip("_").lower()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {col: snake_case(col) for col in df.columns}
    df = df.rename(columns=renamed).copy()
    rename_map: Dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        alias_set = {snake_case(alias) for alias in aliases}
        for col in df.columns:
            if col == canonical or col in alias_set:
                rename_map[col] = canonical
    df = df.rename(columns=rename_map)
    return df.loc[:, ~df.columns.duplicated()].copy()


def resolve_input_path(source: Path) -> Path:
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Input path not found: {source}")

    if source.is_dir():
        supported = []
        for pattern in ("*.csv", "*.txt", "*.xlsx", "*.xls", "*.xlsm"):
            supported.extend(sorted(source.glob(pattern)))
        if not supported:
            raise FileNotFoundError(
                f"No CSV or Excel files were found in folder: {source}. "
                "Pass the exact file path, for example --input \"C:\\path\\to\\sales.csv\"."
            )
        if len(supported) > 1:
            options = ", ".join(file.name for file in supported)
            raise ValueError(
                f"Folder input is ambiguous because it contains multiple supported files: {options}. "
                "Please pass the exact file path with --input."
            )
        return supported[0]

    return source


def load_sales_data(source: Path, sheet_name: int | str = 0, chunksize: int = 250_000) -> pd.DataFrame:
    source = resolve_input_path(source)
    suffix = source.suffix.lower()
    if suffix in {".csv", ".txt"}:
        if source.stat().st_size > 50 * 1024 * 1024:
            chunks = pd.read_csv(source, chunksize=chunksize, low_memory=False)
            return pd.concat(chunks, ignore_index=True)
        return pd.read_csv(source, low_memory=False)
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        return pd.read_excel(source, sheet_name=sheet_name)
    raise ValueError("Supported inputs are CSV and Excel files.")


def generate_demo_sales_data(seed: int = 42, rows: int = 6_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    products = [
        ("UltraPhone", "Electronics", 799),
        ("WorkLaptop", "Electronics", 1299),
        ("NoiseBuds", "Electronics", 199),
        ("ErgoChair", "Furniture", 349),
        ("StandingDesk", "Furniture", 699),
        ("DeskLamp", "Furniture", 89),
        ("RunningShoe", "Apparel", 129),
        ("RainJacket", "Apparel", 159),
        ("CasualShirt", "Apparel", 49),
        ("SmartWatch", "Wearables", 249),
        ("FitnessBand", "Wearables", 99),
        ("ProteinPack", "Health", 59),
    ]
    regions = ["North", "South", "East", "West", "Central"]
    channels = ["Online", "Retail", "Partner"]
    days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    month_weights = np.array([0.85, 0.88, 0.92, 0.98, 1.02, 1.08, 1.0, 1.03, 1.08, 1.15, 1.3, 1.42])
    time_trend = np.linspace(0.92, 1.12, len(days))
    weights = month_weights[days.month - 1] * time_trend
    weights = weights / weights.sum()
    order_dates = rng.choice(days, size=rows, replace=True, p=weights)

    product_idx = rng.integers(0, len(products), size=rows)
    product_names = np.array([products[i][0] for i in product_idx])
    categories = np.array([products[i][1] for i in product_idx])
    base_prices = np.array([products[i][2] for i in product_idx], dtype=float)
    quantity = rng.poisson(lam=2.5, size=rows) + 1
    unit_price = np.clip(base_prices * rng.normal(1.0, 0.10, size=rows), 10, None)
    discount = np.clip(unit_price * quantity * rng.uniform(0.0, 0.18, size=rows), 0, None)
    revenue = unit_price * quantity - discount
    customer_pool = np.array([f"C{idx:05d}" for idx in range(1, 901)])
    customer_weights = np.linspace(2.5, 0.5, len(customer_pool))
    customer_weights = customer_weights / customer_weights.sum()

    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:07d}" for i in range(1, rows + 1)],
            "order_date": pd.to_datetime(order_dates).strftime("%Y-%m-%d"),
            "customer_id": rng.choice(customer_pool, size=rows, replace=True, p=customer_weights),
            "product_name": product_names,
            "category": categories,
            "region": rng.choice(regions, size=rows, replace=True, p=[0.24, 0.20, 0.18, 0.22, 0.16]),
            "channel": rng.choice(channels, size=rows, replace=True, p=[0.58, 0.27, 0.15]),
            "quantity": quantity,
            "unit_price": unit_price.round(2),
            "discount": discount.round(2),
            "revenue": revenue.round(2),
        }
    )

    duplicate_idx = rng.choice(df.index, size=max(20, rows // 40), replace=False)
    df = pd.concat([df, df.loc[duplicate_idx]], ignore_index=True)
    for column, miss_rate in {"region": 0.03, "category": 0.02, "customer_id": 0.04, "unit_price": 0.03, "discount": 0.02}.items():
        mask = rng.random(len(df)) < miss_rate
        df.loc[mask, column] = np.nan
    outlier_idx = rng.choice(df.index, size=max(8, rows // 300), replace=False)
    df.loc[outlier_idx, "quantity"] = df.loc[outlier_idx, "quantity"].astype(float) * rng.integers(4, 8, size=len(outlier_idx))
    df.loc[outlier_idx, "unit_price"] = df.loc[outlier_idx, "unit_price"].astype(float) * rng.uniform(1.8, 3.5, size=len(outlier_idx))
    df.loc[outlier_idx, "revenue"] = df.loc[outlier_idx, "quantity"].astype(float) * df.loc[outlier_idx, "unit_price"].astype(float)
    return df


def infer_date_column(df: pd.DataFrame) -> str:
    if "order_date" in df.columns:
        return "order_date"
    candidates = [col for col in df.columns if any(token in col for token in ("date", "time", "timestamp"))]
    if candidates:
        return candidates[0]
    raise ValueError("No date column found. Please provide a CSV/Excel file with a recognizable date field.")


def fill_categorical(series: pd.Series, default: str = "Unknown") -> pd.Series:
    if series.dropna().empty:
        return series.fillna(default)
    mode = series.dropna().mode()
    return series.fillna(mode.iloc[0] if not mode.empty else default)


def fill_numeric(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    median = numeric.median()
    return numeric.fillna(0.0 if pd.isna(median) else median)


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    optimized = df.copy()
    for column in optimized.select_dtypes(include=["object"]).columns:
        ratio = optimized[column].nunique(dropna=False) / max(len(optimized), 1)
        if ratio < 0.5:
            optimized[column] = optimized[column].astype("category")
    for column in optimized.select_dtypes(include=["float64"]).columns:
        optimized[column] = pd.to_numeric(optimized[column], downcast="float")
    for column in optimized.select_dtypes(include=["int64"]).columns:
        optimized[column] = pd.to_numeric(optimized[column], downcast="integer")
    return optimized


def safe_percentile_score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    ranked = series.rank(pct=True, method="average")
    score = np.ceil(ranked * 5) if higher_is_better else np.ceil((1 - ranked) * 5)
    return pd.Series(score, index=series.index).clip(1, 5).astype(int)


def clean_sales_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    cleaned = normalize_columns(df).drop_duplicates().copy()
    date_column = infer_date_column(cleaned)
    cleaned[date_column] = pd.to_datetime(cleaned[date_column], errors="coerce")
    cleaned = cleaned[cleaned[date_column].notna()].copy().rename(columns={date_column: "order_date"})

    for column in ["quantity", "unit_price", "discount", "revenue", "profit"]:
        if column in cleaned.columns:
            cleaned[column] = fill_numeric(cleaned[column])
    for column in ["order_id", "customer_id", "product_name", "category", "region", "channel"]:
        if column in cleaned.columns:
            cleaned[column] = fill_categorical(cleaned[column])
    for column in ["quantity", "unit_price", "discount"]:
        if column not in cleaned.columns:
            cleaned[column] = fill_numeric(pd.Series([np.nan] * len(cleaned), index=cleaned.index))
    if "revenue" in cleaned.columns:
        cleaned["revenue"] = fill_numeric(cleaned["revenue"])
    else:
        cleaned["revenue"] = np.nan

    cleaned["quantity"] = cleaned["quantity"].clip(lower=0)
    cleaned["unit_price"] = cleaned["unit_price"].clip(lower=0)
    cleaned["discount"] = cleaned["discount"].clip(lower=0)
    calculated_revenue = cleaned["quantity"] * cleaned["unit_price"] - cleaned["discount"].fillna(0)
    cleaned["total_revenue"] = cleaned["revenue"].where(cleaned["revenue"].notna(), calculated_revenue)
    cleaned["total_revenue"] = cleaned["total_revenue"].fillna(calculated_revenue)

    cleaned["order_year"] = cleaned["order_date"].dt.year
    cleaned["order_month"] = cleaned["order_date"].dt.month
    cleaned["month_name"] = cleaned["order_date"].dt.month_name()
    cleaned["year_month"] = cleaned["order_date"].dt.to_period("M").dt.to_timestamp()
    cleaned["quarter"] = cleaned["order_date"].dt.to_period("Q").astype(str)
    cleaned["day_name"] = cleaned["order_date"].dt.day_name()
    cleaned["is_weekend"] = cleaned["order_date"].dt.dayofweek >= 5
    return optimize_dtypes(cleaned), date_column


def build_customer_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "customer_id" not in df.columns:
        return pd.DataFrame()
    customer_data = df[df["customer_id"].notna() & (df["customer_id"].astype(str).str.lower() != "unknown")].copy()
    if customer_data.empty:
        return pd.DataFrame()
    max_date = customer_data["order_date"].max()
    summary = (
        customer_data.groupby("customer_id")
        .agg(
            last_purchase=("order_date", "max"),
            first_purchase=("order_date", "min"),
            frequency=("order_id", "nunique") if "order_id" in customer_data.columns else ("total_revenue", "size"),
            monetary=("total_revenue", "sum"),
            avg_order_value=("total_revenue", "mean"),
        )
        .reset_index()
    )
    summary["recency_days"] = (max_date - summary["last_purchase"]).dt.days
    summary["tenure_days"] = (summary["last_purchase"] - summary["first_purchase"]).dt.days
    summary["active_flag"] = summary["recency_days"] <= 30
    summary["at_risk_flag"] = (summary["recency_days"] > 30) & (summary["recency_days"] <= 90)
    summary["churned_flag"] = summary["recency_days"] > 90
    summary["recency_score"] = safe_percentile_score(summary["recency_days"], higher_is_better=False)
    summary["frequency_score"] = safe_percentile_score(summary["frequency"], higher_is_better=True)
    summary["monetary_score"] = safe_percentile_score(summary["monetary"], higher_is_better=True)
    summary["rfm_score"] = (
        summary["recency_score"].astype(str) + summary["frequency_score"].astype(str) + summary["monetary_score"].astype(str)
    )
    conditions = [
        (summary["recency_score"] >= 4) & (summary["frequency_score"] >= 4) & (summary["monetary_score"] >= 4),
        (summary["frequency_score"] >= 4) & (summary["monetary_score"] >= 3),
        (summary["recency_score"] >= 4) & (summary["frequency_score"] >= 3),
        (summary["recency_score"] <= 2) & (summary["frequency_score"] >= 3),
        (summary["recency_score"] <= 2) & (summary["frequency_score"] <= 2),
    ]
    summary["segment"] = np.select(conditions, ["Champions", "Loyal", "Potential Loyalist", "At Risk", "Hibernating"], default="Needs Attention")
    return summary.sort_values(["monetary", "frequency"], ascending=False).reset_index(drop=True)


def aggregate_sales(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily_sales = df.groupby(df["order_date"].dt.floor("D"))["total_revenue"].sum().reset_index(name="revenue").sort_values("order_date")
    monthly_sales = df.groupby("year_month")["total_revenue"].sum().reset_index(name="revenue").sort_values("year_month")
    yearly_sales = df.groupby("order_year")["total_revenue"].sum().reset_index(name="revenue").sort_values("order_year")
    return daily_sales, monthly_sales, yearly_sales


def aggregate_dimension(df: pd.DataFrame, dimension: str, top_n: int = 10) -> pd.DataFrame:
    if dimension not in df.columns:
        return pd.DataFrame(columns=[dimension, "revenue"])
    return (
        df.groupby(dimension)["total_revenue"].sum().sort_values(ascending=False).head(top_n).reset_index(name="revenue")
    )


def detect_outliers(df: pd.DataFrame, column: str = "total_revenue") -> Tuple[pd.DataFrame, Dict[str, float]]:
    series = df[column].dropna()
    if series.empty:
        return pd.DataFrame(), {"lower_bound": np.nan, "upper_bound": np.nan, "outlier_count": 0}
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    mask = (df[column] < lower_bound) | (df[column] > upper_bound)
    outliers = df.loc[mask, ["order_date", column] + [c for c in ["region", "category", "product_name", "customer_id"] if c in df.columns]].sort_values(column, ascending=False)
    return outliers, {"lower_bound": float(lower_bound), "upper_bound": float(upper_bound), "outlier_count": int(mask.sum())}


def detect_monthly_anomalies(monthly_sales: pd.DataFrame) -> pd.DataFrame:
    if monthly_sales.empty or len(monthly_sales) < 3:
        return pd.DataFrame(columns=["year_month", "revenue", "zscore"])
    monthly = monthly_sales.copy()
    std = monthly["revenue"].std(ddof=0)
    monthly["zscore"] = 0.0 if std == 0 or pd.isna(std) else (monthly["revenue"] - monthly["revenue"].mean()) / std
    return monthly.loc[monthly["zscore"].abs() >= 2].copy()


def analyze_seasonality(monthly_sales: pd.DataFrame) -> pd.DataFrame:
    if monthly_sales.empty:
        return pd.DataFrame(columns=["month", "month_name", "average_revenue", "seasonal_index"])
    monthly = monthly_sales.copy()
    monthly["month"] = pd.to_datetime(monthly["year_month"]).dt.month
    seasonal = monthly.groupby("month")["revenue"].mean().reindex(range(1, 13), fill_value=0.0).reset_index(name="average_revenue")
    seasonal["month_name"] = seasonal["month"].map(lambda m: MONTH_NAMES[m - 1])
    base = seasonal["average_revenue"].mean() or 1.0
    seasonal["seasonal_index"] = seasonal["average_revenue"] / base
    return seasonal


def compute_kpis(
    df: pd.DataFrame,
    monthly_sales: pd.DataFrame,
    customer_summary: pd.DataFrame,
    region_sales: pd.DataFrame,
    product_sales: pd.DataFrame,
) -> Dict[str, object]:
    total_revenue = float(df["total_revenue"].sum())
    order_count = int(df["order_id"].nunique()) if "order_id" in df.columns else int(len(df))
    aov = float(total_revenue / order_count) if order_count else 0.0
    latest_growth = float(monthly_sales["revenue"].pct_change().iloc[-1]) if len(monthly_sales) >= 2 else np.nan
    period_growth = float((monthly_sales["revenue"].iloc[-1] - monthly_sales["revenue"].iloc[0]) / abs(monthly_sales["revenue"].iloc[0])) if len(monthly_sales) >= 2 and monthly_sales["revenue"].iloc[0] != 0 else np.nan
    customer_count = int(customer_summary["customer_id"].nunique()) if not customer_summary.empty else 0
    churn_rate = float(customer_summary["churned_flag"].mean()) if not customer_summary.empty else np.nan
    active_share = float(customer_summary["active_flag"].mean()) if not customer_summary.empty else np.nan
    top_region = region_sales.iloc[0].to_dict() if not region_sales.empty else {}
    top_product = product_sales.iloc[0].to_dict() if not product_sales.empty else {}
    return {
        "total_revenue": total_revenue,
        "order_count": order_count,
        "average_order_value": aov,
        "latest_month_growth_rate": latest_growth,
        "period_growth_rate": period_growth,
        "customer_count": customer_count,
        "churn_rate": churn_rate,
        "active_customer_share": active_share,
        "top_region": top_region,
        "top_product": top_product,
    }


def trend_direction(monthly_sales: pd.DataFrame) -> Tuple[str, float]:
    if monthly_sales.empty or len(monthly_sales) < 2:
        return "insufficient data", np.nan
    x = np.arange(len(monthly_sales))
    y = monthly_sales["revenue"].to_numpy(dtype=float)
    slope = float(np.polyfit(x, y, 1)[0])
    if abs(slope) < max(y.mean() * 0.01, 1e-9):
        return "stable", slope
    return ("upward", slope) if slope > 0 else ("downward", slope)


# Dashboard, reporting, and CLI functions are appended in the next patch.


def build_insights(artifacts: PipelineArtifacts) -> List[str]:
    kpis = artifacts.kpis
    insights: List[str] = []
    total_revenue = kpis["total_revenue"]
    order_count = kpis["order_count"]
    aov = kpis["average_order_value"]
    latest_growth = kpis["latest_month_growth_rate"]
    churn_rate = kpis["churn_rate"]
    trend_label, _ = trend_direction(artifacts.monthly_sales)

    insights.append(f"Total revenue is ${total_revenue:,.2f} across {order_count:,} orders, with an average order value of ${aov:,.2f}.")
    growth_text = f"{latest_growth:.1%}" if pd.notna(latest_growth) else "not available"
    insights.append(f"The latest month-over-month growth rate is {growth_text}, and the overall sales trend is {trend_label}.")

    if not artifacts.region_sales.empty:
        top_region = artifacts.region_sales.iloc[0]
        bottom_region = artifacts.region_sales.iloc[-1]
        insights.append(f"Top region: {top_region.iloc[0]} contributes ${top_region['revenue']:,.2f}; the weakest of the top regions is {bottom_region.iloc[0]}.")

    if not artifacts.product_sales.empty:
        top_product = artifacts.product_sales.iloc[0]
        bottom_product = artifacts.product_sales.iloc[-1]
        insights.append(f"Top product/category: {top_product.iloc[0]} contributes ${top_product['revenue']:,.2f}; the lowest among the top performers is {bottom_product.iloc[0]}.")

    if not artifacts.customer_summary.empty:
        churn_text = f"{churn_rate:.1%}" if pd.notna(churn_rate) else "not available"
        at_risk_count = int(artifacts.customer_summary["at_risk_flag"].sum())
        churned_count = int(artifacts.customer_summary["churned_flag"].sum())
        insights.append(f"Customer churn is {churn_text}, with {at_risk_count} at-risk customers and {churned_count} churned customers based on a 90-day inactivity rule.")
    else:
        insights.append("Customer-level churn analysis is unavailable because no usable customer_id column was found.")

    if not artifacts.seasonality.empty:
        peak_row = artifacts.seasonality.sort_values("average_revenue", ascending=False).iloc[0]
        trough_row = artifacts.seasonality.sort_values("average_revenue", ascending=True).iloc[0]
        insights.append(f"Seasonality is visible, with {peak_row['month_name']} as the peak month and {trough_row['month_name']} as the weakest month.")

    if not artifacts.outliers.empty:
        insights.append(f"IQR-based outlier detection flagged {len(artifacts.outliers):,} unusually large transactions, which should be checked for promotions, enterprise deals, or data quality issues.")
    else:
        insights.append("No strong transaction-level outliers were detected by the IQR rule.")

    if not artifacts.monthly_anomalies.empty:
        months = ", ".join(pd.to_datetime(artifacts.monthly_anomalies["year_month"]).dt.strftime("%b %Y").tolist())
        insights.append(f"Monthly anomaly spikes were detected in: {months}.")
    else:
        insights.append("No monthly revenue anomalies crossed the ±2 standard deviation threshold.")

    insights.extend(
        [
            "Double down on the top-performing region and product line with focused inventory planning and targeted campaigns.",
            "Investigate the lowest-performing region/category for pricing, assortment, or local-market issues.",
            "Launch retention and win-back offers for at-risk customers before they cross the churn threshold.",
            "Use seasonal peaks to schedule promotions, staffing, and stock replenishment ahead of demand spikes.",
            "Review outlier transactions and monthly anomalies to separate true large deals from possible data errors.",
        ]
    )
    return insights


def create_dashboard(artifacts: PipelineArtifacts, output_path: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": "white",
            "axes.edgecolor": "#d1d5db",
            "axes.labelcolor": "#111827",
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "text.color": "#111827",
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )

    fig = plt.figure(figsize=(24, 22), constrained_layout=False)
    fig.patch.set_facecolor(BG_COLOR)
    grid = fig.add_gridspec(4, 2, height_ratios=[1.25, 1.0, 1.0, 1.1], hspace=0.35, wspace=0.18)
    fig.suptitle("Sales Performance Analytics Dashboard", fontsize=24, fontweight="bold", y=0.985)
    churn_text = f"{artifacts.kpis['churn_rate']:.1%}" if pd.notna(artifacts.kpis["churn_rate"]) else "n/a"
    subtitle = f"Revenue: ${artifacts.kpis['total_revenue']:,.0f} | AOV: ${artifacts.kpis['average_order_value']:,.2f} | Orders: {artifacts.kpis['order_count']:,} | Churn: {churn_text}"
    fig.text(
        0.5,
        0.958,
        subtitle,
        ha="center",
        va="center",
        fontsize=12,
        color=COLOR_MUTED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#d1d5db"),
    )

    ax1 = fig.add_subplot(grid[0, :])
    monthly_plot = artifacts.monthly_sales.copy()
    monthly_plot["rolling_mean"] = monthly_plot["revenue"].rolling(window=3, min_periods=1).mean()
    sns.lineplot(data=monthly_plot, x="year_month", y="revenue", marker="o", linewidth=2.5, ax=ax1, color=COLOR_PRIMARY, label="Monthly revenue")
    sns.lineplot(data=monthly_plot, x="year_month", y="rolling_mean", linewidth=3, ax=ax1, color=COLOR_SECONDARY, label="3-month moving average")
    if not artifacts.monthly_anomalies.empty:
        ax1.scatter(artifacts.monthly_anomalies["year_month"], artifacts.monthly_anomalies["revenue"], color=COLOR_ALERT, s=80, zorder=5, label="Anomaly")
    ax1.set_title("Revenue Trends Over Time")
    ax1.set_xlabel("")
    ax1.set_ylabel("Revenue")
    ax1.tick_params(axis="x", rotation=35)
    ax1.legend(loc="upper left", frameon=True)

    ax2 = fig.add_subplot(grid[1, 0])
    if not artifacts.region_sales.empty:
        region_df = artifacts.region_sales.sort_values("revenue")
        sns.barplot(data=region_df, y=region_df.columns[0], x="revenue", ax=ax2, palette="Blues_r")
        ax2.set_title("Regional Performance")
        ax2.set_xlabel("Revenue")
        ax2.set_ylabel("")
    else:
        ax2.text(0.5, 0.5, "No region column available", ha="center", va="center", fontsize=14)
        ax2.axis("off")

    ax3 = fig.add_subplot(grid[1, 1])
    if not artifacts.product_sales.empty:
        product_df = artifacts.product_sales.sort_values("revenue")
        sns.barplot(data=product_df, y=product_df.columns[0], x="revenue", ax=ax3, palette="Greens_r")
        ax3.set_title("Product / Category Performance")
        ax3.set_xlabel("Revenue")
        ax3.set_ylabel("")
    else:
        ax3.text(0.5, 0.5, "No product/category column available", ha="center", va="center", fontsize=14)
        ax3.axis("off")

    ax4 = fig.add_subplot(grid[2, 0])
    sns.barplot(data=artifacts.seasonality, x="month_name", y="seasonal_index", ax=ax4, palette="Oranges_r")
    ax4.axhline(1.0, color=COLOR_MUTED, linestyle="--", linewidth=1)
    ax4.set_title("Seasonality Pattern (Seasonal Index)")
    ax4.set_xlabel("")
    ax4.set_ylabel("Index vs. Average")
    ax4.tick_params(axis="x", rotation=35)

    ax5 = fig.add_subplot(grid[2, 1])
    if not artifacts.customer_summary.empty:
        churn_frame = pd.DataFrame(
            {
                "status": ["Active", "At Risk", "Churned"],
                "customers": [
                    int(artifacts.customer_summary["active_flag"].sum()),
                    int(artifacts.customer_summary["at_risk_flag"].sum()),
                    int(artifacts.customer_summary["churned_flag"].sum()),
                ],
            }
        )
        sns.barplot(data=churn_frame, x="status", y="customers", ax=ax5, palette=[COLOR_SECONDARY, COLOR_ACCENT, COLOR_ALERT])
        ax5.set_title("Customer Churn Indicators")
        ax5.set_xlabel("")
        ax5.set_ylabel("Customers")
        for idx, value in enumerate(churn_frame["customers"]):
            ax5.text(idx, value + max(churn_frame["customers"]) * 0.02 + 0.1, f"{value}", ha="center", fontsize=10)
    else:
        ax5.text(0.5, 0.5, "No customer_id column available", ha="center", va="center", fontsize=14)
        ax5.axis("off")

    ax6 = fig.add_subplot(grid[3, 0])
    if not artifacts.correlation.empty:
        sns.heatmap(artifacts.correlation, cmap="RdBu_r", center=0, ax=ax6, annot=False, cbar=True, linewidths=0.5)
        ax6.set_title("Numeric Correlation Heatmap")
    else:
        ax6.text(0.5, 0.5, "Not enough numeric fields for a heatmap", ha="center", va="center", fontsize=14)
        ax6.axis("off")

    ax7 = fig.add_subplot(grid[3, 1])
    revenue_series = artifacts.cleaned["total_revenue"].dropna()
    if not revenue_series.empty:
        lower = artifacts.kpis.get("outlier_bounds", {}).get("lower_bound", revenue_series.min())
        upper = artifacts.kpis.get("outlier_bounds", {}).get("upper_bound", revenue_series.max())
        sns.histplot(revenue_series, bins=30, kde=True, ax=ax7, color=COLOR_PRIMARY, alpha=0.65)
        ax7.axvline(lower, color=COLOR_ALERT, linestyle="--", linewidth=2, label="IQR bounds")
        ax7.axvline(upper, color=COLOR_ALERT, linestyle="--", linewidth=2)
        outlier_count = int(artifacts.kpis.get("outlier_bounds", {}).get("outlier_count", 0))
        ax7.set_title(f"Revenue Outliers and Distribution ({outlier_count} flagged)")
        ax7.set_xlabel("Transaction revenue")
        ax7.set_ylabel("Count")
        ax7.legend(loc="upper right")
    else:
        ax7.text(0.5, 0.5, "No revenue data available", ha="center", va="center", fontsize=14)
        ax7.axis("off")

    fig.subplots_adjust(top=0.92, left=0.04, right=0.98, bottom=0.03, hspace=0.42, wspace=0.18)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_tables(artifacts: PipelineArtifacts, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts.cleaned.to_csv(output_dir / "cleaned_sales_data.csv", index=False)
    artifacts.daily_sales.to_csv(output_dir / "daily_sales.csv", index=False)
    artifacts.monthly_sales.to_csv(output_dir / "monthly_sales.csv", index=False)
    artifacts.yearly_sales.to_csv(output_dir / "yearly_sales.csv", index=False)
    artifacts.region_sales.to_csv(output_dir / "regional_performance.csv", index=False)
    artifacts.product_sales.to_csv(output_dir / "product_performance.csv", index=False)
    artifacts.seasonality.to_csv(output_dir / "seasonality_summary.csv", index=False)
    artifacts.outliers.to_csv(output_dir / "transaction_outliers.csv", index=False)
    artifacts.monthly_anomalies.to_csv(output_dir / "monthly_anomalies.csv", index=False)
    if not artifacts.customer_summary.empty:
        artifacts.customer_summary.to_csv(output_dir / "customer_segments.csv", index=False)
    kpi_rows = []
    for key, value in artifacts.kpis.items():
        kpi_rows.append({"metric": key, "value": json.dumps(value, default=str) if isinstance(value, dict) else value})
    pd.DataFrame(kpi_rows).to_csv(output_dir / "kpis.csv", index=False)
    insights_path = output_dir / "business_insights.md"
    with insights_path.open("w", encoding="utf-8") as f:
        f.write("# Sales Performance Insights\n\n")
        for insight in artifacts.insights:
            f.write(f"- {insight}\n")


def save_demo_data(df: pd.DataFrame, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    demo_path = output_dir / DEMO_DATA_FILENAME
    df.to_csv(demo_path, index=False)
    return demo_path


def run_pipeline(input_path: Optional[Path], output_dir: Path, sheet_name: int | str = 0, demo_rows: int = 6000) -> PipelineArtifacts:
    if input_path is None:
        raw = generate_demo_sales_data(rows=demo_rows)
        save_demo_data(raw, output_dir)
    else:
        raw = load_sales_data(input_path, sheet_name=sheet_name)

    cleaned, _ = clean_sales_data(raw)
    customer_summary = build_customer_summary(cleaned)
    daily_sales, monthly_sales, yearly_sales = aggregate_sales(cleaned)
    region_sales = aggregate_dimension(cleaned, "region") if "region" in cleaned.columns else pd.DataFrame()
    if "product_name" in cleaned.columns and cleaned["product_name"].nunique(dropna=False) > 1:
        product_sales = aggregate_dimension(cleaned, "product_name")
    elif "category" in cleaned.columns:
        product_sales = aggregate_dimension(cleaned, "category")
    else:
        product_sales = pd.DataFrame()

    seasonality = analyze_seasonality(monthly_sales)
    outliers, outlier_bounds = detect_outliers(cleaned, "total_revenue")
    monthly_anomalies = detect_monthly_anomalies(monthly_sales)
    correlation = cleaned.select_dtypes(include=[np.number]).corr()
    if correlation.empty:
        correlation = pd.DataFrame()

    kpis = compute_kpis(cleaned, monthly_sales, customer_summary, region_sales, product_sales)
    kpis["outlier_bounds"] = outlier_bounds
    if not seasonality.empty:
        peak = seasonality.sort_values("average_revenue", ascending=False).iloc[0]
        trough = seasonality.sort_values("average_revenue", ascending=True).iloc[0]
        kpis["peak_month"] = peak["month_name"]
        kpis["low_month"] = trough["month_name"]
        kpis["seasonal_peak_index"] = float(peak["seasonal_index"])

    artifacts = PipelineArtifacts(
        raw=raw,
        cleaned=cleaned,
        customer_summary=customer_summary,
        monthly_sales=monthly_sales,
        yearly_sales=yearly_sales,
        daily_sales=daily_sales,
        region_sales=region_sales,
        product_sales=product_sales,
        seasonality=seasonality,
        outliers=outliers,
        monthly_anomalies=monthly_anomalies,
        correlation=correlation,
        kpis=kpis,
        insights=[],
    )
    artifacts.insights = build_insights(artifacts)
    save_tables(artifacts, output_dir)
    create_dashboard(artifacts, output_dir / "sales_performance_dashboard.png")
    return artifacts


def print_summary(artifacts: PipelineArtifacts) -> None:
    print("\nSales Performance Analytics Summary")
    print("=" * 40)
    print(f"Total revenue: ${artifacts.kpis['total_revenue']:,.2f}")
    print(f"Orders: {artifacts.kpis['order_count']:,}")
    print(f"Average order value: ${artifacts.kpis['average_order_value']:,.2f}")
    if pd.notna(artifacts.kpis["latest_month_growth_rate"]):
        print(f"Latest monthly growth: {artifacts.kpis['latest_month_growth_rate']:.2%}")
    if pd.notna(artifacts.kpis["churn_rate"]):
        print(f"Customer churn rate: {artifacts.kpis['churn_rate']:.2%}")
    if artifacts.kpis.get("top_region"):
        top_region = artifacts.kpis["top_region"]
        region_label = next((key for key in ["region", "state", "territory", "market"] if key in top_region), None)
        if region_label:
            print(f"Top region: {top_region[region_label]}")
    if artifacts.kpis.get("top_product"):
        top_product = artifacts.kpis["top_product"]
        label_key = next((key for key in ["product_name", "category"] if key in top_product), None)
        if label_key:
            print(f"Top product/category: {top_product[label_key]}")
    print("\nKey Insights")
    for insight in artifacts.insights:
        print(f"- {insight}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Sales Performance Analytics Dashboard from CSV or Excel data.")
    parser.add_argument("--input", type=str, default=None, help="Path to the raw CSV/Excel sales file.")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR_DEFAULT), help="Directory for charts and reports.")
    parser.add_argument("--sheet-name", type=str, default="0", help="Excel sheet name or index (default: 0).")
    parser.add_argument("--demo-rows", type=int, default=6000, help="Rows to generate when no input file is provided.")
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    args = parse_args()
    input_path = Path(args.input) if args.input else None
    output_dir = Path(args.output_dir)
    try:
        sheet_name: int | str = int(args.sheet_name)
    except ValueError:
        sheet_name = args.sheet_name
    artifacts = run_pipeline(input_path=input_path, output_dir=output_dir, sheet_name=sheet_name, demo_rows=args.demo_rows)
    print_summary(artifacts)
    print(f"\nDashboard image: {output_dir / 'sales_performance_dashboard.png'}")
    print(f"Reports folder: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
