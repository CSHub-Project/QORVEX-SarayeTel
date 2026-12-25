from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRAM_DIR = PROJECT_ROOT / "programs" / "01-retail-sales-intelligence"
PROGRAM_OUTPUT_DIR = (
    PROGRAM_DIR / "outputs" / "program_06_sales_forecasting"
)

WEEKLY_FILE = PROGRAM_OUTPUT_DIR / "eda" / "weekly_sales_dataset.csv"
EVALUATION_DIR = PROGRAM_OUTPUT_DIR / "evaluation"
CHARTS_DIR = PROGRAM_OUTPUT_DIR / "charts"

DRIVER_SUMMARY_FILE = EVALUATION_DIR / "weekly_revenue_drivers_summary.csv"
TOP_WEEKS_FILE = EVALUATION_DIR / "weekly_revenue_driver_extremes.csv"
SCATTER_CHART = CHARTS_DIR / "weekly_orders_vs_revenue.png"
REVENUE_PER_ORDER_CHART = CHARTS_DIR / "weekly_revenue_per_order.png"


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

def load_data():
    if not WEEKLY_FILE.exists():
        raise FileNotFoundError(
            f"Weekly dataset not found: {WEEKLY_FILE}\n"
            "Run sales_forecasting_weekly_eda.py first."
        )

    df = pd.read_csv(
        WEEKLY_FILE,
        parse_dates=["week_start_saturday", "week_ending_friday"],
    )

    required = {
        "week_start_saturday",
        "week_ending_friday",
        "days_observed",
        "is_complete_week",
        "weekly_revenue",
        "weekly_orders",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = df.loc[df["is_complete_week"].astype(bool)].copy()
    df = df.sort_values("week_ending_friday").reset_index(drop=True)

    numeric = ["weekly_revenue", "weekly_orders"]
    if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Revenue/order data contains missing or non-finite values.")

    if (df[numeric] < 0).any().any():
        raise ValueError("Negative revenue or order counts found.")

    if (df["weekly_orders"] % 1 != 0).any():
        raise ValueError("Weekly order counts must be whole numbers.")

    if (df["weekly_orders"] == 0).any():
        raise ValueError(
            "A complete week has zero orders. Revenue per order cannot be "
            "calculated safely without reviewing that record."
        )

    df["revenue_per_order"] = (
        df["weekly_revenue"] / df["weekly_orders"]
    )

    return df


# --------------------------------------------------
# 3. DRIVER SUMMARY
# --------------------------------------------------

def safe_corr(left, right):
    if left.nunique() < 2 or right.nunique() < 2:
        return np.nan
    return left.corr(right)


def build_summary(df):
    rows = [
        {
            "relationship": "Weekly orders vs weekly revenue",
            "pearson_correlation": safe_corr(
                df["weekly_orders"], df["weekly_revenue"]
            ),
            "spearman_correlation": df["weekly_orders"].corr(
                df["weekly_revenue"], method="spearman"
            ),
        },
        {
            "relationship": "Revenue per order vs weekly revenue",
            "pearson_correlation": safe_corr(
                df["revenue_per_order"], df["weekly_revenue"]
            ),
            "spearman_correlation": df["revenue_per_order"].corr(
                df["weekly_revenue"], method="spearman"
            ),
        },
        {
            "relationship": "Weekly orders vs revenue per order",
            "pearson_correlation": safe_corr(
                df["weekly_orders"], df["revenue_per_order"]
            ),
            "spearman_correlation": df["weekly_orders"].corr(
                df["revenue_per_order"], method="spearman"
            ),
        },
    ]

    summary = pd.DataFrame(rows)

    descriptive = pd.DataFrame([
        {
            "metric": "weekly_orders",
            "mean": df["weekly_orders"].mean(),
            "median": df["weekly_orders"].median(),
            "std": df["weekly_orders"].std(),
            "min": df["weekly_orders"].min(),
            "max": df["weekly_orders"].max(),
        },
        {
            "metric": "weekly_revenue",
            "mean": df["weekly_revenue"].mean(),
            "median": df["weekly_revenue"].median(),
            "std": df["weekly_revenue"].std(),
            "min": df["weekly_revenue"].min(),
            "max": df["weekly_revenue"].max(),
        },
        {
            "metric": "revenue_per_order",
            "mean": df["revenue_per_order"].mean(),
            "median": df["revenue_per_order"].median(),
            "std": df["revenue_per_order"].std(),
            "min": df["revenue_per_order"].min(),
            "max": df["revenue_per_order"].max(),
        },
    ])

    return summary, descriptive


# --------------------------------------------------
# 4. EXTREME WEEKS
# --------------------------------------------------

def build_extremes(df, n=10):
    high = df.nlargest(n, "weekly_revenue").copy()
    high["revenue_rank"] = "Highest"

    low = df.nsmallest(n, "weekly_revenue").copy()
    low["revenue_rank"] = "Lowest"

    result = pd.concat([high, low], ignore_index=True)
    return result[
        [
            "revenue_rank",
            "week_start_saturday",
            "week_ending_friday",
            "weekly_revenue",
            "weekly_orders",
            "revenue_per_order",
        ]
    ]


# --------------------------------------------------
# 5. CHARTS
# --------------------------------------------------

def create_orders_revenue_chart(df):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df["weekly_orders"], df["weekly_revenue"], alpha=0.8)

    ax.set_title("Weekly Orders vs Weekly Revenue")
    ax.set_xlabel("Weekly orders")
    ax.set_ylabel("Weekly revenue")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(SCATTER_CHART, dpi=150)
    plt.close(fig)


def create_revenue_per_order_chart(df):
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(
        df["week_ending_friday"],
        df["revenue_per_order"],
        marker="o",
        markersize=3,
        linewidth=1.5,
    )

    ax.set_title("Weekly Revenue per Order")
    ax.set_xlabel("Week ending Friday")
    ax.set_ylabel("Revenue per order")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(REVENUE_PER_ORDER_CHART, dpi=150)
    plt.close(fig)


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    correlation_summary, descriptive = build_summary(df)
    extremes = build_extremes(df)

    correlation_summary.to_csv(DRIVER_SUMMARY_FILE, index=False)
    extremes.to_csv(TOP_WEEKS_FILE, index=False)
    create_orders_revenue_chart(df)
    create_revenue_per_order_chart(df)

    print("\nWEEKLY REVENUE DRIVER ANALYSIS")
    print("=" * 78)
    print(f"Complete weeks: {len(df)}")
    print(
        f"Period: {df['week_ending_friday'].min().date()} "
        f"to {df['week_ending_friday'].max().date()}"
    )

    print("\nDESCRIPTIVE STATISTICS")
    print("-" * 78)
    print(descriptive.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\nCORRELATION ANALYSIS")
    print("-" * 78)
    print(
        correlation_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:,.4f}",
        )
    )

    print("\nHIGHEST AND LOWEST REVENUE WEEKS")
    print("-" * 78)
    print(
        extremes.to_string(
            index=False,
            float_format=lambda x: f"{x:,.2f}",
        )
    )

    print("\nSAVED FILES")
    for path in [
        DRIVER_SUMMARY_FILE,
        TOP_WEEKS_FILE,
        SCATTER_CHART,
        REVENUE_PER_ORDER_CHART,
    ]:
        print(path)

    print(
        "\nInterpretation note: Correlation does not establish causation. "
        "Weekly revenue per order is an aggregate ratio, not the mean "
        "customer basket value unless each order is represented consistently."
    )


if __name__ == "__main__":
    main()
