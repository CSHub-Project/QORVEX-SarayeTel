from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRAM_DIR = PROJECT_ROOT / "programs" / "01-retail-sales-intelligence"
OUTPUT_ROOT = PROGRAM_DIR / "outputs"
PROGRAM_OUTPUT_DIR = OUTPUT_ROOT / "program_06_sales_forecasting"

# Use the complete daily dataset, not the feature dataset that drops
# the first 30 days for lag/rolling-feature warm-up.
DAILY_DATA_FILE = OUTPUT_ROOT / "daily_sales_dataset.csv"

EDA_DIR = PROGRAM_OUTPUT_DIR / "eda"
CHARTS_DIR = PROGRAM_OUTPUT_DIR / "charts"

WEEKLY_DATA_FILE = EDA_DIR / "weekly_sales_dataset.csv"
WEEKLY_SUMMARY_FILE = EDA_DIR / "weekly_sales_summary.csv"
WEEKLY_CHART_FILE = CHARTS_DIR / "weekly_revenue_trend.png"

# Iranian business week: Saturday through Friday.
WEEK_FREQUENCY = "W-FRI"


# --------------------------------------------------
# 2. LOAD AND VALIDATE DAILY DATA
# --------------------------------------------------

def load_daily_data():
    if not DAILY_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Daily dataset not found: {DAILY_DATA_FILE}\n"
            "Run sales_forecasting.py first."
        )

    df = pd.read_csv(DAILY_DATA_FILE, parse_dates=["date"])
    required = {"date", "daily_revenue", "daily_orders"}

    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.sort_values("date").reset_index(drop=True)

    if df["date"].isna().any() or df["date"].duplicated().any():
        raise ValueError("Dates contain missing or duplicate values.")

    if not np.isfinite(
        df[["daily_revenue", "daily_orders"]].to_numpy(dtype=float)
    ).all():
        raise ValueError("Daily data contains missing or non-finite values.")

    if (df["daily_revenue"] < 0).any() or (df["daily_orders"] < 0).any():
        raise ValueError("Negative revenue or order counts were found.")

    # Confirm that the daily series has no missing calendar dates.
    expected_dates = pd.date_range(
        start=df["date"].min(),
        end=df["date"].max(),
        freq="D",
    )
    if len(expected_dates) != len(df) or not df["date"].reset_index(drop=True).equals(
        pd.Series(expected_dates, name="date")
    ):
        raise ValueError(
            "Daily dataset is not continuous. Resolve missing dates before aggregation."
        )

    return df


# --------------------------------------------------
# 3. AGGREGATE SATURDAY-FRIDAY WEEKS
# --------------------------------------------------

def create_weekly_dataset(daily_df):
    indexed = daily_df.set_index("date")

    weekly = indexed.resample(
        WEEK_FREQUENCY,
        label="right",
        closed="right",
    ).agg(
        weekly_revenue=("daily_revenue", "sum"),
        weekly_orders=("daily_orders", "sum"),
        days_observed=("daily_revenue", "count"),
        zero_sales_days=("daily_revenue", lambda values: int((values == 0).sum())),
    )

    weekly.index.name = "week_ending_friday"
    weekly = weekly.reset_index()

    weekly["week_start_saturday"] = (
        weekly["week_ending_friday"] - pd.Timedelta(days=6)
    )
    weekly["is_complete_week"] = weekly["days_observed"].eq(7)
    weekly["zero_sales_week"] = weekly["weekly_revenue"].eq(0)

    weekly = weekly[
        [
            "week_start_saturday",
            "week_ending_friday",
            "days_observed",
            "is_complete_week",
            "weekly_revenue",
            "weekly_orders",
            "zero_sales_days",
            "zero_sales_week",
        ]
    ]

    return weekly


# --------------------------------------------------
# 4. SUMMARIZE DAILY VS WEEKLY SPARSITY
# --------------------------------------------------

def build_summary(daily_df, weekly_df):
    complete_weeks = weekly_df.loc[weekly_df["is_complete_week"]].copy()

    daily_zero_rate = (daily_df["daily_revenue"] == 0).mean() * 100
    all_week_zero_rate = (weekly_df["weekly_revenue"] == 0).mean() * 100

    complete_week_zero_rate = (
        (complete_weeks["weekly_revenue"] == 0).mean() * 100
        if not complete_weeks.empty
        else np.nan
    )

    records = [
        {
            "series": "Daily",
            "observations": len(daily_df),
            "zero_revenue_observations": int(
                (daily_df["daily_revenue"] == 0).sum()
            ),
            "zero_revenue_rate_pct": daily_zero_rate,
            "mean_revenue_per_period": daily_df["daily_revenue"].mean(),
            "median_revenue_per_period": daily_df["daily_revenue"].median(),
            "std_revenue_per_period": daily_df["daily_revenue"].std(),
            "period_definition": "Calendar day",
        },
        {
            "series": "Weekly_All",
            "observations": len(weekly_df),
            "zero_revenue_observations": int(
                (weekly_df["weekly_revenue"] == 0).sum()
            ),
            "zero_revenue_rate_pct": all_week_zero_rate,
            "mean_revenue_per_period": weekly_df["weekly_revenue"].mean(),
            "median_revenue_per_period": weekly_df["weekly_revenue"].median(),
            "std_revenue_per_period": weekly_df["weekly_revenue"].std(),
            "period_definition": "Saturday-Friday; includes partial boundary weeks",
        },
        {
            "series": "Weekly_Complete_Only",
            "observations": len(complete_weeks),
            "zero_revenue_observations": int(
                (complete_weeks["weekly_revenue"] == 0).sum()
            ),
            "zero_revenue_rate_pct": complete_week_zero_rate,
            "mean_revenue_per_period": complete_weeks["weekly_revenue"].mean(),
            "median_revenue_per_period": complete_weeks["weekly_revenue"].median(),
            "std_revenue_per_period": complete_weeks["weekly_revenue"].std(),
            "period_definition": "Complete Saturday-Friday weeks only",
        },
    ]

    return pd.DataFrame(records)


# --------------------------------------------------
# 5. CHART
# --------------------------------------------------

def create_weekly_chart(weekly_df):
    complete = weekly_df.loc[weekly_df["is_complete_week"]].copy()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(
        complete["week_ending_friday"],
        complete["weekly_revenue"],
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Weekly revenue (complete weeks)",
    )

    ax.set_title("Weekly Revenue — Saturday to Friday")
    ax.set_xlabel("Week ending Friday")
    ax.set_ylabel("Weekly revenue")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(WEEKLY_CHART_FILE, dpi=150)
    plt.close(fig)


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main():
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    daily_df = load_daily_data()
    weekly_df = create_weekly_dataset(daily_df)
    summary_df = build_summary(daily_df, weekly_df)

    weekly_df.to_csv(WEEKLY_DATA_FILE, index=False)
    summary_df.to_csv(WEEKLY_SUMMARY_FILE, index=False)
    create_weekly_chart(weekly_df)

    complete_weeks = weekly_df.loc[weekly_df["is_complete_week"]]

    print("\nWEEKLY SALES ANALYSIS")
    print("=" * 78)
    print("Week definition: Saturday through Friday")
    print(f"Daily observations: {len(daily_df):,}")
    print(f"Weekly observations: {len(weekly_df):,}")
    print(f"Complete weeks: {len(complete_weeks):,}")
    print(
        f"Daily date range: {daily_df['date'].min().date()} "
        f"to {daily_df['date'].max().date()}"
    )

    print("\nDAILY VS WEEKLY SUMMARY")
    print("-" * 78)
    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:,.2f}",
        )
    )

    print("\nFIRST 5 WEEKLY RECORDS")
    print("-" * 78)
    print(weekly_df.head().to_string(index=False))

    print("\nLAST 5 WEEKLY RECORDS")
    print("-" * 78)
    print(weekly_df.tail().to_string(index=False))

    print("\nSAVED FILES")
    print(WEEKLY_DATA_FILE)
    print(WEEKLY_SUMMARY_FILE)
    print(WEEKLY_CHART_FILE)

    print(
        "\nNote: First and last weeks may be partial. "
        "The summary reports complete weeks separately to avoid "
        "misinterpreting boundary weeks."
    )
    print(
        "Weekly unique customers are not calculated by summing daily "
        "unique-customer counts, because the same customer may appear "
        "on multiple days."
    )


if __name__ == "__main__":
    main()
