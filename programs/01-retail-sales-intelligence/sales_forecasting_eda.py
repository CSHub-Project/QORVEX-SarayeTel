
from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from sales_forecasting import prepare_daily_sales


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# TIME FEATURES
# --------------------------------------------------

def add_time_features(df):

    df = df.copy()

    df["day_of_week"] = df["date"].dt.day_of_week

    weekday_names = {
        0: "Monday",
        1: "Tuesday",
        2: "Wednesday",
        3: "Thursday",
        4: "Friday",
        5: "Saturday",
        6: "Sunday"
    }

    df["weekday"] = df["day_of_week"].map(weekday_names)

    df["month"] = df["date"].dt.month

    df["day_of_year"] = df["date"].dt.day_of_year

    df["day_number"] = range(len(df))

    return df


# --------------------------------------------------
# WEEKDAY ANALYSIS
# --------------------------------------------------

def analyze_weekdays(df):

    weekday_order = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    result = (
        df.groupby("weekday")
        .agg(
            average_revenue=("daily_revenue", "mean"),
            average_orders=("daily_orders", "mean"),
            number_of_days=("date", "count")
        )
        .reindex(weekday_order)
        .reset_index()
    )

    print("\nAVERAGE SALES BY WEEKDAY")
    print("=" * 75)

    print(result.to_string(index=False))

    result.to_csv(
        OUTPUT_DIR / "weekday_sales_analysis.csv",
        index=False
    )

    return result


# --------------------------------------------------
# ROLLING AVERAGE ANALYSIS
# --------------------------------------------------

def analyze_rolling_trend(df):

    df = df.copy()

    df["rolling_7d"] = (
        df["daily_revenue"]
        .rolling(window=7)
        .mean()
    )

    df["rolling_30d"] = (
        df["daily_revenue"]
        .rolling(window=30)
        .mean()
    )

    df.to_csv(
        OUTPUT_DIR / "sales_rolling_trends.csv",
        index=False
    )

    return df


# --------------------------------------------------
# VISUALIZATION
# --------------------------------------------------

def create_visualizations(df, weekday_stats):

    # Daily revenue and rolling averages
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        df["date"],
        df["daily_revenue"] / 1e9,
        alpha=0.35,
        label="Daily Revenue"
    )

    ax.plot(
        df["date"],
        df["rolling_7d"] / 1e9,
        label="7-Day Rolling Average",
        linewidth=2
    )

    ax.plot(
        df["date"],
        df["rolling_30d"] / 1e9,
        label="30-Day Rolling Average",
        linewidth=2
    )

    ax.set_title("Daily Revenue and Rolling Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue (Billions)")
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "daily_revenue_rolling_average.png",
        dpi=150
    )

    plt.close(fig)

    # Average revenue by weekday
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        weekday_stats["weekday"],
        weekday_stats["average_revenue"] / 1e9
    )

    ax.set_title("Average Daily Revenue by Weekday")
    ax.set_xlabel("Weekday")
    ax.set_ylabel("Average Revenue (Billions)")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "average_revenue_by_weekday.png",
        dpi=150
    )

    plt.close(fig)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    df = prepare_daily_sales()

    df = add_time_features(df)

    weekday_stats = analyze_weekdays(df)

    df = analyze_rolling_trend(df)

    create_visualizations(df, weekday_stats)

    print("\nANALYSIS COMPLETED")
    print("=" * 65)
    print("Generated files:")

    for file in [
        "weekday_sales_analysis.csv",
        "sales_rolling_trends.csv",
        "daily_revenue_rolling_average.png",
        "average_revenue_by_weekday.png"
    ]:
        print(OUTPUT_DIR / file)


if __name__ == "__main__":
    main()
