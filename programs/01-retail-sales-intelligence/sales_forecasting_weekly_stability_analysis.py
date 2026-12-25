from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROGRAM_DIR = PROJECT_ROOT / "programs" / "01-retail-sales-intelligence"
PROGRAM_OUTPUT_DIR = (
    PROGRAM_DIR / "outputs" / "program_06_sales_forecasting"
)

WEEKLY_DATA_FILE = PROGRAM_OUTPUT_DIR / "eda" / "weekly_sales_dataset.csv"
EVALUATION_DIR = PROGRAM_OUTPUT_DIR / "evaluation"
EDA_DIR = PROGRAM_OUTPUT_DIR / "eda"
CHARTS_DIR = PROGRAM_OUTPUT_DIR / "charts"

SUMMARY_FILE = EVALUATION_DIR / "weekly_stability_summary.csv"
PERIOD_FILE = EVALUATION_DIR / "weekly_period_comparison.csv"
LAG_FILE = EVALUATION_DIR / "weekly_lag_correlations.csv"
OUTLIERS_FILE = EVALUATION_DIR / "weekly_revenue_outliers.csv"
ROLLING_FILE = EDA_DIR / "weekly_rolling_statistics.csv"

TREND_CHART = CHARTS_DIR / "weekly_revenue_stability.png"
DISTRIBUTION_CHART = CHARTS_DIR / "weekly_revenue_train_test_distribution.png"

TARGET = "weekly_revenue"
TEST_SIZE = 0.20
ROLLING_WINDOW = 8


# --------------------------------------------------
# 2. LOAD AND VALIDATE
# --------------------------------------------------

def load_weekly_data():
    if not WEEKLY_DATA_FILE.exists():
        raise FileNotFoundError(
            f"Weekly dataset not found: {WEEKLY_DATA_FILE}\n"
            "Run sales_forecasting_weekly_eda.py first."
        )

    df = pd.read_csv(
        WEEKLY_DATA_FILE,
        parse_dates=["week_start_saturday", "week_ending_friday"],
    )

    required = {
        "week_start_saturday",
        "week_ending_friday",
        "days_observed",
        "is_complete_week",
        TARGET,
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Analyze only complete Saturday-Friday weeks.
    df = df.loc[df["is_complete_week"].astype(bool)].copy()
    df = df.sort_values("week_ending_friday").reset_index(drop=True)

    if len(df) < 20:
        raise ValueError("Too few complete weeks for stability analysis.")

    if df["week_ending_friday"].isna().any():
        raise ValueError("Missing week-ending dates.")

    if df["week_ending_friday"].duplicated().any():
        raise ValueError("Duplicate weekly dates found.")

    if not np.isfinite(df[TARGET].to_numpy(dtype=float)).all():
        raise ValueError("Weekly revenue contains missing/non-finite values.")

    if (df[TARGET] < 0).any():
        raise ValueError("Negative weekly revenue found.")

    if (df["days_observed"] != 7).any():
        raise ValueError("Incomplete weeks remain after filtering.")

    # Ensure no missing weekly periods between complete observations.
    expected = pd.date_range(
        start=df["week_ending_friday"].iloc[0],
        end=df["week_ending_friday"].iloc[-1],
        freq="W-FRI",
    )
    if not df["week_ending_friday"].reset_index(drop=True).equals(
        pd.Series(expected, name="week_ending_friday")
    ):
        raise ValueError("Weekly series contains missing Friday periods.")

    return df


# --------------------------------------------------
# 3. DESCRIPTIVE STATISTICS
# --------------------------------------------------

def describe_series(values):
    values = np.asarray(values, dtype=float)
    mean_value = float(np.mean(values))
    std_value = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan

    return {
        "observations": len(values),
        "mean": mean_value,
        "median": float(np.median(values)),
        "std": std_value,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "q1": float(np.quantile(values, 0.25)),
        "q3": float(np.quantile(values, 0.75)),
        "cv_pct": (
            std_value / mean_value * 100
            if mean_value != 0 and np.isfinite(std_value)
            else np.nan
        ),
        "zero_revenue_weeks": int(np.sum(values == 0)),
    }


def build_overall_summary(df):
    values = df[TARGET].to_numpy(dtype=float)
    x = np.arange(len(values), dtype=float)

    slope_per_week = float(np.polyfit(x, values, 1)[0])
    mean_value = float(np.mean(values))

    summary = describe_series(values)
    summary.update({
        "start_date": df["week_ending_friday"].min().date(),
        "end_date": df["week_ending_friday"].max().date(),
        "linear_trend_slope_per_week": slope_per_week,
        "linear_trend_pct_of_mean_per_week": (
            slope_per_week / mean_value * 100 if mean_value else np.nan
        ),
    })

    return pd.DataFrame([summary])


# --------------------------------------------------
# 4. TRAIN VS TEST DISTRIBUTION
# --------------------------------------------------

def build_period_comparison(df):
    split_index = int(len(df) * (1 - TEST_SIZE))
    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    records = []
    for period_name, group in [
        ("Training", train),
        ("Testing", test),
    ]:
        stats = describe_series(group[TARGET].to_numpy(dtype=float))
        stats.update({
            "period": period_name,
            "start_date": group["week_ending_friday"].min().date(),
            "end_date": group["week_ending_friday"].max().date(),
        })
        records.append(stats)

    return pd.DataFrame(records), split_index


# --------------------------------------------------
# 5. PERIOD-BASED DISTRIBUTION
# --------------------------------------------------

def build_calendar_period_summary(df):
    work = df.copy()
    iso = work["week_ending_friday"].dt.isocalendar()
    work["calendar_year"] = work["week_ending_friday"].dt.year
    work["calendar_quarter"] = work["week_ending_friday"].dt.quarter
    work["year_quarter"] = (
        work["calendar_year"].astype(str)
        + "-Q"
        + work["calendar_quarter"].astype(str)
    )

    records = []
    for period, group in work.groupby("year_quarter", sort=True):
        stats = describe_series(group[TARGET].to_numpy(dtype=float))
        stats.update({
            "year_quarter": period,
            "start_date": group["week_ending_friday"].min().date(),
            "end_date": group["week_ending_friday"].max().date(),
        })
        records.append(stats)

    return pd.DataFrame(records)


# --------------------------------------------------
# 6. LAG CORRELATIONS
# --------------------------------------------------

def build_lag_correlations(df, max_lag=8):
    values = df[TARGET]
    records = []

    for lag in range(1, max_lag + 1):
        records.append({
            "lag_weeks": lag,
            "pearson_correlation": values.corr(values.shift(lag)),
            "paired_observations": int(values.notna().sum() - lag),
        })

    return pd.DataFrame(records)


# --------------------------------------------------
# 7. OUTLIER IDENTIFICATION
# --------------------------------------------------

def identify_outliers(df):
    values = df[TARGET]
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    median = values.median()
    mad = np.median(np.abs(values.to_numpy(dtype=float) - median))

    result = df.loc[
        (values < lower_bound) | (values > upper_bound),
        ["week_start_saturday", "week_ending_friday", TARGET],
    ].copy()

    result["outlier_direction"] = np.where(
        result[TARGET] > upper_bound,
        "High",
        "Low",
    )
    result["iqr_lower_bound"] = lower_bound
    result["iqr_upper_bound"] = upper_bound
    result["robust_z_score"] = (
        0.6745 * (result[TARGET] - median) / mad
        if mad > 0
        else np.nan
    )

    return result.sort_values(TARGET, ascending=False)


# --------------------------------------------------
# 8. ROLLING STATISTICS
# --------------------------------------------------

def build_rolling_statistics(df):
    result = df[
        ["week_start_saturday", "week_ending_friday", TARGET]
    ].copy()

    result["rolling_mean_4_weeks"] = (
        result[TARGET].rolling(4, min_periods=4).mean()
    )
    result["rolling_std_4_weeks"] = (
        result[TARGET].rolling(4, min_periods=4).std()
    )
    result["rolling_mean_8_weeks"] = (
        result[TARGET].rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW).mean()
    )
    result["rolling_std_8_weeks"] = (
        result[TARGET].rolling(ROLLING_WINDOW, min_periods=ROLLING_WINDOW).std()
    )

    return result


# --------------------------------------------------
# 9. CHARTS
# --------------------------------------------------

def create_trend_chart(rolling_df, split_index):
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(
        rolling_df["week_ending_friday"],
        rolling_df[TARGET],
        label="Weekly revenue",
        alpha=0.65,
        linewidth=1.2,
    )
    ax.plot(
        rolling_df["week_ending_friday"],
        rolling_df["rolling_mean_8_weeks"],
        label="8-week rolling mean",
        linewidth=2,
    )

    if 0 < split_index < len(rolling_df):
        split_date = rolling_df.iloc[split_index]["week_ending_friday"]
        ax.axvline(
            split_date,
            linestyle="--",
            linewidth=1.5,
            label="Train/test boundary",
        )

    ax.set_title("Weekly Revenue Stability and 8-Week Rolling Mean")
    ax.set_xlabel("Week ending Friday")
    ax.set_ylabel("Weekly revenue")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(TREND_CHART, dpi=150)
    plt.close(fig)


def create_distribution_chart(df, split_index):
    train_values = df.iloc[:split_index][TARGET].to_numpy(dtype=float)
    test_values = df.iloc[split_index:][TARGET].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(train_values, bins=12, alpha=0.65, label="Training")
    ax.hist(test_values, bins=8, alpha=0.65, label="Testing")

    ax.set_title("Weekly Revenue Distribution: Training vs Testing")
    ax.set_xlabel("Weekly revenue")
    ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DISTRIBUTION_CHART, dpi=150)
    plt.close(fig)


# --------------------------------------------------
# 10. MAIN
# --------------------------------------------------

def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_weekly_data()

    overall = build_overall_summary(df)
    period_comparison, split_index = build_period_comparison(df)
    calendar_summary = build_calendar_period_summary(df)
    lag_correlations = build_lag_correlations(df)
    outliers = identify_outliers(df)
    rolling = build_rolling_statistics(df)

    overall.to_csv(SUMMARY_FILE, index=False)
    period_comparison.to_csv(PERIOD_FILE, index=False)
    lag_correlations.to_csv(LAG_FILE, index=False)
    outliers.to_csv(OUTLIERS_FILE, index=False)
    rolling.to_csv(ROLLING_FILE, index=False)

    # Calendar-quarter summary is kept as part of the EDA outputs.
    calendar_summary.to_csv(
        EDA_DIR / "weekly_calendar_quarter_summary.csv",
        index=False,
    )

    create_trend_chart(rolling, split_index)
    create_distribution_chart(df, split_index)

    print("\nWEEKLY DISTRIBUTION & STABILITY ANALYSIS")
    print("=" * 78)
    print(f"Complete weeks: {len(df)}")
    print(
        f"Date range: {df['week_ending_friday'].min().date()} "
        f"to {df['week_ending_friday'].max().date()}"
    )

    print("\nOVERALL SUMMARY")
    print("-" * 78)
    print(overall.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    print("\nTRAIN VS TEST")
    print("-" * 78)
    print(
        period_comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:,.4f}",
        )
    )

    print("\nCALENDAR QUARTER SUMMARY")
    print("-" * 78)
    print(
        calendar_summary.to_string(
            index=False,
            float_format=lambda x: f"{x:,.2f}",
        )
    )

    print("\nLAG CORRELATIONS")
    print("-" * 78)
    print(
        lag_correlations.to_string(
            index=False,
            float_format=lambda x: f"{x:,.4f}",
        )
    )

    print("\nIQR OUTLIERS")
    print("-" * 78)
    print(f"Outlier weeks identified: {len(outliers)}")
    if not outliers.empty:
        print(
            outliers.head(15).to_string(
                index=False,
                float_format=lambda x: f"{x:,.2f}",
            )
        )

    print("\nSAVED FILES")
    for path in [
        SUMMARY_FILE,
        PERIOD_FILE,
        EDA_DIR / "weekly_calendar_quarter_summary.csv",
        LAG_FILE,
        OUTLIERS_FILE,
        ROLLING_FILE,
        TREND_CHART,
        DISTRIBUTION_CHART,
    ]:
        print(path)

    print(
        "\nInterpretation note: IQR flags are statistical outliers, "
        "not proof of data errors. Negative R2 or weak lag correlations "
        "should be interpreted alongside the small weekly sample."
    )


if __name__ == "__main__":
    main()
