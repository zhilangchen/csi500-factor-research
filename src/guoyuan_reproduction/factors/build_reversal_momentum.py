"""Build the 5-day reversal and 20-day momentum factor panel.

Primary factor (short-term reversal):

    rev5_raw = -(adj_close_t / adj_close_{t-5} - 1)

A positive ``rev5_raw`` means a larger past 5-day loss; a higher value is a
stronger reversal candidate.

Control factor (momentum):

    mom20_raw = adj_close_t / adj_close_{t-20} - 1

A positive ``mom20_raw`` means a larger past 20-day gain.

Cross-section:

    eligible = member
               & tradable
               & not ST
               & listed for at least 60 observations
               & both 5-day and 20-day history valid
               & not the 688065 suspended-with-trading anomaly

Within each eligible cross-section, the factor is winsorized at 1%/99%,
z-scored (population standard deviation), and percentile-ranked.  The rank
version is a robustness counterpart and is computed from the raw factor.
"""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

ADJUSTED_FILE = (
    PROJECT_ROOT / "data/processed/prices/zz500_adjusted_daily.parquet"
)
PANEL_FILE = (
    PROJECT_ROOT / "data/processed/prices/zz500_constituent_daily_panel.parquet"
)
MAPPING_FILE = PROJECT_ROOT / "reports/tables/security_id_mapping.csv"

OUTPUT_DIR = PROJECT_ROOT / "data/processed/factors"
REPORT_DIR = PROJECT_ROOT / "reports/tables"

FACTOR_FILE = OUTPUT_DIR / "zz500_factor_reversal_momentum.parquet"
SUMMARY_FILE = REPORT_DIR / "factor_construction_summary.csv"
COVERAGE_FILE = REPORT_DIR / "factor_daily_coverage.csv"
VALIDATION_FILE = REPORT_DIR / "factor_construction_validation.csv"

LEFT_CENSOR_DATE = pd.Timestamp("2015-01-05")
LISTING_WARMUP_OBS = 60
MIN_CROSS_SECTION = 50

TRANSFORM_COLUMNS = [
    "rev5_winsor",
    "rev5_z",
    "rev5_rank",
    "mom20_winsor",
    "mom20_z",
    "mom20_rank",
]

FACTOR_COLUMNS = [
    "date",
    "security_id",
    "code",
    "rev5_raw",
    "mom20_raw",
    "rev5_winsor",
    "rev5_z",
    "rev5_rank",
    "mom20_winsor",
    "mom20_z",
    "mom20_rank",
    "is_member",
    "is_tradable",
    "is_st",
    "meets_listing_60d",
    "history_valid",
    "enters_cross_section",
    "is_left_censored",
    "listing_age_obs",
    "is_suspended",
    "is_suspended_anomaly",
    "tradestatus",
    "volume",
    "adj_close",
    "ret",
]


# ---------------------------------------------------------------------------
# 1. Load inputs
# ---------------------------------------------------------------------------

def load_adjusted():
    if not ADJUSTED_FILE.exists():
        raise FileNotFoundError(f"Adjusted price file not found: {ADJUSTED_FILE}")

    adjusted = pd.read_parquet(ADJUSTED_FILE)

    required = {
        "date",
        "security_id",
        "code",
        "adj_close",
        "ret",
        "tradestatus",
        "volume",
        "isST",
        "is_suspended",
        "is_suspended_anomaly",
    }
    missing = required - set(adjusted.columns)
    if missing:
        raise ValueError(f"Missing adjusted-price columns: {sorted(missing)}")

    adjusted = adjusted.copy()
    adjusted["date"] = pd.to_datetime(adjusted["date"])
    adjusted["code"] = adjusted["code"].astype("string")
    adjusted["security_id"] = adjusted["security_id"].astype("string")
    return adjusted


def load_membership():
    if not PANEL_FILE.exists():
        raise FileNotFoundError(f"Panel file not found: {PANEL_FILE}")
    if not MAPPING_FILE.exists():
        raise FileNotFoundError(f"Mapping file not found: {MAPPING_FILE}")

    panel = pd.read_parquet(PANEL_FILE)
    panel["date"] = pd.to_datetime(panel["date"])
    panel["code"] = panel["code"].astype("string")

    mapping = pd.read_csv(
        MAPPING_FILE,
        dtype={"code": "string", "security_id": "string"},
    )

    panel = panel.merge(
        mapping[["code", "security_id"]],
        on="code",
        how="left",
        validate="many_to_one",
    )

    if panel["security_id"].isna().any():
        raise ValueError("Some panel rows have no security_id mapping")

    member_keys = panel[["date", "security_id"]].drop_duplicates().copy()
    member_keys["is_member"] = True

    if member_keys.duplicated(["date", "security_id"]).any():
        raise ValueError("Duplicate member keys after security_id mapping")

    return member_keys, len(panel)


# ---------------------------------------------------------------------------
# 2. Factor construction
# ---------------------------------------------------------------------------

def zscore(series):
    std = series.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(np.nan, index=series.index)
    return (series - series.mean()) / std


def winsorize(series):
    return series.clip(
        series.quantile(0.01),
        series.quantile(0.99),
    )


def build_factor_base(adjusted, member_keys):
    factor = adjusted.sort_values(["security_id", "date"]).copy()

    grouped_close = factor.groupby("security_id")["adj_close"]

    # Primary: 5-day reversal.  Control: 20-day momentum.
    factor["rev5_raw"] = -(
        factor["adj_close"] / grouped_close.shift(5) - 1.0
    )
    factor["mom20_raw"] = (
        factor["adj_close"] / grouped_close.shift(20) - 1.0
    )

    factor["listing_age_obs"] = factor.groupby("security_id").cumcount()
    first_date = factor.groupby("security_id")["date"].transform("min")
    factor["is_left_censored"] = first_date == LEFT_CENSOR_DATE
    factor["meets_listing_60d"] = (
        factor["is_left_censored"]
        | (factor["listing_age_obs"] >= LISTING_WARMUP_OBS)
    )

    factor["history_valid"] = (
        factor["rev5_raw"].notna()
        & factor["mom20_raw"].notna()
        & np.isfinite(factor["rev5_raw"])
        & np.isfinite(factor["mom20_raw"])
    )

    factor = factor.merge(
        member_keys,
        on=["date", "security_id"],
        how="left",
    )
    factor["is_member"] = factor["is_member"].fillna(False).astype(bool)

    factor["is_st"] = factor["isST"] == 1

    # Trading status is independent of index membership: a non-member can be
    # trading normally.  Membership is combined in enters_cross_section.
    factor["is_tradable"] = (
        (factor["tradestatus"] == 1)
        & (~factor["is_suspended"])
        & factor["ret"].notna()
        & (factor["volume"] > 0)
        & (~factor["is_suspended_anomaly"])
    )

    factor["enters_cross_section"] = (
        factor["is_member"]
        & factor["is_tradable"]
        & (~factor["is_st"])
        & factor["meets_listing_60d"]
        & factor["history_valid"]
        & (~factor["is_suspended_anomaly"])
    )

    factor = factor.sort_values(["date", "security_id"]).reset_index(drop=True)
    return factor


def apply_cross_section_transforms(factor):
    factor = factor.copy()

    for column in TRANSFORM_COLUMNS:
        factor[column] = np.nan

    eligible = factor.loc[factor["enters_cross_section"]].copy()
    counts = eligible.groupby("date").size()
    low_dates = counts[counts < MIN_CROSS_SECTION].index

    if len(low_dates):
        factor.loc[
            factor["date"].isin(low_dates),
            "enters_cross_section",
        ] = False
        eligible = factor.loc[factor["enters_cross_section"]].copy()

    for raw, prefix in [("rev5_raw", "rev5"), ("mom20_raw", "mom20")]:
        eligible[f"{prefix}_winsor"] = eligible.groupby("date")[raw].transform(
            winsorize
        )
        eligible[f"{prefix}_z"] = eligible.groupby("date")[
            f"{prefix}_winsor"
        ].transform(zscore)
        eligible[f"{prefix}_rank"] = eligible.groupby("date")[raw].rank(
            pct=True
        )

    for column in TRANSFORM_COLUMNS:
        factor.loc[eligible.index, column] = eligible[column]

    return factor, eligible, len(low_dates)


# ---------------------------------------------------------------------------
# 3. Validation
# ---------------------------------------------------------------------------

def validate_factor(factor, eligible, panel_rows, low_dates_count):
    checks = []

    def add(check, value, status="info"):
        checks.append({"check": check, "value": value, "status": status})

    duplicate_count = int(
        factor.duplicated(["date", "security_id"]).sum()
    )
    add(
        "duplicate_date_security",
        duplicate_count,
        "pass" if duplicate_count == 0 else "fail",
    )

    add("factor_rows", len(factor))
    add("security_ids", int(factor["security_id"].nunique()))
    add("codes", int(factor["code"].nunique()))
    add("dates", int(factor["date"].nunique()))
    add("panel_rows", panel_rows)

    member_rows = int(factor["is_member"].sum())
    add(
        "member_rows",
        member_rows,
        "pass" if member_rows == panel_rows else "fail",
    )
    add(
        "member_days",
        int(factor.loc[factor["is_member"], "date"].nunique()),
    )
    add("tradable_rows", int(factor["is_tradable"].sum()))
    add(
        "member_tradable_rows",
        int((factor["is_member"] & factor["is_tradable"]).sum()),
    )
    add("eligible_rows", int(factor["enters_cross_section"].sum()))
    add(
        "eligible_days",
        int(factor.loc[factor["enters_cross_section"], "date"].nunique()),
    )
    add("low_cross_section_dates", low_dates_count)

    enters_violation = int(
        (
            factor["enters_cross_section"]
            & (
                (~factor["is_member"])
                | (~factor["is_tradable"])
                | factor["is_st"]
                | (~factor["meets_listing_60d"])
                | (~factor["history_valid"])
                | factor["is_suspended_anomaly"]
            )
        ).sum()
    )
    add(
        "enters_cross_section_violations",
        enters_violation,
        "pass" if enters_violation == 0 else "fail",
    )

    for column in ["rev5_winsor", "rev5_z", "rev5_rank"]:
        nonnull = int(factor[column].notna().sum())
        add(
            f"{column}_nonnull_rows",
            nonnull,
            "pass" if nonnull == int(factor["enters_cross_section"].sum()) else "fail",
        )

    z_mean = eligible.groupby("date")["rev5_z"].mean().abs().max()
    z_std = eligible.groupby("date")["rev5_z"].agg(
        lambda s: s.std(ddof=0)
    )
    z_std_dev = (z_std - 1.0).abs().max()
    add(
        "rev5_z_max_abs_date_mean",
        float(z_mean),
        "pass" if float(z_mean) < 1e-10 else "fail",
    )
    add(
        "rev5_z_max_abs_date_std_minus_1",
        float(z_std_dev),
        "pass" if float(z_std_dev) < 1e-10 else "fail",
    )
    add("rev5_rank_min", float(eligible["rev5_rank"].min()))
    add("rev5_rank_max", float(eligible["rev5_rank"].max()))

    check = factor.sort_values(["security_id", "date"]).copy()
    grouped_close = check.groupby("security_id")["adj_close"]
    expected_rev5 = -(
        check["adj_close"] / grouped_close.shift(5) - 1.0
    )
    expected_mom20 = (
        check["adj_close"] / grouped_close.shift(20) - 1.0
    )
    rev5_diff = float((check["rev5_raw"] - expected_rev5).abs().max())
    mom20_diff = float((check["mom20_raw"] - expected_mom20).abs().max())
    add(
        "rev5_formula_max_abs_diff",
        rev5_diff,
        "pass" if rev5_diff < 1e-12 else "fail",
    )
    add(
        "mom20_formula_max_abs_diff",
        mom20_diff,
        "pass" if mom20_diff < 1e-12 else "fail",
    )

    history_mismatch = int(
        (
            factor["history_valid"]
            != (factor["rev5_raw"].notna() & factor["mom20_raw"].notna())
        ).sum()
    )
    add(
        "history_valid_mismatch",
        history_mismatch,
        "pass" if history_mismatch == 0 else "fail",
    )

    anomaly = factor[
        (factor["code"] == "sh.688065")
        & (factor["date"] == pd.Timestamp("2023-06-15"))
    ]
    if len(anomaly) == 1:
        row = anomaly.iloc[0]
        add(
            "anomaly_is_suspended_anomaly",
            bool(row["is_suspended_anomaly"]),
            "pass" if bool(row["is_suspended_anomaly"]) else "fail",
        )
        add(
            "anomaly_is_tradable",
            bool(row["is_tradable"]),
            "pass" if not bool(row["is_tradable"]) else "fail",
        )
        add(
            "anomaly_enters_cross_section",
            bool(row["enters_cross_section"]),
            "pass" if not bool(row["enters_cross_section"]) else "fail",
        )
    else:
        add("anomaly_row_count", len(anomaly), "fail")

    add(
        "is_st_member_rows",
        int(factor.loc[factor["is_member"], "is_st"].sum()),
    )
    add(
        "suspended_anomaly_rows",
        int(factor["is_suspended_anomaly"].sum()),
    )
    add(
        "meets_listing_60d_member_rows",
        int(factor.loc[factor["is_member"], "meets_listing_60d"].sum()),
    )
    add(
        "history_valid_member_rows",
        int(factor.loc[factor["is_member"], "history_valid"].sum()),
    )

    first_eligible = factor.loc[
        factor["enters_cross_section"], "date"
    ].min()
    last_eligible = factor.loc[
        factor["enters_cross_section"], "date"
    ].max()
    add("first_eligible_date", str(first_eligible.date()))
    add("last_eligible_date", str(last_eligible.date()))

    return pd.DataFrame(checks)


# ---------------------------------------------------------------------------
# 4. Summary and coverage
# ---------------------------------------------------------------------------

def build_summary(factor, eligible, validation):
    checks = validation.set_index("check")["value"]

    counts = eligible.groupby("date").size()
    cs_corr = []
    for _, group in eligible.groupby("date"):
        value = group["rev5_raw"].corr(group["mom20_raw"])
        if pd.notna(value):
            cs_corr.append(value)
    cs_corr = pd.Series(cs_corr)

    metrics = [
        {"metric": "factor_rows", "value": len(factor)},
        {
            "metric": "security_ids",
            "value": int(factor["security_id"].nunique()),
        },
        {"metric": "codes", "value": int(factor["code"].nunique())},
        {"metric": "dates", "value": int(factor["date"].nunique())},
        {"metric": "panel_rows", "value": int(checks["panel_rows"])},
        {"metric": "member_rows", "value": int(checks["member_rows"])},
        {"metric": "member_days", "value": int(checks["member_days"])},
        {"metric": "tradable_rows", "value": int(checks["tradable_rows"])},
        {
            "metric": "member_tradable_rows",
            "value": int(checks["member_tradable_rows"]),
        },
        {"metric": "eligible_rows", "value": int(checks["eligible_rows"])},
        {"metric": "eligible_days", "value": int(checks["eligible_days"])},
        {
            "metric": "eligible_min_per_day",
            "value": int(counts.min()),
        },
        {
            "metric": "eligible_median_per_day",
            "value": float(counts.median()),
        },
        {
            "metric": "eligible_max_per_day",
            "value": int(counts.max()),
        },
        {
            "metric": "low_cross_section_dates",
            "value": int(checks["low_cross_section_dates"]),
        },
        {
            "metric": "is_st_member_rows",
            "value": int(checks["is_st_member_rows"]),
        },
        {
            "metric": "suspended_anomaly_rows",
            "value": int(checks["suspended_anomaly_rows"]),
        },
        {
            "metric": "meets_listing_60d_member_rows",
            "value": int(checks["meets_listing_60d_member_rows"]),
        },
        {
            "metric": "history_valid_member_rows",
            "value": int(checks["history_valid_member_rows"]),
        },
        {
            "metric": "first_eligible_date",
            "value": str(checks["first_eligible_date"]),
        },
        {
            "metric": "last_eligible_date",
            "value": str(checks["last_eligible_date"]),
        },
        {
            "metric": "rev5_raw_mean",
            "value": float(eligible["rev5_raw"].mean()),
        },
        {
            "metric": "rev5_raw_std",
            "value": float(eligible["rev5_raw"].std(ddof=0)),
        },
        {
            "metric": "rev5_raw_min",
            "value": float(eligible["rev5_raw"].min()),
        },
        {
            "metric": "rev5_raw_max",
            "value": float(eligible["rev5_raw"].max()),
        },
        {
            "metric": "rev5_z_mean",
            "value": float(eligible["rev5_z"].mean()),
        },
        {
            "metric": "rev5_z_std",
            "value": float(eligible["rev5_z"].std(ddof=0)),
        },
        {
            "metric": "mom20_raw_mean",
            "value": float(eligible["mom20_raw"].mean()),
        },
        {
            "metric": "mom20_raw_std",
            "value": float(eligible["mom20_raw"].std(ddof=0)),
        },
        {
            "metric": "rev5_mom20_pooled_corr",
            "value": float(
                eligible["rev5_raw"].corr(eligible["mom20_raw"])
            ),
        },
        {
            "metric": "rev5_z_mom20_z_pooled_corr",
            "value": float(
                eligible["rev5_z"].corr(eligible["mom20_z"])
            ),
        },
        {
            "metric": "rev5_mom20_mean_cross_sectional_corr",
            "value": float(cs_corr.mean()),
        },
        {
            "metric": "coverage_ratio_eligible_to_member",
            "value": float(
                int(checks["eligible_rows"]) / int(checks["member_rows"])
            ),
        },
    ]

    return pd.DataFrame(metrics)


def build_coverage(factor):
    member = factor.loc[factor["is_member"]].copy()
    member["rev5_valid"] = member["rev5_raw"].notna()
    member["mom20_valid"] = member["mom20_raw"].notna()

    coverage = (
        member.groupby("date")
        .agg(
            member_count=("security_id", "size"),
            tradable_count=("is_tradable", "sum"),
            eligible_count=("enters_cross_section", "sum"),
            rev5_valid_count=("rev5_valid", "sum"),
            mom20_valid_count=("mom20_valid", "sum"),
        )
        .reset_index()
        .sort_values("date")
    )

    return coverage


# ---------------------------------------------------------------------------
# 5. Output
# ---------------------------------------------------------------------------

def write_outputs(factor, summary, coverage, validation):
    missing = set(FACTOR_COLUMNS) - set(factor.columns)
    if missing:
        raise ValueError(f"Missing factor columns: {sorted(missing)}")

    out = factor[FACTOR_COLUMNS].copy()

    out.to_parquet(
        FACTOR_FILE,
        index=False,
        engine="pyarrow",
        compression="zstd",
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    coverage.to_csv(
        COVERAGE_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    validation.to_csv(
        VALIDATION_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("构建 5 日短期反转 / 20 日动量因子")
    print("=" * 60)

    print("\n正在读取复权数据...")
    adjusted = load_adjusted()
    print(f"复权记录：{len(adjusted):,}")

    print("正在读取成分股面板与 security_id 映射...")
    member_keys, panel_rows = load_membership()
    print(f"成分记录：{panel_rows:,}")

    print("\n正在计算原始因子与过滤标记...")
    factor = build_factor_base(adjusted, member_keys)

    print("正在计算横截面 Winsorize / Z-score / Rank...")
    factor, eligible, low_dates_count = apply_cross_section_transforms(factor)

    print("\n正在校验...")
    validation = validate_factor(
        factor,
        eligible,
        panel_rows,
        low_dates_count,
    )

    failures = validation[validation["status"] == "fail"]
    if len(failures):
        print("\n校验失败：")
        print(failures.to_string(index=False))
        raise ValueError("Factor construction validation failed")

    summary = build_summary(factor, eligible, validation)
    coverage = build_coverage(factor)

    print("\n正在保存结果...")
    write_outputs(factor, summary, coverage, validation)

    print("\n" + "=" * 60)
    print("因子构建完成")
    print("=" * 60)

    print(f"因子记录：{len(factor):,}")
    print(f"security_id：{factor['security_id'].nunique():,}")
    print(f"成分记录：{int(factor['is_member'].sum()):,}")
    print(f"可交易记录（全样本）：{int(factor['is_tradable'].sum()):,}")
    print(
        "成分内可交易记录："
        f"{int((factor['is_member'] & factor['is_tradable']).sum()):,}"
    )
    print(f"进入截面记录：{int(factor['enters_cross_section'].sum()):,}")
    print(
        "进入截面日期："
        f"{factor.loc[factor['enters_cross_section'], 'date'].nunique():,}"
    )
    print(
        "首次/最后进入截面："
        f"{factor.loc[factor['enters_cross_section'], 'date'].min().date()} / "
        f"{factor.loc[factor['enters_cross_section'], 'date'].max().date()}"
    )
    print(
        "每日进入截面数量（min/median/max）："
        f"{eligible.groupby('date').size().min()} / "
        f"{eligible.groupby('date').size().median():.0f} / "
        f"{eligible.groupby('date').size().max()}"
    )
    print(f"低截面日期：{low_dates_count}")

    print("\n校验明细：")
    print(validation.to_string(index=False))

    print("\n输出文件：")
    print(FACTOR_FILE)
    print(SUMMARY_FILE)
    print(COVERAGE_FILE)
    print(VALIDATION_FILE)

    print("\n因子数据前5行：")
    print(factor[FACTOR_COLUMNS].head().to_string(index=False))


if __name__ == "__main__":
    main()
