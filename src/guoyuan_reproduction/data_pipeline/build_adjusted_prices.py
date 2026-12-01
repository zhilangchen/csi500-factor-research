"""Build adjusted daily prices and returns for the CSI 500 historical universe.

The standardized price file uses unadjusted OHLC prices (``adjustflag=3``) and a
``preclose`` field that is the previous close adjusted for ex-rights events.
This script derives a daily adjustment factor from ``preclose / prev_close``,
builds a continuous adjusted close series, and recomputes the daily return as
``close / preclose - 1``.  The original ``pctChg`` field is retained unchanged
as an audit field.

Security-code change: ``sz.300114`` (old) and ``sz.302132`` (new) are mapped to
a single ``security_id``.  The old code is used before 2025-02-17 and the new
code from 2025-02-17.  ``302132``'s backfilled pre-switch history is dropped
because it duplicates the old code, and the old code's NaN placeholder on the
switch date is dropped because the new code has the valid row.
"""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "data/processed/prices/zz500_daily_all_history.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "data/processed/prices"
REPORT_DIR = PROJECT_ROOT / "reports/tables"

ADJUSTED_FILE = OUTPUT_DIR / "zz500_adjusted_daily.parquet"
MAPPING_FILE = REPORT_DIR / "security_id_mapping.csv"
SUMMARY_FILE = REPORT_DIR / "adjusted_price_summary.csv"
VALIDATION_FILE = REPORT_DIR / "adjusted_price_validation.csv"
ANOMALY_FILE = REPORT_DIR / "adjusted_price_anomalies.csv"

OLD_CODE = "sz.300114"
NEW_CODE = "sz.302132"
SWITCH_DATE = pd.Timestamp("2025-02-17")

REQUIRED_COLUMNS = [
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "adjustflag",
    "turn",
    "tradestatus",
    "pctChg",
    "isST",
    "is_suspended",
    "has_complete_ohlc",
    "is_price_missing",
]


# ---------------------------------------------------------------------------
# 1. Load and map security identities
# ---------------------------------------------------------------------------

def load_prices():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    prices = pd.read_parquet(INPUT_FILE)

    missing = set(REQUIRED_COLUMNS) - set(prices.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    prices["code"] = prices["code"].astype("string")
    return prices


def build_security_mapping(prices):
    codes = (
        prices[["code"]]
        .drop_duplicates()
        .sort_values("code")
        .reset_index(drop=True)
    )

    codes["security_id"] = codes["code"]
    codes["is_merged"] = False
    codes["note"] = ""

    old_mask = codes["code"] == OLD_CODE
    new_mask = codes["code"] == NEW_CODE

    if int(old_mask.sum()) != 1 or int(new_mask.sum()) != 1:
        raise ValueError(
            f"Expected exactly one row for {OLD_CODE} and {NEW_CODE}"
        )

    codes.loc[old_mask, "security_id"] = NEW_CODE
    codes.loc[old_mask, "is_merged"] = True
    codes.loc[old_mask, "note"] = (
        f"code changed to {NEW_CODE} on {SWITCH_DATE.date()}; "
        "pre-switch history retained under this security_id"
    )

    codes.loc[new_mask, "security_id"] = NEW_CODE
    codes.loc[new_mask, "is_merged"] = True
    codes.loc[new_mask, "note"] = (
        f"current code; history from {SWITCH_DATE.date()} used; "
        "pre-switch history is under the old code"
    )

    return codes


def select_merged_rows(prices, mapping):
    data = prices.merge(
        mapping[["code", "security_id", "is_merged"]],
        on="code",
        how="left",
        validate="many_to_one",
    )

    if data["security_id"].isna().any():
        raise ValueError("Some price rows have no security_id mapping")

    is_old = data["code"] == OLD_CODE
    is_new = data["code"] == NEW_CODE

    keep = (
        (~is_old & ~is_new)
        | (is_old & (data["date"] < SWITCH_DATE))
        | (is_new & (data["date"] >= SWITCH_DATE))
    )

    selected = data.loc[keep].copy()
    dropped = data.loc[~keep].copy()
    return selected, dropped


# ---------------------------------------------------------------------------
# 2. Build adjustment factor and returns
# ---------------------------------------------------------------------------

def build_adjusted(selected):
    data = selected.sort_values(["security_id", "date"]).copy()

    data["prev_close_calc"] = data.groupby("security_id")["close"].shift(1)

    # The adjustment factor is computed on every row with valid prices,
    # including suspended rows.  A suspended row can carry a price-level
    # adjustment (e.g. a dividend during a suspension); ignoring it would
    # create a false jump in the adjusted series.
    valid_factor = (
        data["preclose"].notna()
        & data["prev_close_calc"].notna()
        & (data["preclose"] > 0)
        & (data["prev_close_calc"] > 0)
    )

    data["daily_factor"] = 1.0
    data.loc[valid_factor, "daily_factor"] = (
        data.loc[valid_factor, "preclose"]
        / data.loc[valid_factor, "prev_close_calc"]
    )

    data["adj_factor"] = (
        data.groupby("security_id")["daily_factor"].cumprod()
    )

    data["adj_close"] = data["close"] / data["adj_factor"]
    data["ret"] = data["close"] / data["preclose"] - 1.0

    # Known data anomaly: a row flagged as suspended but carrying volume and a
    # close/preclose change.  The raw flag is retained; the row is marked for
    # audit and excluded from the tradable factor cross-section (see README).
    data["is_suspended_anomaly"] = (
        (data["tradestatus"] == 0)
        & (data["volume"].fillna(0) > 0)
        & data["close"].notna()
        & data["preclose"].notna()
        & ((data["close"] - data["preclose"]).abs() > 1e-8)
    )

    data["ret_from_adj_close"] = (
        data.groupby("security_id")["adj_close"].pct_change()
    )

    data = data.sort_values(["date", "security_id"]).reset_index(drop=True)
    return data


# ---------------------------------------------------------------------------
# 3. Validation
# ---------------------------------------------------------------------------

def validate_adjusted(adjusted, dropped, prices):
    checks = []

    def add(check, value, status="info"):
        checks.append({"check": check, "value": value, "status": status})

    duplicate_count = int(
        adjusted.duplicated(["security_id", "date"]).sum()
    )
    add(
        "duplicate_security_date",
        duplicate_count,
        "pass" if duplicate_count == 0 else "fail",
    )

    add("input_rows", len(prices))
    add("input_codes", int(prices["code"].nunique()))
    add("output_rows", len(adjusted))
    add("output_security_ids", int(adjusted["security_id"].nunique()))
    add("output_codes", int(adjusted["code"].nunique()))
    add("dropped_rows", len(dropped))
    add(
        "dropped_old_switch_placeholder",
        int(
            (
                (dropped["code"] == OLD_CODE)
                & (dropped["date"] == SWITCH_DATE)
            ).sum()
        ),
    )
    add(
        "dropped_new_pre_switch_backfill",
        int(
            (
                (dropped["code"] == NEW_CODE)
                & (dropped["date"] < SWITCH_DATE)
            ).sum()
        ),
    )

    add("start_date", str(adjusted["date"].min().date()))
    add("end_date", str(adjusted["date"].max().date()))

    merged = adjusted[adjusted["security_id"] == NEW_CODE]
    add("merged_rows", len(merged))
    add("merged_dates", int(merged["date"].nunique()))
    add(
        "merged_first_date",
        str(merged["date"].min().date()) if len(merged) else None,
    )
    add(
        "merged_last_date",
        str(merged["date"].max().date()) if len(merged) else None,
    )

    old_code = adjusted[adjusted["code"] == OLD_CODE]
    new_code = adjusted[adjusted["code"] == NEW_CODE]
    add(
        "old_code_last_date",
        str(old_code["date"].max().date()) if len(old_code) else None,
    )
    add(
        "new_code_first_date",
        str(new_code["date"].min().date()) if len(new_code) else None,
    )

    switch = adjusted[
        (adjusted["security_id"] == NEW_CODE)
        & (adjusted["date"] == SWITCH_DATE)
    ]

    if len(switch) != 1:
        add("switch_day_rows", len(switch), "fail")
    else:
        row = switch.iloc[0]
        add("switch_day_code", str(row["code"]))
        add("switch_day_close", float(row["close"]))
        add("switch_day_preclose", float(row["preclose"]))
        add("switch_day_ret", float(row["ret"]))
        add("switch_day_adj_factor", float(row["adj_factor"]))
        add("switch_day_adj_close", float(row["adj_close"]))
        expected_ret = 68.01 / 72.18 - 1.0
        add(
            "switch_day_ret_expected",
            round(expected_ret, 8),
            "pass" if abs(float(row["ret"]) - expected_ret) < 1e-10 else "fail",
        )

    both = adjusted["ret"].notna() & adjusted["pctChg"].notna()
    pct_diff = (
        adjusted.loc[both, "ret"] * 100
        - adjusted.loc[both, "pctChg"]
    ).abs()
    add(
        "pctchg_mismatch_rows_gt_0.02pct",
        int((pct_diff > 0.02).sum()),
        "expected" if int((pct_diff > 0.02).sum()) == 3 else "fail",
    )
    add("pctchg_mismatch_max_abs_pct", float(pct_diff.max()))

    both_adj = adjusted["ret"].notna() & adjusted["ret_from_adj_close"].notna()
    ret_adj_diff = (
        adjusted.loc[both_adj, "ret"]
        - adjusted.loc[both_adj, "ret_from_adj_close"]
    ).abs()
    max_ret_adj = float(ret_adj_diff.max()) if len(ret_adj_diff) else np.nan
    add(
        "ret_vs_adj_close_max_abs",
        max_ret_adj,
        "pass" if max_ret_adj < 1e-10 else "fail",
    )

    price_missing = int(adjusted["is_price_missing"].sum())
    add(
        "price_missing_rows",
        price_missing,
        "pass" if price_missing == 0 else "fail",
    )

    nonpositive = int(
        ((adjusted["close"] > 0) & (adjusted["adj_close"] <= 0)).sum()
    )
    add(
        "adj_close_nonpositive",
        nonpositive,
        "pass" if nonpositive == 0 else "fail",
    )

    adjustment_days = int(
        ((adjusted["daily_factor"] - 1.0).abs() > 1e-8).sum()
    )
    adjustment_days_gt_1pct = int(
        ((adjusted["daily_factor"] - 1.0).abs() > 0.01).sum()
    )
    add("adjustment_days", adjustment_days)
    add("adjustment_days_gt_1pct", adjustment_days_gt_1pct)

    suspended = adjusted[adjusted["tradestatus"] == 0]
    suspended_both = suspended[
        suspended["preclose"].notna()
        & suspended["prev_close_calc"].notna()
    ]
    suspended_adjustment = int(
        (
            (suspended_both["preclose"] - suspended_both["prev_close_calc"])
            .abs()
            > 1e-8
        ).sum()
    )
    add(
        "suspended_rows_with_price_level_adjustment",
        suspended_adjustment,
    )

    suspended_nonzero_ret = suspended[
        suspended["ret"].notna()
        & (suspended["ret"].abs() > 1e-12)
    ]
    add(
        "suspended_rows_with_nonzero_ret",
        len(suspended_nonzero_ret),
        "expected" if len(suspended_nonzero_ret) == 1 else "fail",
    )
    if len(suspended_nonzero_ret):
        row = suspended_nonzero_ret.iloc[0]
        add(
            "suspended_nonzero_ret_example",
            f"{row['code']} {row['date'].date()} ret={row['ret']:.8f}",
        )

    suspended_anomaly = adjusted[adjusted["is_suspended_anomaly"]]
    add(
        "suspended_anomaly_rows",
        len(suspended_anomaly),
        "expected" if len(suspended_anomaly) == 1 else "fail",
    )
    if len(suspended_anomaly):
        row = suspended_anomaly.iloc[0]
        add(
            "suspended_anomaly_example",
            (
                f"{row['code']} {row['date'].date()} "
                f"volume={row['volume']:.0f} close={row['close']} "
                f"preclose={row['preclose']} ret={row['ret']:.8f}"
            ),
        )

    add("suspended_rows", int(adjusted["is_suspended"].sum()))
    add("ret_nan_rows", int(adjusted["ret"].isna().sum()))

    return pd.DataFrame(checks)


def build_anomalies(adjusted):
    columns = [
        "date",
        "security_id",
        "code",
        "close",
        "preclose",
        "volume",
        "turn",
        "pctChg",
        "ret",
        "anomaly_type",
        "handling_rule",
    ]

    anomalies = adjusted[adjusted["is_suspended_anomaly"]].copy()

    if anomalies.empty:
        return pd.DataFrame(columns=columns)

    anomalies = anomalies[
        [
            "date",
            "security_id",
            "code",
            "close",
            "preclose",
            "volume",
            "turn",
            "pctChg",
            "ret",
        ]
    ].copy()
    anomalies["anomaly_type"] = "suspended_with_trading"
    anomalies["handling_rule"] = (
        "retained in return series; excluded from is_tradable and factor "
        "cross-section; raw tradestatus not overridden"
    )
    anomalies = anomalies.sort_values(["date", "security_id"]).reset_index(
        drop=True
    )
    return anomalies[columns]


def build_summary(adjusted, dropped, mapping, validation):
    checks = validation.set_index("check")["value"]

    metrics = [
        {"metric": "input_rows", "value": int(len(adjusted) + len(dropped))},
        {"metric": "input_codes", "value": int(mapping.shape[0])},
        {"metric": "output_rows", "value": len(adjusted)},
        {
            "metric": "output_security_ids",
            "value": int(adjusted["security_id"].nunique()),
        },
        {"metric": "output_codes", "value": int(adjusted["code"].nunique())},
        {"metric": "dropped_rows", "value": len(dropped)},
        {
            "metric": "dropped_old_switch_placeholder",
            "value": int(checks["dropped_old_switch_placeholder"]),
        },
        {
            "metric": "dropped_new_pre_switch_backfill",
            "value": int(checks["dropped_new_pre_switch_backfill"]),
        },
        {"metric": "merged_security_id", "value": NEW_CODE},
        {"metric": "merged_rows", "value": int(checks["merged_rows"])},
        {"metric": "switch_date", "value": str(SWITCH_DATE.date())},
        {"metric": "switch_day_ret", "value": float(checks["switch_day_ret"])},
        {
            "metric": "adjustment_days",
            "value": int(checks["adjustment_days"]),
        },
        {
            "metric": "adjustment_days_gt_1pct",
            "value": int(checks["adjustment_days_gt_1pct"]),
        },
        {
            "metric": "pctchg_mismatch_rows",
            "value": int(checks["pctchg_mismatch_rows_gt_0.02pct"]),
        },
        {
            "metric": "suspended_rows_with_price_level_adjustment",
            "value": int(checks["suspended_rows_with_price_level_adjustment"]),
        },
        {
            "metric": "suspended_rows_with_nonzero_ret",
            "value": int(checks["suspended_rows_with_nonzero_ret"]),
        },
        {
            "metric": "suspended_anomaly_rows",
            "value": int(checks["suspended_anomaly_rows"]),
        },
        {
            "metric": "price_missing_rows",
            "value": int(checks["price_missing_rows"]),
        },
        {
            "metric": "suspended_rows",
            "value": int(checks["suspended_rows"]),
        },
        {
            "metric": "start_date",
            "value": str(adjusted["date"].min().date()),
        },
        {
            "metric": "end_date",
            "value": str(adjusted["date"].max().date()),
        },
    ]

    return pd.DataFrame(metrics)


# ---------------------------------------------------------------------------
# 4. Output
# ---------------------------------------------------------------------------

def write_outputs(adjusted, mapping, summary, validation, anomalies):
    output_columns = [
        "date",
        "security_id",
        "code",
        "open",
        "high",
        "low",
        "close",
        "preclose",
        "volume",
        "amount",
        "adjustflag",
        "turn",
        "tradestatus",
        "pctChg",
        "isST",
        "is_suspended",
        "has_complete_ohlc",
        "is_price_missing",
        "is_suspended_anomaly",
        "is_merged",
        "prev_close_calc",
        "daily_factor",
        "adj_factor",
        "adj_close",
        "ret",
    ]

    missing = set(output_columns) - set(adjusted.columns)
    if missing:
        raise ValueError(f"Missing output columns: {sorted(missing)}")

    out = adjusted[output_columns].copy()

    out.to_parquet(
        ADJUSTED_FILE,
        index=False,
        engine="pyarrow",
        compression="zstd",
    )

    mapping.to_csv(
        MAPPING_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    validation.to_csv(
        VALIDATION_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    anomalies.to_csv(
        ANOMALY_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("构建中证500复权价格与收益序列")
    print("=" * 60)

    print("\n正在读取标准化行情...")
    prices = load_prices()
    print(f"原始记录：{len(prices):,}；股票代码：{prices['code'].nunique():,}")

    print("\n正在建立 security_id 映射...")
    mapping = build_security_mapping(prices)
    print(f"映射记录：{len(mapping):,}；security_id：{mapping['security_id'].nunique():,}")

    print("\n正在合并 300114/302132 并筛选行...")
    selected, dropped = select_merged_rows(prices, mapping)
    print(f"保留记录：{len(selected):,}；剔除记录：{len(dropped):,}")

    print("\n正在计算复权因子与收益...")
    adjusted = build_adjusted(selected)

    print("\n正在校验...")
    validation = validate_adjusted(adjusted, dropped, prices)
    summary = build_summary(adjusted, dropped, mapping, validation)
    anomalies = build_anomalies(adjusted)

    failures = validation[validation["status"] == "fail"]
    if len(failures):
        print("\n校验失败：")
        print(failures.to_string(index=False))
        raise ValueError("Adjusted price validation failed")

    print("\n正在保存结果...")
    write_outputs(adjusted, mapping, summary, validation, anomalies)

    print("\n" + "=" * 60)
    print("复权价格与收益序列构建完成")
    print("=" * 60)

    print(f"输出记录：{len(adjusted):,}")
    print(f"security_id：{adjusted['security_id'].nunique():,}")
    print(f"代码：{adjusted['code'].nunique():,}")
    print(f"日期范围：{adjusted['date'].min().date()} 至 {adjusted['date'].max().date()}")
    print(f"合并实体：{NEW_CODE}；行数：{int((adjusted['security_id'] == NEW_CODE).sum()):,}")
    print(f"切换日收益：{float(validation.loc[validation['check'] == 'switch_day_ret', 'value'].iloc[0]):.8f}")
    print(f"复权调整日：{int(validation.loc[validation['check'] == 'adjustment_days', 'value'].iloc[0]):,}")
    print(f"pctChg 不一致行：{int(validation.loc[validation['check'] == 'pctchg_mismatch_rows_gt_0.02pct', 'value'].iloc[0])}")
    print(f"停牌期价格水平调整行：{int(validation.loc[validation['check'] == 'suspended_rows_with_price_level_adjustment', 'value'].iloc[0])}")
    print(f"停牌异常标记行：{len(anomalies)}")

    print("\n校验明细：")
    print(validation.to_string(index=False))

    print("\n输出文件：")
    print(ADJUSTED_FILE)
    print(MAPPING_FILE)
    print(SUMMARY_FILE)
    print(VALIDATION_FILE)
    print(ANOMALY_FILE)

    print("\n数据前5行：")
    print(adjusted.head().to_string(index=False))


if __name__ == "__main__":
    main()
