"""Build the daily research panel for historical CSI 500 constituents.

The panel keeps only price rows whose date falls inside the stock's
left-closed, right-open membership interval ``[start_date, end_date)``.

The corrected interval file already includes delisting, security-code-change
and snapshot-lag corrections.  This script validates those corrections at the
daily level before writing the panel.
"""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

PRICE_FILE = (
    PROJECT_ROOT
    / "data/processed/prices/zz500_daily_all_history.parquet"
)

INTERVAL_FILE = (
    PROJECT_ROOT
    / "data/processed/constituents/zz500/"
    "zz500_constituent_intervals_corrected.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "data/processed/prices"
REPORT_DIR = PROJECT_ROOT / "reports/tables"

PANEL_FILE = OUTPUT_DIR / "zz500_constituent_daily_panel.parquet"
SUMMARY_FILE = REPORT_DIR / "zz500_constituent_panel_summary.csv"
DAILY_COUNTS_FILE = REPORT_DIR / "panel_daily_counts.csv"

OLD_CODE = "sz.300114"
NEW_CODE = "sz.302132"
CODE_SWITCH_DATE = pd.Timestamp("2025-02-17")

# Successor securities whose first trading day preceded the next monthly
# snapshot.  The interval correction moves their start_date to these dates.
SUCCESSOR_ENTRY_DATES = {
    "sh.601598": pd.Timestamp("2019-01-18"),
    "sh.601868": pd.Timestamp("2021-09-28"),
}

# Dates on which the index genuinely had 499 constituents: a constituent was
# delisted and no CSI 500 successor was available before the next rebalance.
# Successor listings corrected in the interval file are NOT in this list.
EXPECTED_499_RANGES = [
    ("2017-01-18", "2017-01-26"),
    ("2018-12-28", "2018-12-28"),
    ("2019-01-02", "2019-01-17"),
    ("2019-06-21", "2019-06-28"),
    ("2021-09-13", "2021-09-27"),
]


# ---------------------------------------------------------------------------
# 1. Load and validate inputs
# ---------------------------------------------------------------------------

def load_prices():
    prices = pd.read_parquet(PRICE_FILE)
    prices["date"] = pd.to_datetime(prices["date"])
    return prices


def load_intervals():
    intervals = pd.read_parquet(INTERVAL_FILE)
    intervals["start_date"] = pd.to_datetime(intervals["start_date"])
    intervals["end_date"] = pd.to_datetime(intervals["end_date"])
    return intervals


def build_interval_map(intervals):
    if intervals[["code", "start_date", "end_date"]].isna().any().any():
        raise ValueError("成分股区间存在缺失值")

    if not (intervals["start_date"] < intervals["end_date"]).all():
        raise ValueError("发现起止日期不合法的成分股区间")

    interval_map = {}

    for code, group in intervals.groupby("code", sort=False):
        group = group.sort_values("start_date")
        starts = group["start_date"].to_numpy(dtype="datetime64[ns]")
        ends = group["end_date"].to_numpy(dtype="datetime64[ns]")

        if len(group) > 1 and (ends[:-1] > starts[1:]).any():
            raise ValueError(f"{code} 存在重叠的成分股区间")

        interval_map[str(code)] = (starts, ends)

    return interval_map


# ---------------------------------------------------------------------------
# 2. Match prices to membership intervals
# ---------------------------------------------------------------------------

def build_panel(prices, interval_map):
    matched_data = []
    total_rows = len(prices)
    total_codes = int(prices["code"].nunique())

    for i, (code, stock_data) in enumerate(
        prices.groupby("code", sort=False),
        start=1,
    ):
        interval = interval_map.get(str(code))

        # Stocks without a membership interval are outside the research
        # universe and are intentionally dropped.
        if interval is None:
            continue

        starts, ends = interval
        dates = stock_data["date"].to_numpy(dtype="datetime64[ns]")

        # Latest interval start on or before each price date.
        positions = np.searchsorted(starts, dates, side="right") - 1
        valid = positions >= 0

        valid_positions = np.flatnonzero(valid)
        valid[valid_positions] = (
            dates[valid_positions] < ends[positions[valid_positions]]
        )

        if valid.any():
            piece = stock_data.loc[valid].copy()
            selected_positions = positions[valid]
            piece["membership_start_date"] = starts[selected_positions]
            piece["membership_end_date"] = ends[selected_positions]
            matched_data.append(piece)

        if i % 100 == 0 or i == total_codes:
            print(f"处理进度：{i}/{total_codes}")

    if not matched_data:
        raise ValueError("没有匹配到任何成分股行情记录")

    panel = pd.concat(matched_data, ignore_index=True)
    panel = panel.sort_values(["date", "code"]).reset_index(drop=True)
    return panel, total_rows


def validate_panel(panel):
    duplicate_count = int(panel.duplicated(["code", "date"]).sum())

    if duplicate_count > 0:
        raise ValueError(
            f"筛选结果存在 {duplicate_count} 条重复股票-日期记录"
        )

    if not (
        (panel["date"] >= panel["membership_start_date"])
        & (panel["date"] < panel["membership_end_date"])
    ).all():
        raise ValueError("发现不符合成分股有效区间的行情记录")

    old_panel = panel[panel["code"] == OLD_CODE]
    new_panel = panel[panel["code"] == NEW_CODE]

    if not old_panel.empty:
        if (old_panel["date"] >= CODE_SWITCH_DATE).any():
            raise ValueError("旧代码在切换日及之后仍出现在研究面板")

    if new_panel[new_panel["date"] == CODE_SWITCH_DATE].empty:
        raise ValueError("新代码未能从切换日纳入研究面板")

    if new_panel["date"].min() != CODE_SWITCH_DATE:
        raise ValueError("新代码在切换日前被错误纳入研究面板")

    for code, expected in SUCCESSOR_ENTRY_DATES.items():
        subset = panel[panel["code"] == code]
        if subset.empty:
            raise ValueError(f"{code} 未纳入研究面板")
        actual = subset["date"].min()
        if actual != expected:
            raise ValueError(
                f"{code} 首次纳入日期应为 {expected.date()}，"
                f"实际 {actual.date()}"
            )

    return duplicate_count


# ---------------------------------------------------------------------------
# 3. Validate daily constituent counts
# ---------------------------------------------------------------------------

def build_expected_499_dates(panel):
    expected = set()

    for start, end in EXPECTED_499_RANGES:
        mask = panel["date"].between(
            pd.Timestamp(start),
            pd.Timestamp(end),
        )
        values = pd.to_datetime(panel.loc[mask, "date"].unique())
        expected.update(values)

    return expected


def validate_daily_counts(daily_counts, expected_499):
    unexpected = []

    for date, count in daily_counts.items():
        if count == 500:
            if date in expected_499:
                unexpected.append((date, count, "expected_499_but_500"))
        elif count == 499:
            if date not in expected_499:
                unexpected.append((date, count, "unexpected_499"))
        else:
            unexpected.append((date, count, "not_500_or_499"))

    if unexpected:
        preview = [
            (date.strftime("%Y-%m-%d"), count, reason)
            for date, count, reason in unexpected[:10]
        ]
        raise ValueError(f"每日成分数异常（前 10 条）：{preview}")


def build_daily_counts(daily_counts, expected_499):
    rows = []

    for date, count in daily_counts.sort_index().items():
        if count == 500:
            status = "ok_500"
        elif count == 499 and date in expected_499:
            status = "expected_499"
        else:
            status = "unexpected"

        rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "member_count": int(count),
            "status": status,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Summary and output
# ---------------------------------------------------------------------------

def build_summary(panel, total_rows, duplicate_count, daily_counts):
    return pd.DataFrame([
        {"metric": "stock_count", "value": int(panel["code"].nunique())},
        {"metric": "row_count", "value": len(panel)},
        {"metric": "excluded_rows", "value": int(total_rows - len(panel))},
        {"metric": "duplicate_code_date", "value": duplicate_count},
        {"metric": "start_date", "value": str(panel["date"].min().date())},
        {"metric": "end_date", "value": str(panel["date"].max().date())},
        {"metric": "trading_days", "value": int(panel["date"].nunique())},
        {"metric": "daily_stock_count_min", "value": int(daily_counts.min())},
        {
            "metric": "daily_stock_count_median",
            "value": float(daily_counts.median()),
        },
        {"metric": "daily_stock_count_max", "value": int(daily_counts.max())},
        {
            "metric": "daily_stock_count_500_days",
            "value": int((daily_counts == 500).sum()),
        },
        {
            "metric": "daily_stock_count_499_days",
            "value": int((daily_counts == 499).sum()),
        },
        {"metric": "suspended_rows", "value": int(panel["is_suspended"].sum())},
        {
            "metric": "price_missing_rows",
            "value": int(panel["is_price_missing"].sum()),
        },
    ])


def write_outputs(panel, summary, daily_counts_df):
    panel.to_parquet(
        PANEL_FILE,
        index=False,
        engine="pyarrow",
        compression="zstd",
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    daily_counts_df.to_csv(
        DAILY_COUNTS_FILE,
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
    print("构建中证500历史成分股日频研究数据集")
    print("=" * 60)

    print("\n正在读取行情数据...")
    prices = load_prices()

    print("正在读取修正后的成分股区间...")
    intervals = load_intervals()

    print(f"行情记录：{len(prices):,}")
    print(f"成分股区间：{len(intervals):,}")

    print("\n正在检查成分股区间...")
    interval_map = build_interval_map(intervals)
    print(f"检查通过：{len(interval_map):,} 只股票")

    print("\n正在匹配历史成分股区间...")
    panel, total_rows = build_panel(prices, interval_map)

    print("\n正在检查面板...")
    duplicate_count = validate_panel(panel)

    daily_counts = panel.groupby("date")["code"].nunique()
    expected_499 = build_expected_499_dates(panel)
    validate_daily_counts(daily_counts, expected_499)

    print(f"旧代码：{OLD_CODE}")
    old_panel = panel[panel["code"] == OLD_CODE]
    print(f"旧代码最后纳入日期：{old_panel['date'].max().date()}")
    print(f"新代码：{NEW_CODE}")
    new_panel = panel[panel["code"] == NEW_CODE]
    print(f"新代码首次纳入日期：{new_panel['date'].min().date()}")
    print("证券代码变更检查通过")

    print("\n替代股票进入日：")
    for code, expected in SUCCESSOR_ENTRY_DATES.items():
        actual = panel.loc[panel["code"] == code, "date"].min()
        print(f"{code}：{actual.date()}（预期 {expected.date()}）")

    print("\n每日成分数检查通过：")
    print(f"500 只：{int((daily_counts == 500).sum()):,} 天")
    print(
        f"499 只：{int((daily_counts == 499).sum()):,} 天"
        "（预期 499 日期集合）"
    )

    summary = build_summary(
        panel, total_rows, duplicate_count, daily_counts
    )
    daily_counts_df = build_daily_counts(daily_counts, expected_499)

    print("\n代码切换附近的每日股票数量：")
    print(daily_counts.loc["2025-02-14":"2025-02-28"].to_string())

    print("\n正在保存研究数据集...")
    write_outputs(panel, summary, daily_counts_df)

    print("\n" + "=" * 60)
    print("中证500历史成分股数据集构建完成")
    print("=" * 60)

    print(f"原始行情记录：{total_rows:,}")
    print(f"筛选后记录：{len(panel):,}")
    print(f"排除记录：{total_rows - len(panel):,}")
    print(f"股票数量：{panel['code'].nunique():,}")
    print(f"交易日期数量：{panel['date'].nunique():,}")
    print(f"最早日期：{panel['date'].min().date()}")
    print(f"最晚日期：{panel['date'].max().date()}")
    print(f"重复股票-日期记录：{duplicate_count}")
    print(f"停牌记录：{int(panel['is_suspended'].sum()):,}")
    print(f"价格缺失记录：{int(panel['is_price_missing'].sum()):,}")

    print("\n每日股票数量：")
    print(f"最少：{daily_counts.min()}")
    print(f"中位数：{daily_counts.median():.0f}")
    print(f"最多：{daily_counts.max()}")

    print("\n研究数据集：")
    print(PANEL_FILE)

    print("\n统计摘要：")
    print(SUMMARY_FILE)

    print("\n每日成分数：")
    print(DAILY_COUNTS_FILE)

    print("\n数据前5行：")
    print(panel.head().to_string(index=False))


if __name__ == "__main__":
    main()
