"""Apply documented corrections to the reconstructed CSI 500 membership intervals.

The raw intervals are produced from monthly BaoStock snapshots.  Monthly
snapshots cannot represent mid-month delistings, security-code changes, or the
exact first trading day of a successor security.  This script applies those
corrections explicitly and writes an auditable adjustment record.

Interval convention: left-closed, right-open ``[start_date, end_date)``.
"""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    PROJECT_ROOT
    / "data/raw/constituents/zz500/zz500_constituent_intervals.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "data/processed/constituents/zz500"
OUTPUT_FILE = OUTPUT_DIR / "zz500_constituent_intervals_corrected.parquet"
ADJUSTMENT_FILE = OUTPUT_DIR / "zz500_constituent_interval_adjustments.csv"


# ---------------------------------------------------------------------------
# 1. Adjustment definitions
# ---------------------------------------------------------------------------

# Exchange delisting announcements.  The end date is the first day on which the
# security is no longer a member (right-open interval).
DELISTING_ADJUSTMENTS = [
    {
        "adjustment_type": "delisting",
        "code": "sz.000748",
        "field": "end_date",
        "new_value": "2017-01-18",
        "predecessor_code": None,
        "reason": "长城信息因吸收合并终止上市",
        "source": "深交所公告，2017-01-18",
    },
    {
        "adjustment_type": "delisting",
        "code": "sh.600270",
        "field": "end_date",
        "new_value": "2018-12-28",
        "predecessor_code": None,
        "reason": "外运发展因吸收合并终止上市",
        "source": "上交所公告，2018-12-28",
    },
    {
        "adjustment_type": "delisting",
        "code": "sz.000418",
        "field": "end_date",
        "new_value": "2019-06-21",
        "predecessor_code": None,
        "reason": "小天鹅A因吸收合并终止上市",
        "source": "深交所公告，2019-06-21",
    },
    {
        "adjustment_type": "delisting",
        "code": "sh.600068",
        "field": "end_date",
        "new_value": "2021-09-13",
        "predecessor_code": None,
        "reason": "葛洲坝因吸收合并终止上市",
        "source": "上交所公告，2021-09-13",
    },
]

# Security-code change: sz.300114 -> sz.302132, effective 2025-02-17.
CODE_CHANGE_ADJUSTMENTS = [
    {
        "adjustment_type": "code_change",
        "code": "sz.300114",
        "field": "end_date",
        "new_value": "2025-02-17",
        "predecessor_code": None,
        "reason": "证券代码于 2025-02-17 切换为 sz.302132",
        "source": "证券代码切换；行情数据首个新代码交易日为 2025-02-17",
    },
    {
        "adjustment_type": "code_change",
        "code": "sz.302132",
        "field": "start_date",
        "new_value": "2025-02-17",
        "predecessor_code": "sz.300114",
        "reason": "新代码于 2025-02-17 启用，承接原成分股区间",
        "source": "证券代码切换；行情数据首个新代码交易日为 2025-02-17",
    },
]

# Monthly-snapshot granularity: the successor security is only captured by the
# next snapshot.  Use its first trading day instead of the next snapshot date.
SNAPSHOT_LAG_ADJUSTMENTS = [
    {
        "adjustment_type": "snapshot_lag",
        "code": "sh.601598",
        "field": "start_date",
        "new_value": "2019-01-18",
        "predecessor_code": "sh.600270",
        # sh.601598 re-entered the index in 2020; only the first interval is
        # affected by the snapshot-lag correction.
        "selector": {"start_date": "2019-02-01"},
        "reason": "月度快照粒度导致替代股票晚进入；按承继股票首个交易日纳入",
        "source": "行情数据：sh.601598 首个交易日为 2019-01-18",
    },
    {
        "adjustment_type": "snapshot_lag",
        "code": "sh.601868",
        "field": "start_date",
        "new_value": "2021-09-28",
        "predecessor_code": "sh.600068",
        "selector": {"start_date": "2021-10-04"},
        "reason": "月度快照粒度导致替代股票晚进入；按承继股票首个交易日纳入",
        "source": "行情数据：sh.601868 首个交易日为 2021-09-28",
    },
]

ADJUSTMENTS = (
    DELISTING_ADJUSTMENTS
    + CODE_CHANGE_ADJUSTMENTS
    + SNAPSHOT_LAG_ADJUSTMENTS
)

RECORD_COLUMNS = [
    "adjustment_type",
    "code",
    "field",
    "old_value",
    "new_value",
    "effective_date",
    "reason",
    "source",
]


# ---------------------------------------------------------------------------
# 2. Load and correct
# ---------------------------------------------------------------------------

def load_intervals():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    intervals = pd.read_parquet(INPUT_FILE)

    required_columns = {
        "code",
        "start_date",
        "end_date",
        "start_query_date",
        "end_query_date",
        "start_update_date",
        "end_update_date",
    }
    missing = required_columns - set(intervals.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    intervals = intervals.copy()
    intervals["start_date"] = pd.to_datetime(intervals["start_date"])
    intervals["end_date"] = pd.to_datetime(intervals["end_date"])
    return intervals


def _single_interval_mask(intervals, code, selector=None):
    mask = intervals["code"] == code

    if selector:
        for field, value in selector.items():
            mask &= intervals[field] == pd.Timestamp(value)

    count = int(mask.sum())
    if count != 1:
        detail = f"（code={code}, selector={selector}）" if selector else ""
        raise ValueError(
            f"{code} 的目标区间数量不是 1（实际 {count}）{detail}"
        )
    return mask


def apply_adjustment(intervals, adjustment):
    """Apply one adjustment and return its audit record."""
    code = adjustment["code"]
    field = adjustment["field"]
    new_value = pd.Timestamp(adjustment["new_value"])

    if field not in {"start_date", "end_date"}:
        raise ValueError(f"Unsupported field: {field}")

    mask = _single_interval_mask(
        intervals, code, adjustment.get("selector")
    )
    old_value = intervals.loc[mask, field].iloc[0]
    start = intervals.loc[mask, "start_date"].iloc[0]
    end = intervals.loc[mask, "end_date"].iloc[0]

    if field == "end_date":
        if new_value <= start:
            raise ValueError(
                f"{code}: new end_date {new_value.date()} <= "
                f"start_date {start.date()}"
            )
        if new_value > old_value:
            raise ValueError(
                f"{code}: new end_date {new_value.date()} is later than "
                f"old end_date {old_value.date()}"
            )
    else:
        if new_value >= end:
            raise ValueError(
                f"{code}: new start_date {new_value.date()} >= "
                f"end_date {end.date()}"
            )
        if new_value > old_value:
            raise ValueError(
                f"{code}: new start_date {new_value.date()} is later than "
                f"old start_date {old_value.date()}"
            )

        predecessor_code = adjustment.get("predecessor_code")
        if predecessor_code:
            predecessor_mask = _single_interval_mask(
                intervals, predecessor_code
            )
            predecessor_end = intervals.loc[
                predecessor_mask, "end_date"
            ].iloc[0]
            if new_value < predecessor_end:
                raise ValueError(
                    f"{code}: new start_date {new_value.date()} is earlier "
                    f"than predecessor {predecessor_code} end_date "
                    f"{predecessor_end.date()}"
                )

    intervals.loc[mask, field] = new_value

    return {
        "adjustment_type": adjustment["adjustment_type"],
        "code": code,
        "field": field,
        "old_value": old_value.date().isoformat(),
        "new_value": new_value.date().isoformat(),
        "effective_date": new_value.date().isoformat(),
        "reason": adjustment["reason"],
        "source": adjustment["source"],
    }


def validate_intervals(intervals):
    if intervals.empty:
        raise ValueError("No intervals generated")

    if not (intervals["start_date"] < intervals["end_date"]).all():
        raise ValueError("发现 start_date >= end_date 的区间")

    for code, group in intervals.groupby("code", sort=False):
        group = group.sort_values("start_date")
        starts = group["start_date"].to_numpy(dtype="datetime64[ns]")
        ends = group["end_date"].to_numpy(dtype="datetime64[ns]")
        if len(group) > 1 and (ends[:-1] > starts[1:]).any():
            raise ValueError(f"{code} 存在重叠区间")


# ---------------------------------------------------------------------------
# 3. Main
# ---------------------------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    intervals = load_intervals()
    input_rows = len(intervals)
    input_codes = int(intervals["code"].nunique())

    records = []
    for adjustment in ADJUSTMENTS:
        records.append(apply_adjustment(intervals, adjustment))

    intervals = intervals.sort_values(
        ["code", "start_date"]
    ).reset_index(drop=True)
    validate_intervals(intervals)

    if len(intervals) != input_rows:
        raise ValueError(
            f"区间行数发生变化：{input_rows} -> {len(intervals)}"
        )
    if int(intervals["code"].nunique()) != input_codes:
        raise ValueError("股票数量在修正过程中发生变化")

    intervals.to_parquet(
        OUTPUT_FILE,
        index=False,
        compression="zstd",
    )

    records_df = pd.DataFrame(records, columns=RECORD_COLUMNS)
    records_df.to_csv(
        ADJUSTMENT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("=" * 60)
    print("成分股区间修正完成")
    print("=" * 60)
    print(f"\n输入文件：{INPUT_FILE}")
    print(f"原始区间数：{input_rows:,}；股票数：{input_codes:,}")
    print(f"\n修正记录（{len(records_df)} 条）：")
    print(records_df.to_string(index=False))
    print(
        f"\n修正后区间数：{len(intervals):,}；"
        f"股票数：{intervals['code'].nunique():,}"
    )
    print(f"\n修正文件：{OUTPUT_FILE}")
    print(f"调整记录：{ADJUSTMENT_FILE}")


if __name__ == "__main__":
    main()
