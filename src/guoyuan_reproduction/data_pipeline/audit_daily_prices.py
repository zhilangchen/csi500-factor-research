
from pathlib import Path
import pandas as pd

# ============================================================
# 1. 路径和参数
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data/raw/prices/zz500_daily"
REPORT_DIR = PROJECT_ROOT / "reports/tables"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = pd.Timestamp("2015-01-01")
END_DATE = pd.Timestamp("2025-12-31")

REQUIRED_COLUMNS = [
    "date", "code", "open", "high", "low", "close",
    "preclose", "volume", "amount", "adjustflag",
    "turn", "tradestatus", "pctChg", "isST"
]

PRICE_COLUMNS = ["open", "high", "low", "close", "preclose"]

NUMERIC_COLUMNS = [
    "open", "high", "low", "close", "preclose",
    "volume", "amount", "adjustflag", "turn",
    "tradestatus", "pctChg", "isST"
]


# ============================================================
# 2. 单只股票审计
# ============================================================

def audit_one_file(file_path):

    result = {
        "file": file_path.name,
        "code": "",
        "rows": 0,
        "start_date": None,
        "end_date": None,
        "missing_columns": "",
        "duplicate_dates": 0,
        "out_of_range_dates": 0,
        "missing_values": 0,
        "missing_open": 0,
        "missing_high": 0,
        "missing_low": 0,
        "missing_close": 0,
        "missing_volume": 0,
        "missing_amount": 0,
        "invalid_tradestatus": 0,
        "nonpositive_prices": 0,
        "invalid_price_relationships": 0,
        "negative_volume": 0,
        "negative_amount": 0,
        "suspended_rows": 0,
        "normal_trading_rows": 0,
        "error": ""
    }

    issues = []

    try:
        df = pd.read_parquet(file_path)

        result["rows"] = len(df)

        if df.empty:
            result["error"] = "empty_file"
            return result, issues

        # 检查字段
        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        result["missing_columns"] = ",".join(missing_columns)

        if missing_columns:
            result["error"] = "missing_required_columns"
            return result, issues

        # 检查股票代码
        codes = df["code"].dropna().unique()

        if len(codes) == 1:
            result["code"] = codes[0]
        else:
            issues.append({
                "file": file_path.name,
                "issue": "invalid_code_count",
                "count": len(codes)
            })

        expected_code = (
            file_path.stem.replace("_", ".")
        )

        if len(codes) == 1 and codes[0] != expected_code:
            issues.append({
                "file": file_path.name,
                "issue": "filename_code_mismatch",
                "count": 1
            })

        # 日期转换
        df["date"] = pd.to_datetime(
            df["date"], errors="coerce"
        )

        valid_dates = df["date"].dropna()

        if not valid_dates.empty:
            result["start_date"] = valid_dates.min().date()
            result["end_date"] = valid_dates.max().date()

        result["out_of_range_dates"] = (
            (df["date"] < START_DATE)
            | (df["date"] > END_DATE)
        ).sum()

        if df["date"].isna().any():
            issues.append({
                "file": file_path.name,
                "issue": "invalid_date",
                "count": int(df["date"].isna().sum())
            })

        result["duplicate_dates"] = int(
            df["date"].duplicated().sum()
        )

        # 数值转换
        for col in NUMERIC_COLUMNS:
            df[col] = pd.to_numeric(
                df[col], errors="coerce"
            )

        # 缺失值统计
        result["missing_values"] = int(
            df[REQUIRED_COLUMNS].isna().sum().sum()
        )

        for col in [
            "open", "high", "low", "close",
            "volume", "amount"
        ]:
            result[f"missing_{col}"] = int(
                df[col].isna().sum()
            )

        # 交易状态检查
        valid_status = df["tradestatus"].isin([0, 1])

        result["invalid_tradestatus"] = int(
            (~valid_status).sum()
        )

        suspended = df["tradestatus"] == 0
        normal = df["tradestatus"] == 1

        result["suspended_rows"] = int(suspended.sum())
        result["normal_trading_rows"] = int(normal.sum())

        # 正常交易日的价格检查
        prices = df[PRICE_COLUMNS]

        nonpositive = (
            (prices <= 0).any(axis=1)
            & normal
        )

        result["nonpositive_prices"] = int(
            nonpositive.sum()
        )

        # 检查 OHLC 关系
        invalid_relationship = (
            (df["high"] < df["low"])
            | (df["high"] < df["open"])
            | (df["high"] < df["close"])
            | (df["low"] > df["open"])
            | (df["low"] > df["close"])
        ) & normal

        result["invalid_price_relationships"] = int(
            invalid_relationship.sum()
        )

        # 成交量和成交额不能为负数
        result["negative_volume"] = int(
            (df["volume"] < 0).sum()
        )

        result["negative_amount"] = int(
            (df["amount"] < 0).sum()
        )

        # 汇总异常
        checks = [
            ("duplicate_dates", result["duplicate_dates"]),
            ("out_of_range_dates", result["out_of_range_dates"]),
            ("invalid_tradestatus", result["invalid_tradestatus"]),
            ("nonpositive_prices", result["nonpositive_prices"]),
            ("invalid_price_relationships",
             result["invalid_price_relationships"]),
            ("negative_volume", result["negative_volume"]),
            ("negative_amount", result["negative_amount"]),
        ]

        for issue_name, count in checks:
            if count > 0:
                issues.append({
                    "file": file_path.name,
                    "issue": issue_name,
                    "count": count
                })

        if result["missing_values"] > 0:
            issues.append({
                "file": file_path.name,
                "issue": "missing_values",
                "count": result["missing_values"]
            })

    except Exception as exc:
        result["error"] = str(exc)

    return result, issues


# ============================================================
# 3. 批量审计
# ============================================================

def main():

    files = sorted(DATA_DIR.glob("*.parquet"))

    print("=" * 60)
    print("中证500日频行情数据质量审计")
    print("=" * 60)

    print(f"待检查文件：{len(files)}")
    print("开始逐只股票检查...\n")

    results = []
    all_issues = []

    for i, file_path in enumerate(files, start=1):

        result, issues = audit_one_file(file_path)

        results.append(result)
        all_issues.extend(issues)

        if i % 100 == 0 or i == len(files):
            print(f"检查进度：{i}/{len(files)}")

    audit_df = pd.DataFrame(results)
    issues_df = pd.DataFrame(
        all_issues,
        columns=["file", "issue", "count"]
    )

    # 保存逐只股票审计结果
    audit_file = REPORT_DIR / "daily_price_audit.csv"
    audit_df.to_csv(
        audit_file,
        index=False,
        encoding="utf-8-sig"
    )

    # 保存异常明细
    issues_file = REPORT_DIR / "daily_price_issues.csv"
    issues_df.to_csv(
        issues_file,
        index=False,
        encoding="utf-8-sig"
    )

    # ========================================================
    # 4. 输出汇总结果
    # ========================================================

    print("\n" + "=" * 60)
    print("审计结果汇总")
    print("=" * 60)

    print(f"检查股票数：{len(audit_df)}")
    print(f"行情总行数：{audit_df['rows'].sum():,}")

    print(
        f"读取失败或空文件："
        f"{(audit_df['error'] != '').sum()}"
    )

    print(
        f"存在重复日期的股票："
        f"{(audit_df['duplicate_dates'] > 0).sum()}"
    )

    print(
        f"存在缺失值的股票："
        f"{(audit_df['missing_values'] > 0).sum()}"
    )

    print(
        f"存在异常交易状态的股票："
        f"{(audit_df['invalid_tradestatus'] > 0).sum()}"
    )

    print(
        f"存在非正价格的股票："
        f"{(audit_df['nonpositive_prices'] > 0).sum()}"
    )

    print(
        f"存在 OHLC 关系异常的股票："
        f"{(audit_df['invalid_price_relationships'] > 0).sum()}"
    )

    print(
        f"存在负成交量的股票："
        f"{(audit_df['negative_volume'] > 0).sum()}"
    )

    print(
        f"存在负成交额的股票："
        f"{(audit_df['negative_amount'] > 0).sum()}"
    )

    print("\n各字段缺失值总数：")

    for col in [
        "open", "high", "low", "close",
        "volume", "amount"
    ]:
        print(
            f"{col:12s}: "
            f"{audit_df[f'missing_{col}'].sum():,}"
        )

    print("\n输出文件：")
    print(audit_file)
    print(issues_file)

    print("\n审计完成。")


if __name__ == "__main__":
    main()
