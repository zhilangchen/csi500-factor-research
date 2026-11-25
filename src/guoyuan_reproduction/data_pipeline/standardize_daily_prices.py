
from pathlib import Path
import pandas as pd

# ============================================================
# 1. 路径配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RAW_DIR = PROJECT_ROOT / "data/raw/prices/zz500_daily"
OUTPUT_DIR = PROJECT_ROOT / "data/processed/prices"
REPORT_DIR = PROJECT_ROOT / "reports/tables"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "zz500_daily_all_history.parquet"
SUMMARY_FILE = REPORT_DIR / "daily_price_cleaning_summary.csv"
STOCK_SUMMARY_FILE = REPORT_DIR / "daily_price_stock_summary.csv"

# ============================================================
# 2. 字段定义
# ============================================================

REQUIRED_COLUMNS = [
    "date", "code", "open", "high", "low", "close",
    "preclose", "volume", "amount", "adjustflag",
    "turn", "tradestatus", "pctChg", "isST"
]

FLOAT_COLUMNS = [
    "open", "high", "low", "close", "preclose",
    "volume", "amount", "turn", "pctChg"
]

INTEGER_COLUMNS = [
    "adjustflag", "tradestatus", "isST"
]

# 证券代码变更信息
OLD_CODE = "sz.300114"
NEW_CODE = "sz.302132"
CODE_SWITCH_DATE = pd.Timestamp("2025-02-17")

# ============================================================
# 3. 逐只读取并标准化
# ============================================================

files = sorted(RAW_DIR.glob("*.parquet"))

if not files:
    raise FileNotFoundError(f"没有找到原始行情文件：{RAW_DIR}")

print("=" * 60)
print("中证500历史行情标准化")
print("=" * 60)

print(f"待处理文件数：{len(files)}")

dataframes = []

for i, file in enumerate(files, start=1):

    df = pd.read_parquet(file)

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file.name} 缺少字段：{missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    # 日期和股票代码
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    df["code"] = df["code"].astype("string")

    # 数值字段
    for col in FLOAT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in INTEGER_COLUMNS:
        df[col] = pd.to_numeric(
            df[col], errors="raise"
        ).astype("int8")

    # 文件名与代码一致性检查
    expected_code = file.stem.replace("_", ".")
    actual_codes = df["code"].dropna().unique()

    if len(actual_codes) != 1 or actual_codes[0] != expected_code:
        raise ValueError(
            f"{file.name} 的文件名与股票代码不一致"
        )

    dataframes.append(df)

    if i % 100 == 0 or i == len(files):
        print(f"处理进度：{i}/{len(files)}")

# ============================================================
# 4. 合并数据
# ============================================================

print("\n正在合并数据...")

data = pd.concat(dataframes, ignore_index=True)

data = data.sort_values(
    ["code", "date"]
).reset_index(drop=True)

duplicate_count = int(
    data.duplicated(["code", "date"]).sum()
)

if duplicate_count > 0:
    raise ValueError(
        f"发现 {duplicate_count} 条重复股票-日期记录，暂不自动删除"
    )

# ============================================================
# 5. 添加研究辅助标记
# ============================================================

data["is_suspended"] = (
    data["tradestatus"] == 0
)

data["has_complete_ohlc"] = (
    data[["open", "high", "low", "close"]]
    .notna()
    .all(axis=1)
)

data["is_price_missing"] = (
    data[["open", "high", "low", "close", "preclose"]]
    .isna()
    .any(axis=1)
)

# ============================================================
# 6. 基本一致性检查
# ============================================================

if data["code"].nunique() != len(files):
    raise ValueError("合并后股票数量与原始文件数量不一致")

if data["date"].isna().any():
    raise ValueError("发现无法识别的交易日期")

if not data["date"].between(
    pd.Timestamp("2015-01-01"),
    pd.Timestamp("2025-12-31")
).all():
    raise ValueError("发现研究区间以外的行情记录")

# ============================================================
# 7. 证券代码变更专项检查
# ============================================================

for code in [OLD_CODE, NEW_CODE]:
    if code not in set(data["code"]):
        raise ValueError(f"标准化数据中缺少证券代码：{code}")

old_data = data[data["code"] == OLD_CODE]
new_data = data[data["code"] == NEW_CODE]

if old_data.empty or new_data.empty:
    raise ValueError("旧代码或新代码行情为空")

if old_data["date"].max() != CODE_SWITCH_DATE:
    raise ValueError(
        "旧代码最后记录日期与代码切换日期不一致，"
        "请检查原始行情"
    )

if new_data.loc[
    new_data["date"] == CODE_SWITCH_DATE
].empty:
    raise ValueError("新代码缺少代码切换日行情")

switch_row = new_data.loc[
    new_data["date"] == CODE_SWITCH_DATE
].iloc[0]

if switch_row["tradestatus"] != 1:
    raise ValueError("新代码切换日不是正常交易状态")

if pd.isna(switch_row["close"]):
    raise ValueError("新代码切换日收盘价缺失")

print("\n证券代码变更检查通过：")
print(f"旧代码：{OLD_CODE}")
print(f"旧代码最后记录：{old_data['date'].max().date()}")
print(f"新代码：{NEW_CODE}")
print(f"新代码切换日：{CODE_SWITCH_DATE.date()}")
print(f"新代码切换日收盘价：{switch_row['close']}")

# ============================================================
# 8. 保存标准化数据
# ============================================================

print("\n正在保存标准化数据...")

data.to_parquet(
    OUTPUT_FILE,
    index=False,
    engine="pyarrow",
    compression="zstd"
)

# ============================================================
# 9. 生成总体清洗摘要
# ============================================================

summary = pd.DataFrame([
    {"metric": "stock_count", "value": data["code"].nunique()},
    {"metric": "row_count", "value": len(data)},
    {"metric": "duplicate_code_date", "value": duplicate_count},
    {"metric": "normal_trading_rows",
     "value": int((data["tradestatus"] == 1).sum())},
    {"metric": "suspended_rows",
     "value": int((data["tradestatus"] == 0).sum())},
    {"metric": "price_missing_rows",
     "value": int(data["is_price_missing"].sum())},
    {"metric": "volume_missing_rows",
     "value": int(data["volume"].isna().sum())},
    {"metric": "amount_missing_rows",
     "value": int(data["amount"].isna().sum())},
    {"metric": "turn_missing_rows",
     "value": int(data["turn"].isna().sum())},
    {"metric": "pctChg_missing_rows",
     "value": int(data["pctChg"].isna().sum())},
    {"metric": "start_date",
     "value": str(data["date"].min().date())},
    {"metric": "end_date",
     "value": str(data["date"].max().date())},
])

summary.to_csv(
    SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 10. 生成逐股票统计
# ============================================================

stock_summary = (
    data.groupby("code")
    .agg(
        row_count=("date", "size"),
        start_date=("date", "min"),
        end_date=("date", "max"),
        suspended_rows=("is_suspended", "sum"),
        price_missing_rows=("is_price_missing", "sum"),
    )
    .reset_index()
)

stock_summary.to_csv(
    STOCK_SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 11. 输出结果
# ============================================================

print("\n" + "=" * 60)
print("标准化完成")
print("=" * 60)

print(f"股票数量：{data['code'].nunique():,}")
print(f"行情总行数：{len(data):,}")
print(f"最早日期：{data['date'].min().date()}")
print(f"最晚日期：{data['date'].max().date()}")
print(f"停牌记录：{data['is_suspended'].sum():,}")
print(f"价格缺失记录：{data['is_price_missing'].sum():,}")
print(f"重复记录：{duplicate_count}")

print("\n标准化数据：")
print(OUTPUT_FILE)

print("\n总体清洗摘要：")
print(SUMMARY_FILE)

print("\n逐股票统计：")
print(STOCK_SUMMARY_FILE)

print("\n旧代码与新代码统计：")
print(
    stock_summary[
        stock_summary["code"].isin([OLD_CODE, NEW_CODE])
    ].to_string(index=False)
)

print("\n标准化数据前5行：")
print(data.head().to_string(index=False))
