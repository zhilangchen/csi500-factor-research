
from pathlib import Path
import time

import baostock as bs
import pandas as pd


# ============================================================
# 1. 基本配置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INTERVAL_FILE = (
    PROJECT_ROOT
    / "data/raw/constituents/zz500/zz500_constituent_intervals.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "data/raw/prices/zz500_daily"
LOG_DIR = PROJECT_ROOT / "data/raw/logs"
MANIFEST_FILE = LOG_DIR / "zz500_daily_download_manifest.csv"

START_DATE = "2015-01-01"
END_DATE = "2025-12-31"

FIELDS = (
    "date,code,open,high,low,close,preclose,"
    "volume,amount,adjustflag,turn,tradestatus,pctChg,isST"
)

NUMERIC_COLUMNS = [
    "open", "high", "low", "close", "preclose",
    "volume", "amount", "adjustflag", "turn",
    "tradestatus", "pctChg", "isST"
]

MAX_RETRIES = 3
REQUEST_INTERVAL = 0.2


# ============================================================
# 2. 从历史成分股区间表提取股票全集
# ============================================================

def get_stock_codes():
    if not INTERVAL_FILE.exists():
        raise FileNotFoundError(
            f"找不到成分股区间文件：{INTERVAL_FILE}"
        )

    intervals = pd.read_parquet(INTERVAL_FILE)

    if "code" not in intervals.columns:
        raise ValueError("区间表中缺少 code 字段")

    codes = sorted(intervals["code"].dropna().unique().tolist())

    if not codes:
        raise ValueError("没有从区间表中读取到股票代码")

    return codes


# ============================================================
# 3. 下载单只股票的日频行情
# ============================================================

def download_one_stock(code):
    rs = bs.query_history_k_data_plus(
        code,
        FIELDS,
        start_date=START_DATE,
        end_date=END_DATE,
        frequency="d",
        adjustflag="3",
    )

    if rs.error_code != "0":
        raise RuntimeError(
            f"BaoStock 查询失败：{rs.error_code} - {rs.error_msg}"
        )

    rows = []

    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())

    df = pd.DataFrame(rows, columns=rs.fields)

    if not df.empty:
        # 转换数值字段，空字符串转换为 NaN
        for col in NUMERIC_COLUMNS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df["date"] = pd.to_datetime(df["date"])

        df = df.sort_values("date").reset_index(drop=True)

        # 基本数据检查
        if df["code"].nunique() != 1:
            raise ValueError(f"{code} 返回了异常的股票代码")

        if df["code"].iloc[0] != code:
            raise ValueError(f"请求代码与返回代码不一致：{code}")

        if df["date"].duplicated().any():
            raise ValueError(f"{code} 存在重复交易日期")

    return df


# ============================================================
# 4. 主程序：逐只下载、保存、断点跳过
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    stock_codes = get_stock_codes()

    print("=" * 60)
    print("中证500历史成分股日频行情下载")
    print(f"股票总数：{len(stock_codes)}")
    print(f"下载区间：{START_DATE} 至 {END_DATE}")
    print("复权方式：不复权")
    print(f"保存目录：{OUTPUT_DIR}")
    print("=" * 60)

    login_result = bs.login()

    if login_result.error_code != "0":
        raise RuntimeError(
            f"BaoStock 登录失败：{login_result.error_code} "
            f"- {login_result.error_msg}"
        )

    print("BaoStock 登录成功。\n")

    manifest = []
    success_count = 0
    skipped_count = 0
    empty_count = 0
    failed_count = 0

    try:
        for i, code in enumerate(stock_codes, start=1):

            filename = code.replace(".", "_") + ".parquet"
            output_file = OUTPUT_DIR / filename

            # 已有文件时先验证文件是否可以正常读取
            if output_file.exists():
                try:
                    existing_df = pd.read_parquet(output_file)

                    manifest.append({
                        "code": code,
                        "status": "skipped_existing",
                        "rows": len(existing_df),
                        "file": filename,
                        "message": ""
                    })

                    skipped_count += 1
                    print(
                        f"[{i}/{len(stock_codes)}] {code} "
                        f"已存在，跳过（{len(existing_df)} 行）"
                    )
                    continue

                except Exception as exc:
                    manifest.append({
                        "code": code,
                        "status": "failed_existing_file",
                        "rows": None,
                        "file": filename,
                        "message": str(exc)
                    })

                    failed_count += 1
                    print(
                        f"[{i}/{len(stock_codes)}] {code} "
                        f"已有文件无法读取，请检查：{exc}"
                    )
                    continue

            # 最多尝试 MAX_RETRIES 次
            df = None
            last_error = ""

            for attempt in range(1, MAX_RETRIES + 1):
                try:
                    df = download_one_stock(code)
                    break

                except Exception as exc:
                    last_error = str(exc)

                    print(
                        f"  第 {attempt}/{MAX_RETRIES} 次尝试失败："
                        f"{last_error}"
                    )

                    if attempt < MAX_RETRIES:
                        time.sleep(2)

            # 下载失败
            if df is None:
                manifest.append({
                    "code": code,
                    "status": "failed",
                    "rows": None,
                    "file": filename,
                    "message": last_error
                })

                failed_count += 1
                print(f"[{i}/{len(stock_codes)}] {code} 下载失败")
                continue

            # 先写临时文件，成功后再改为正式文件
            temp_file = output_file.with_suffix(".tmp.parquet")

            try:
                df.to_parquet(temp_file, index=False)
                temp_file.replace(output_file)

                if df.empty:
                    status = "no_data"
                    empty_count += 1
                else:
                    status = "success"
                    success_count += 1

                manifest.append({
                    "code": code,
                    "status": status,
                    "rows": len(df),
                    "file": filename,
                    "message": ""
                })

                print(
                    f"[{i}/{len(stock_codes)}] {code} "
                    f"完成：{len(df)} 行，状态={status}"
                )

            except Exception as exc:
                if temp_file.exists():
                    temp_file.unlink()

                manifest.append({
                    "code": code,
                    "status": "failed_to_save",
                    "rows": None,
                    "file": filename,
                    "message": str(exc)
                })

                failed_count += 1
                print(f"[{i}/{len(stock_codes)}] {code} 保存失败：{exc}")

            # 每完成一只股票就更新一次下载清单
            pd.DataFrame(manifest).to_csv(
                MANIFEST_FILE,
                index=False,
                encoding="utf-8-sig"
            )

            time.sleep(REQUEST_INTERVAL)

    finally:
        bs.logout()
        print("\nBaoStock 已登出。")

    print("\n" + "=" * 60)
    print("下载任务结束")
    print(f"本次成功：{success_count}")
    print(f"已有文件跳过：{skipped_count}")
    print(f"无数据：{empty_count}")
    print(f"失败：{failed_count}")
    print(f"下载清单：{MANIFEST_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
