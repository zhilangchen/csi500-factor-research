
from pathlib import Path

import baostock as bs
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "constituents" / "zz500"

START_YEAR = 2015
END_YEAR = 2025

INDEX_CODE = "000905"


def generate_monthly_query_dates():
    """Generate the first calendar day of each month."""
    dates = pd.date_range(
        start=f"{START_YEAR}-01-01",
        end=f"{END_YEAR}-12-01",
        freq="MS",
    )

    return dates.strftime("%Y-%m-%d").tolist()


def fetch_constituents(query_date):
    """Fetch one historical CSI 500 constituent snapshot."""
    result = bs.query_zz500_stocks(date=query_date)

    if result.error_code != "0":
        raise RuntimeError(
            f"Query failed for {query_date}: {result.error_msg}"
        )

    rows = []

    while result.next():
        rows.append(result.get_row_data())

    return pd.DataFrame(rows, columns=result.fields)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    login_result = bs.login()

    if login_result.error_code != "0":
        raise RuntimeError(
            f"BaoStock login failed: {login_result.error_msg}"
        )

    print("BaoStock login successful.")

    snapshots = []
    monthly_summary = []

    try:
        query_dates = generate_monthly_query_dates()

        for query_date in query_dates:
            print(f"Querying: {query_date}")

            df = fetch_constituents(query_date)

            if df.empty:
                print("WARNING: Empty result.")
                monthly_summary.append({
                    "query_date": query_date,
                    "update_date": None,
                    "stock_count": 0,
                    "duplicate_count": 0,
                    "status": "empty",
                })
                continue

            df["query_date"] = query_date
            df["index_code"] = INDEX_CODE

            duplicate_count = int(df["code"].duplicated().sum())

            update_dates = df["updateDate"].dropna().unique()

            if len(update_dates) != 1:
                update_date = None
                status = "inconsistent_update_date"
            else:
                update_date = update_dates[0]
                status = "ok"

            if len(df) != 500:
                status = "unexpected_stock_count"

            if duplicate_count > 0:
                status = "duplicate_codes"

            snapshots.append(df)

            monthly_summary.append({
                "query_date": query_date,
                "update_date": update_date,
                "stock_count": len(df),
                "duplicate_count": duplicate_count,
                "status": status,
            })

            print(
                f"  Update date: {update_date}, "
                f"Stocks: {len(df)}, "
                f"Duplicates: {duplicate_count}, "
                f"Status: {status}"
            )

    finally:
        bs.logout()
        print("BaoStock logged out.")

    if not snapshots:
        raise RuntimeError("No constituent data was downloaded.")

    all_snapshots = pd.concat(
        snapshots,
        ignore_index=True,
    )

    summary = pd.DataFrame(monthly_summary)

    all_snapshots.to_parquet(
        OUTPUT_DIR / "zz500_monthly_snapshots.parquet",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "zz500_download_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nDownload completed.")
    print(f"Total snapshot records: {len(all_snapshots)}")
    print(f"Number of query dates: {len(summary)}")

    print("\nStatus summary:")
    print(summary["status"].value_counts(dropna=False))

    print("\nFiles saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
