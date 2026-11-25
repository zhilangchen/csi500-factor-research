
from pathlib import Path

import pandas as pd


# ============================================================
# 1. Paths and configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "data/raw/constituents/zz500/zz500_monthly_snapshots.parquet"
)

OUTPUT_DIR = PROJECT_ROOT / "data/raw/constituents/zz500"

OUTPUT_PARQUET = OUTPUT_DIR / "zz500_constituent_intervals.parquet"
OUTPUT_CSV = OUTPUT_DIR / "zz500_constituent_intervals.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "zz500_interval_summary.csv"

EXPECTED_STOCK_COUNT = 500


# ============================================================
# 2. Load and validate monthly snapshots
# ============================================================

def load_snapshots():
    data = pd.read_parquet(INPUT_PATH)

    required_columns = {
        "query_date",
        "updateDate",
        "code",
        "code_name",
    }

    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    data["query_date"] = pd.to_datetime(data["query_date"])
    data["updateDate"] = pd.to_datetime(data["updateDate"])

    # Each monthly snapshot must contain 500 unique stocks.
    counts = data.groupby("query_date")["code"].nunique()

    abnormal = counts[counts != EXPECTED_STOCK_COUNT]

    if not abnormal.empty:
        raise ValueError(
            "Abnormal constituent counts:\n"
            f"{abnormal}"
        )

    # Each snapshot must have only one update date.
    update_counts = data.groupby("query_date")["updateDate"].nunique()

    if (update_counts != 1).any():
        raise ValueError("Some snapshots contain multiple update dates.")

    # Duplicate stock codes within a snapshot are not allowed.
    duplicates = data.duplicated(
        subset=["query_date", "code"]
    )

    if duplicates.any():
        raise ValueError("Duplicate stock codes found in snapshots.")

    # Sort snapshots chronologically.
    data = data.sort_values(
        ["query_date", "code"]
    ).reset_index(drop=True)

    return data


# ============================================================
# 3. Build constituent membership intervals
# ============================================================

def build_intervals(data):
    snapshot_dates = sorted(data["query_date"].unique())

    if len(snapshot_dates) == 0:
        raise ValueError("No snapshots found.")

    # Build a dictionary:
    # query_date -> constituent codes
    snapshots = {}

    for query_date, group in data.groupby("query_date"):
        snapshots[query_date] = set(group["code"])

    # Use the actual snapshot update date, but never earlier
    # than the month being represented.
    membership_dates = {}

    for query_date in snapshot_dates:
        update_date = data.loc[
            data["query_date"] == query_date,
            "updateDate"
        ].iloc[0]

        membership_dates[query_date] = max(
            query_date,
            update_date
        )

    # Ensure membership dates are strictly increasing.
    ordered_membership_dates = [
        membership_dates[d] for d in snapshot_dates
    ]

    if ordered_membership_dates != sorted(
        ordered_membership_dates
    ):
        raise ValueError(
            "Membership dates are not chronological."
        )

    # Track currently active stocks.
    active = {}

    intervals = []

    first_date = membership_dates[snapshot_dates[0]]

    # Initialize the first snapshot.
    for code in snapshots[snapshot_dates[0]]:
        active[code] = {
            "start_date": first_date,
            "start_query_date": snapshot_dates[0],
            "start_update_date": data.loc[
                data["query_date"] == snapshot_dates[0],
                "updateDate"
            ].iloc[0],
        }

    # Process subsequent snapshots.
    for i in range(1, len(snapshot_dates)):
        previous_query_date = snapshot_dates[i - 1]
        current_query_date = snapshot_dates[i]

        current_date = membership_dates[current_query_date]

        previous_codes = snapshots[previous_query_date]
        current_codes = snapshots[current_query_date]

        removed_codes = previous_codes - current_codes
        added_codes = current_codes - previous_codes

        current_update_date = data.loc[
            data["query_date"] == current_query_date,
            "updateDate"
        ].iloc[0]

        # Close intervals for removed stocks.
        for code in removed_codes:
            start_info = active.pop(code)

            intervals.append({
                "code": code,
                "start_date": start_info["start_date"],
                "end_date": current_date,
                "start_query_date": start_info["start_query_date"],
                "end_query_date": current_query_date,
                "start_update_date": start_info["start_update_date"],
                "end_update_date": current_update_date,
            })

        # Open intervals for newly added stocks.
        for code in added_codes:
            active[code] = {
                "start_date": current_date,
                "start_query_date": current_query_date,
                "start_update_date": current_update_date,
            }

    # Close remaining intervals at the end of the research period.
    final_query_date = snapshot_dates[-1]
    final_end_date = (
        pd.Timestamp(final_query_date) + pd.offsets.MonthBegin(1)
    )

    for code, start_info in active.items():
        intervals.append({
            "code": code,
            "start_date": start_info["start_date"],
            "end_date": final_end_date,
            "start_query_date": start_info["start_query_date"],
            "end_query_date": pd.NaT,
            "start_update_date": start_info["start_update_date"],
            "end_update_date": pd.NaT,
        })

    result = pd.DataFrame(intervals)

    result = result.sort_values(
        ["code", "start_date"]
    ).reset_index(drop=True)

    return result, snapshots, membership_dates


# ============================================================
# 4. Validate generated intervals
# ============================================================

def validate_intervals(
    intervals,
    snapshots,
    membership_dates,
):
    if intervals.empty:
        raise ValueError("No intervals generated.")

    if (intervals["start_date"] >= intervals["end_date"]).any():
        raise ValueError("Invalid interval: start_date >= end_date.")

    # Check that intervals for the same stock do not overlap.
    for code, group in intervals.groupby("code"):
        group = group.sort_values("start_date")

        previous_end = group["end_date"].shift(1)

        overlap = (
            previous_end.notna()
            & (group["start_date"] < previous_end)
        )

        if overlap.any():
            raise ValueError(
                f"Overlapping intervals found for {code}."
            )

    # Reconstruct membership at every observed snapshot date.
    for query_date, codes in snapshots.items():
        check_date = membership_dates[query_date]

        active_codes = set(
            intervals.loc[
                (intervals["start_date"] <= check_date)
                & (check_date < intervals["end_date"]),
                "code"
            ]
        )

        if active_codes != codes:
            raise ValueError(
                f"Membership mismatch at {query_date.date()}."
            )

        if len(active_codes) != EXPECTED_STOCK_COUNT:
            raise ValueError(
                f"Expected 500 stocks at {query_date.date()}, "
                f"got {len(active_codes)}."
            )

    print("Interval validation passed.")


# ============================================================
# 5. Save results and summary
# ============================================================

def save_results(intervals, snapshots, membership_dates):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    intervals.to_parquet(
        OUTPUT_PARQUET,
        index=False
    )

    intervals.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    summary = pd.DataFrame([
        {
            "query_date": query_date,
            "membership_date": membership_dates[query_date],
            "stock_count": len(codes),
        }
        for query_date, codes in snapshots.items()
    ])

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nSaved files:")
    print(OUTPUT_PARQUET)
    print(OUTPUT_CSV)
    print(OUTPUT_SUMMARY)


# ============================================================
# 6. Main
# ============================================================

def main():
    print("Loading monthly snapshots...")
    data = load_snapshots()

    print(f"Loaded {data['query_date'].nunique()} monthly snapshots.")

    print("\nBuilding constituent intervals...")
    intervals, snapshots, membership_dates = build_intervals(data)

    print(f"Generated {len(intervals)} intervals.")
    print(f"Unique stocks: {intervals['code'].nunique()}")

    print("\nValidating intervals...")
    validate_intervals(
        intervals,
        snapshots,
        membership_dates,
    )

    save_results(
        intervals,
        snapshots,
        membership_dates,
    )

    print("\nInterval construction completed successfully.")


if __name__ == "__main__":
    main()
