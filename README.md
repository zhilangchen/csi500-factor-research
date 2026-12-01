# Guoyuan Reproduction — Quantitative Research

An independent quantitative research project focused on reconstructing a traditional equity factor research workflow using publicly available Chinese A-share market data.

The project is inspired by the multi-factor research workflow encountered during my internship with the Financial Engineering Group at Guoyuan Securities. All data processing and research implementation in this repository are independently developed using publicly available data.

## 1. Research Objectives

The primary objective is to build a reproducible daily-frequency quantitative research pipeline, covering:

1. Historical index constituent reconstruction
2. Market data collection and validation
3. Data cleaning and adjustment
4. Traditional factor construction
5. Factor evaluation using IC, Rank IC, ICIR and portfolio returns
6. Multi-factor modeling
7. Portfolio construction and backtesting
8. Out-of-sample evaluation and robustness analysis

The project prioritizes traditional quantitative research methods, including statistical analysis, factor research, portfolio construction and backtesting.

### Research Universe

| Item | Current plan |
|---|---|
| Primary universe | CSI 500 (000905) |
| Secondary universe | CSI 300 (000300), planned |
| Data frequency | Daily |
| Market | China A-share market |
| Historical data coverage | 2015–2025 |
| Data cutoff | 2025-12-31, fixed |
| Intended research period | 2016–2025 |
| Data provider | BaoStock |
| Main research direction | Traditional multi-factor quantitative research |

2015 data is retained as a warm-up period for calculating lagged returns, rolling statistics and other historical features. The intended main evaluation period is 2016–2025.

## 2. Development Environment

The project is developed on an Apple Silicon MacBook Pro.

| Component | Tool |
|---|---|
| Operating system | macOS |
| Architecture | Apple Silicon (ARM64) |
| Programming language | Python 3.12 |
| Python environment and dependency management | uv |
| IDE | Visual Studio Code |
| Version control | Git |
| Data provider | BaoStock |
| Data storage | Parquet / CSV |

### Environment Setup

Install the project dependencies:

```bash
uv sync
```

Run a Python script through the project environment:

```bash
uv run python path/to/script.py
```

The project uses `pyproject.toml` to define dependencies and `uv.lock` to record the resolved dependency versions.

The `.venv/` directory contains the local virtual environment and should not be committed to Git.

## 3. Data Sources and Methodology

### 3.1 Historical Index Constituents

Historical CSI 500 constituent snapshots are retrieved through BaoStock's constituent query interface.

Monthly snapshots are collected and stored with both:

- `query_date`: the date used to request the snapshot.
- `updateDate`: the effective update date reported by BaoStock.

The historical stock universe is reconstructed by combining these snapshots and identifying each stock's membership intervals.

Membership intervals use a left-closed, right-open convention:

```text
[start_date, end_date)
```

This means a stock is included on its start date but excluded on its end date.

Monthly snapshots are used to identify membership changes. The resulting dates are not automatically assumed to be exact official index adjustment dates. Documented corrections for delistings, security-code changes and successor first trading days are applied in `correct_constituent_intervals.py` and recorded in the adjustments CSV (see Section 6).

### 3.2 Daily Market Data

Daily market data is downloaded stock by stock through BaoStock.

The historical stock universe is constructed from all stocks appearing in the collected constituent snapshots. Daily market data is then downloaded for these stocks over 2015–2025. The download produced 1,294 per-stock files with no failures; the per-stock manifest is regenerated locally by the download script.

The downloaded fields include:

- Open, high, low and close prices
- Previous closing price
- Trading volume and trading amount
- Turnover rate
- Trading status
- Daily percentage change
- ST status
- Adjustment flag

Prices are downloaded unadjusted (`adjustflag=3`). `preclose` is the prior close adjusted for ex-rights events, so `close / preclose - 1` is the clean daily return on adjustment dates. Adjusted price and return construction is the next research stage.

Raw market data is retained separately from processed research data.

### 3.3 Data Cleaning Principles

The data pipeline follows several principles:

- Preserve raw downloaded data.
- Do not automatically fill missing prices or trading volume.
- Retain suspended trading observations and identify them explicitly.
- Distinguish suspension-related missing values from abnormal missing observations.
- Check duplicate records, price validity and OHLC consistency.
- Keep historical constituent membership separate from daily market data.
- Avoid treating suspended prices as executable market prices.
- Distinguish genuine index under-population from snapshot-lag successor entries. Correct the latter; retain the former.
- Keep one canonical current dataset and record every manual correction in an audit table.

The standardized dataset includes additional indicators:

- `is_suspended`
- `has_complete_ohlc`
- `is_price_missing`

### 3.4 Historical Constituent Panel

The standardized daily market data is matched against the reconstructed historical constituent intervals.

Only observations falling within the corresponding stock's membership interval are included in the research panel.

This approach avoids using a static present-day constituent universe for the entire historical period. The panel builder also validates that every trading day has 500 constituents, except for the documented dates on which the panel genuinely has 499 (see Section 6.4).

### 3.5 Adjusted Prices and Returns

The adjustment factor is derived from BaoStock's `preclose`, which is the previous close adjusted for ex-rights events:

```text
daily_factor_t = preclose_t / prev_close_{t-1}    (when both are positive)
daily_factor_t = 1                                 (otherwise)
adj_factor_t   = cumulative product of daily_factor within security_id
adj_close_t    = close_t / adj_factor_t
ret_t          = close_t / preclose_t - 1          (decimal return)
```

Key conventions:

- The factor is computed on every row with valid `preclose` and previous close, **including suspended rows**. A suspension can contain a price-level adjustment (277 such rows in this dataset); ignoring it would create a false jump in the adjusted series. On those suspended rows `close == preclose`, so `ret = 0`.
- `adj_close` preserves the daily returns implied by `ret`; the absolute price level depends on the starting point (the first observation has `adj_factor = 1`). Rescaling `adj_close` by a constant per security leaves all returns unchanged.
- `pctChg` is retained unchanged as an audit field. `ret` is recomputed from `close / preclose - 1` and is expressed as a decimal (0.01 = 1%). All return calculations use `ret`, not `pctChg`.
- Three known `pctChg` inconsistencies are retained as audit data: `sh.689009` on 2020-10-29 and 2020-11-02, and `sz.001965` on 2017-12-25.
- `sz.300114` and `sz.302132` are mapped to one `security_id` (`sz.302132`). Rows before 2025-02-17 use the old code; rows from 2025-02-17 use the new code. The old code's NaN placeholder on 2025-02-17 and the new code's pre-switch backfilled history are dropped from the adjusted dataset. `code` is retained for audit.
- One row is a known data anomaly: `sh.688065` on 2023-06-15 is flagged `tradestatus=0` but has volume and a close/preclose change. It is marked `is_suspended_anomaly=True`; the raw `tradestatus` is not overridden. The return is retained in the return series, but the row is excluded from `is_tradable` and from the factor cross-section. The full rule is in `reports/tables/adjusted_price_anomalies.csv`.

## 4. Current Project Status

### Completed

- [x] macOS Python development environment setup
- [x] Project initialization and dependency management with uv
- [x] BaoStock API investigation
- [x] Monthly historical CSI 500 constituent snapshots
- [x] Initial historical constituent interval reconstruction
- [x] Historical stock universe identification
- [x] Daily market data download for 2015–2025
- [x] Daily market data integrity audit
- [x] Standardized daily market data generation
- [x] Historical constituent interval corrections
- [x] Security code change handling
- [x] CSI 500 daily constituent panel construction
- [x] Canonical interval naming and removal of superseded v1/v2 files
- [x] Successor first-trading-day corrections (601598, 601868)
- [x] Daily constituent count validation and reporting
- [x] Adjusted price and return series with unified security_id

### Pending

- [ ] Build short-term reversal/momentum factor
- [ ] Evaluate factors using IC, Rank IC and ICIR
- [ ] Conduct quantile portfolio analysis
- [ ] Construct multi-factor models
- [ ] Implement portfolio construction and backtesting
- [ ] Perform out-of-sample and robustness analysis
- [ ] Extend the pipeline to CSI 300
- [ ] Explore fundamental data

## 5. Current Data Outputs

The following files represent the current effective data outputs.

### Standardized Daily Market Data

```text
data/processed/prices/zz500_daily_all_history.parquet
```

Current statistics:

| Metric | Value |
|---|---:|
| Historical stock codes | 1,294 |
| Total observations | 3,082,934 |
| Date range | 2015-01-05 to 2025-12-31 |
| Suspended observations | 86,299 |
| Price-missing observations | 1 |
| Duplicate observations | 0 |

The full cleaning breakdown is in `reports/tables/daily_price_cleaning_summary.csv` and `reports/tables/daily_price_stock_summary.csv`. Missing volume/amount cells are concentrated on suspended days; they are retained rather than filled.

### Adjusted Daily Prices and Returns

```text
data/processed/prices/zz500_adjusted_daily.parquet
```

Current statistics:

| Metric | Value |
|---|---:|
| Historical security IDs | 1,293 |
| Historical trading codes | 1,294 |
| Total observations | 3,080,476 |
| Date range | 2015-01-05 to 2025-12-31 |
| Rows dropped during security-id merge | 2,458 |
| Duplicate security-date records | 0 |
| Price-missing observations | 0 |

The file contains unadjusted OHLC fields, the original `pctChg`, the recomputed decimal `ret`, `daily_factor`, `adj_factor`, `adj_close`, `security_id`, the historical `code`, and the `is_suspended_anomaly` flag. The adjustment definition is in Section 3.5; the code-to-security-id mapping is in `reports/tables/security_id_mapping.csv`. This is a local-only large dataset and is not committed to Git.

### Historical Constituent Intervals

```text
data/processed/constituents/zz500/
├── zz500_constituent_intervals_corrected.parquet
└── zz500_constituent_interval_adjustments.csv
```

`zz500_constituent_intervals_corrected.parquet` is the single current effective interval dataset. It contains 1,559 membership intervals for 1,294 historical stock codes and is used to construct the research panel.

`zz500_constituent_interval_adjustments.csv` records the eight documented corrections: four delistings, one security-code change (two interval edits) and two successor first-trading-day corrections. The raw reconstructed intervals remain available at `data/raw/constituents/zz500/zz500_constituent_intervals.parquet`.

### Daily Constituent Panel

```text
data/processed/prices/zz500_constituent_daily_panel.parquet
```

Current statistics:

| Metric | Value |
|---|---:|
| Historical stock codes | 1,294 |
| Total observations | 1,336,965 |
| Excluded price rows | 1,745,969 |
| Trading dates | 2,674 |
| Date range | 2015-01-05 to 2025-12-31 |
| Duplicate stock-date records | 0 |
| Price-missing observations | 0 |
| Suspended observations | 35,285 |
| 500-constituent trading days | 2,639 |
| 499-constituent trading days | 35 |
| Median daily constituent count | 500 |
| Maximum daily constituent count | 500 |

The 35 dates with 499 constituents are documented in Section 6.4. They reflect periods in which a constituent was delisted and no CSI 500 successor was available before the next rebalance; they are not artificial gaps and have not been filled.

A per-date audit is written to `reports/tables/panel_daily_counts.csv` (2,674 rows, `status` = `ok_500` or `expected_499`).

### Reports

| Report | Purpose |
|---|---|
| `reports/tables/daily_price_audit.csv` | Per-stock audit of raw daily prices |
| `reports/tables/daily_price_issues.csv` | Raw-price issue counts by stock |
| `reports/tables/daily_price_cleaning_summary.csv` | Standardization summary metrics |
| `reports/tables/daily_price_stock_summary.csv` | Per-stock standardization summary |
| `reports/tables/price_missing_details.csv` | Rows with missing price fields |
| `reports/tables/volume_amount_missing_details.csv` | Rows with missing volume/amount |
| `reports/tables/zz500_constituent_panel_summary.csv` | Canonical panel summary metrics |
| `reports/tables/panel_daily_counts.csv` | Daily constituent count audit |
| `reports/tables/security_id_mapping.csv` | Code-to-security_id mapping (300114/302132 merged) |
| `reports/tables/adjusted_price_summary.csv` | Adjusted-price summary metrics |
| `reports/tables/adjusted_price_validation.csv` | Adjusted-price validation checks |
| `reports/tables/adjusted_price_anomalies.csv` | Known suspended-with-trading anomaly and rule |

## 6. Important Data Corrections

Several historical data issues were identified and addressed during data preparation.

### 6.1 Delisting and Membership Interval Corrections

Four securities were identified as having terminated listing following corporate reorganizations:

| Code | Termination date | Successor in CSI 500? | Treatment |
|---|---|---|---|
| `sz.000748` | 2017-01-18 | Already a constituent (`sz.000066`) | Genuine 499 until next rebalance |
| `sh.600270` | 2018-12-28 | `sh.601598` (first trade 2019-01-18) | Successor entry corrected (Section 6.3) |
| `sz.000418` | 2019-06-21 | No (`sz.000333` is not in CSI 500) | Genuine 499 until next rebalance |
| `sh.600068` | 2021-09-13 | `sh.601868` (first trade 2021-09-28) | Successor entry corrected (Section 6.3) |

Their membership interval end dates were adjusted to reflect their respective termination dates, preventing them from being treated as active tradable securities after delisting. When the acquiring company was already a CSI 500 constituent (000748 → 000066), or when the acquirer was not in the CSI 500 universe (000418 → 000333), the panel genuinely has one fewer tradable constituent until the next rebalance; these gaps are retained.

### 6.2 Security Code Change: 300114 → 302132

The security code of the company formerly trading as `sz.300114` changed to `sz.302132`, effective 2025-02-17.

The historical membership intervals were adjusted accordingly:

- Old code `sz.300114`: ends on 2025-02-17.
- New code `sz.302132`: starts on 2025-02-17.

The interval convention is left-closed and right-open, so the new code is included from the switch date.

The new code's historical market data was already present in the downloaded dataset. No additional download was required. The correction is applied by `correct_constituent_intervals.py` and recorded as two rows in `zz500_constituent_interval_adjustments.csv`.

### 6.3 Successor First-Trading-Day Corrections

Two successor securities began trading before the next monthly snapshot could capture them. Their membership start dates were moved from the next snapshot date to their first trading day:

| Code | Previous start date | Corrected start date | Reason |
|---|---|---|---|
| `sh.601598` | 2019-02-01 | 2019-01-18 | First trading day after absorbing `sh.600270` |
| `sh.601868` | 2021-10-04 | 2021-09-28 | First trading day after absorbing `sh.600068` |

The correction uses the successor's first trading day as the effective entry date; the monthly snapshot only captured the change at its next query. It adds 13 panel rows (10 for 601598, 3 for 601868) and updates the `membership_start_date` metadata of 176 existing rows in the affected intervals (96 for 601598, 80 for 601868). The market-data columns are unchanged.

### 6.4 Daily Constituent Count Validation

`build_constituent_panel.py` validates the daily constituent count against an explicit expected set. The panel may have either 500 constituents, or 499 on the following dates:

| Period | Trading days |
|---|---:|
| 2017-01-18 to 2017-01-26 | 7 |
| 2018-12-28 | 1 |
| 2019-01-02 to 2019-01-17 | 12 |
| 2019-06-21 to 2019-06-28 | 6 |
| 2021-09-13 to 2021-09-27 | 9 |
| **Total** | **35** |

Any other daily count causes the build to fail. The per-date result is written to `reports/tables/panel_daily_counts.csv`. The 13 dates that moved from 499 to 500 are the successor-entry corrections described in Section 6.3.

### 6.5 Other Data-Quality Notes

- `pctChg` is consistent with `close / preclose - 1` except for three rows: `sh.689009` on 2020-10-29 and 2020-11-02, and `sz.001965` on 2017-12-25. These are IPO/first-day edge cases; the adjusted dataset retains `pctChg` for audit and uses the recomputed `ret` for all calculations.
- Prices are unadjusted (`adjustflag=3`). The adjusted dataset has 10,587 daily adjustment factors (6,014 above 1%), including 277 suspended rows with price-level adjustments. The adjustment definition is in Section 3.5.
- The single price-missing row in the standardized dataset (`sz.300114` on 2025-02-17) falls outside the corrected panel and the adjusted dataset: the old code ends on 2025-02-17 and the new code starts on the same date.
- `sh.688065` on 2023-06-15 is flagged `tradestatus=0` but has volume and a close/preclose change. It is marked `is_suspended_anomaly=True`; the raw `tradestatus` is not overridden. The return is retained in the return series, but the row is excluded from `is_tradable` and the factor cross-section. See `reports/tables/adjusted_price_anomalies.csv`.

## 7. Repository Structure

The main project structure is organized as follows:

```text
Guoyuan_Reproduction/
│
├── data/
│   ├── raw/
│   │   ├── constituents/
│   │   │   └── zz500/          # monthly snapshots + raw intervals (tracked)
│   │   └── prices/
│   │       └── zz500_daily/    # per-stock daily files (local only)
│   │
│   └── processed/
│       ├── constituents/
│       │   └── zz500/          # canonical intervals + adjustments (tracked)
│       ├── prices/             # standardized history + panel + adjusted prices (local only)
│       └── factors/            # factor panels (local only; factor stage)
│
├── reports/
│   └── tables/                 # audit reports, panel summary, daily counts
│
├── src/
│   └── guoyuan_reproduction/
│       ├── data_pipeline/
│       ├── factors/
│       ├── portfolio/
│       ├── backtest/
│       └── utils/
│
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

### Directory Descriptions

| Directory | Purpose |
|---|---|
| `data/raw/constituents/` | Monthly snapshots and raw reconstructed intervals (tracked) |
| `data/raw/prices/` | Per-stock daily market data (local only) |
| `data/processed/constituents/` | Canonical corrected intervals and adjustment records (tracked) |
| `data/processed/prices/` | Standardized market data, canonical panel and adjusted prices (local only) |
| `data/processed/factors/` | Factor panels (local only) |
| `reports/tables/` | Audit reports, panel summary, daily counts and adjusted-price reports |
| `src/` | Python source code |
| `data_pipeline/` | Data collection, cleaning and panel construction scripts |

`KANBAN.json` and `.agents/` are local project-tracking tooling and are intentionally ignored by Git.

## 8. Data and Version Control

The repository separates **tracked metadata** from **large generated data**.

Tracked in Git:

- Source code, dependency configuration and documentation.
- Monthly constituent snapshots and raw reconstructed intervals (`data/raw/constituents/`).
- Canonical corrected intervals and the eight-row adjustment record (`data/processed/constituents/`).
- Small audit reports, the panel summary, the daily-count report and the adjusted-price reports (`reports/tables/`).

The tracked constituent metadata and reports currently total well under 1 MB.

Ignored by Git (regenerate locally):

- `data/raw/prices/` (1,294 per-stock daily files, approximately 180 MB).
- `data/processed/prices/` (standardized history, canonical panel and adjusted prices, approximately 260 MB).
- `data/processed/factors/` (factor panels, local only).
- The local virtual environment and tool caches.
- `KANBAN.json` and `.agents/` (local project-tracking tooling).

`data/raw/logs/` was removed after the download run; the download script recreates the manifest locally when needed. The original run produced 1,294 per-stock files with no failures.

The repository keeps a **single current effective version** of each dataset. Superseded v1/v2 files were removed to avoid ambiguity; the adjustment CSV is the audit trail for the corrections.

## 9. Next Research Stage

The adjusted price and return series are complete (Section 3.5). The next stage is factor construction and evaluation.

The research pipeline will proceed to:

1. Short-term reversal (5-day, main) and momentum (20-day, control) factors
2. Volatility and liquidity factors
3. Factor preprocessing and neutralization
4. IC, Rank IC and ICIR analysis
5. Quantile portfolio returns
6. Multi-factor modeling
7. Portfolio construction and backtesting
8. Out-of-sample evaluation

The ultimate goal is to build a transparent and reproducible traditional quantitative research workflow, from raw market data to factor evaluation and portfolio performance analysis.

## 10. Data Pipeline Scripts

The data pipeline is implemented in `src/guoyuan_reproduction/data_pipeline/`.

| Script | Responsibility |
|---|---|
| `download_constituents.py` | Download historical CSI 500 constituent snapshots |
| `build_constituent_intervals.py` | Reconstruct initial historical membership intervals from monthly snapshots |
| `correct_constituent_intervals.py` | Apply the four delisting corrections, the 300114→302132 code change and two successor first-trading-day entries; write the canonical corrected intervals and the adjustment record |
| `download_daily_prices.py` | Download historical daily market data from BaoStock |
| `audit_daily_prices.py` | Audit raw market data for missing values, duplicates and invalid observations |
| `standardize_daily_prices.py` | Standardize and clean daily market data |
| `build_constituent_panel.py` | Match daily market data to the canonical intervals; validate code-switch, successor-entry and daily-count invariants; write the panel, summary and daily-count report |
| `build_adjusted_prices.py` | Derive the daily adjustment factor, adjusted close, decimal returns and unified security_id; write the adjusted dataset, mapping, summary, validation and anomaly reports |

### Current Data Processing Workflow

```text
Historical constituent snapshots
              |
              v
build_constituent_intervals.py
              |
              v
Raw reconstructed intervals
              |
              v
correct_constituent_intervals.py
              |
              v
Canonical corrected intervals + adjustments CSV

Historical stock universe
              |
              v
download_daily_prices.py
              |
              v
Raw daily market data
              |
              v
audit_daily_prices.py
              |
              v
standardize_daily_prices.py
              |
              v
Standardized daily market data
        |                       |
        v                       v
build_constituent_panel.py   build_adjusted_prices.py
        |                       |
        v                       v
Canonical CSI 500 panel      Adjusted prices + returns
+ summary + daily counts     + security_id mapping + anomaly table
```

The current effective constituent panel is generated from the canonical corrected membership intervals and the standardized daily market data. The adjusted dataset is generated from the same standardized data. Both are inputs to factor construction. The panel build fails if the code-switch boundary, the two successor entry dates, or the expected 499-day set do not match.
