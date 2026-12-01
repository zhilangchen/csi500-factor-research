"""Evaluate IC, Rank IC, ICIR and IC decay for the factor panel.

Definitions
-----------
For factor value ``f(t)`` and forward ``h``-day return ``r_h(t)``:

    r_h(t)      = adj_close(t+h) / adj_close(t) - 1
    IC_h(t)     = cross-sectional Pearson correlation of f(t) and r_h(t)
    RankIC_h(t) = cross-sectional Spearman correlation of f(t) and r_h(t)
    ICIR_h      = mean(IC_h) / std(IC_h)          (sample standard deviation)
    t_h         = mean(IC_h) / (std(IC_h) / sqrt(N_h))

The factor at ``t`` is fixed by the B2 panel and uses no future data.  Forward
returns start at ``t+1`` and are used only as the evaluation target.

The headline summary uses the 2016-2025 evaluation sample.  2015 is retained
in the time-series output as a warm-up.  Overlapping forward returns are not
Newey-West adjusted, so the t-stat is indicative rather than a formal
inference.

Factor variants
---------------
- 5d_reversal_z            main factor, winsorized + z-scored
- 5d_reversal_rank         main factor, percentile rank (robustness)
- 20d_momentum_z           control factor, winsorized + z-scored
- 20d_momentum_rank        control factor, percentile rank (robustness)
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# matplotlib needs a writable config directory in this environment.
MPL_DIR = Path(tempfile.gettempdir()) / "guoyuan_matplotlib"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[3]

FACTOR_FILE = (
    PROJECT_ROOT
    / "data/processed/factors/zz500_factor_reversal_momentum.parquet"
)
B2_SUMMARY_FILE = PROJECT_ROOT / "reports/tables/factor_construction_summary.csv"

REPORT_DIR = PROJECT_ROOT / "reports/tables"
FIGURE_DIR = PROJECT_ROOT / "reports/figures"

IC_TIMESERIES_FILE = REPORT_DIR / "factor_ic_timeseries.csv"
IC_SUMMARY_FILE = REPORT_DIR / "factor_ic_summary.csv"
IC_SUBPERIOD_FILE = REPORT_DIR / "factor_ic_subperiod.csv"
IC_DECAY_FILE = REPORT_DIR / "factor_ic_decay.csv"
AUTOCORR_FILE = REPORT_DIR / "factor_autocorrelation.csv"
VALIDATION_FILE = REPORT_DIR / "factor_ic_validation.csv"

IC_SERIES_FIGURE = FIGURE_DIR / "ic_series.png"
IC_HIST_FIGURE = FIGURE_DIR / "ic_hist.png"
IC_DECAY_FIGURE = FIGURE_DIR / "ic_decay.png"
IC_CUMULATIVE_FIGURE = FIGURE_DIR / "ic_cumulative.png"
AUTOCORR_FIGURE = FIGURE_DIR / "factor_autocorrelation.png"

HORIZONS = (1, 5, 20)
AUTOCORR_LAGS = (1, 5, 20)
MIN_IC_OBS = 30

EVAL_START = pd.Timestamp("2016-01-01")
EVAL_END = pd.Timestamp("2025-12-31")

SUBPERIODS = [
    ("2016-2020", pd.Timestamp("2016-01-01"), pd.Timestamp("2020-12-31")),
    ("2021-2025", pd.Timestamp("2021-01-01"), pd.Timestamp("2025-12-31")),
]

FACTOR_VARIANTS = [
    {
        "column": "rev5_z",
        "name": "5d_reversal_z",
        "role": "main",
    },
    {
        "column": "rev5_rank",
        "name": "5d_reversal_rank",
        "role": "main_robustness",
    },
    {
        "column": "mom20_z",
        "name": "20d_momentum_z",
        "role": "control",
    },
    {
        "column": "mom20_rank",
        "name": "20d_momentum_rank",
        "role": "control_robustness",
    },
]

MAIN_FACTOR = "5d_reversal_z"
CONTROL_FACTOR = "20d_momentum_z"


# ---------------------------------------------------------------------------
# 1. Load the factor panel and add forward returns
# ---------------------------------------------------------------------------

def load_factor_panel() -> pd.DataFrame:
    """Load the B2 factor panel and parse its date column."""
    if not FACTOR_FILE.exists():
        raise FileNotFoundError(f"Factor file not found: {FACTOR_FILE}")

    factor = pd.read_parquet(FACTOR_FILE)

    required = {
        "date",
        "security_id",
        "code",
        "adj_close",
        "rev5_z",
        "rev5_rank",
        "mom20_z",
        "mom20_rank",
        "enters_cross_section",
    }
    missing = required - set(factor.columns)
    if missing:
        raise ValueError(f"Missing factor columns: {sorted(missing)}")

    factor = factor.copy()
    factor["date"] = pd.to_datetime(factor["date"])
    factor["security_id"] = factor["security_id"].astype("string")
    factor["code"] = factor["code"].astype("string")
    factor["enters_cross_section"] = factor[
        "enters_cross_section"
    ].astype(bool)

    duplicate_count = int(
        factor.duplicated(["date", "security_id"]).sum()
    )
    if duplicate_count:
        raise ValueError(
            f"Factor panel has {duplicate_count} duplicate date/security rows"
        )

    return factor


def add_forward_returns(factor: pd.DataFrame) -> pd.DataFrame:
    """Add h-day forward returns, computed within security_id.

    ``fwd_ret_h(t)`` is the return from the close on ``t`` to the close on
    ``t + h``.  It therefore contains returns ``t+1 ... t+h`` and excludes the
    return on ``t`` itself.  The last ``h`` observations of each security have
    no forward return and remain NaN.
    """
    factor = factor.sort_values(["security_id", "date"]).copy()

    for horizon in HORIZONS:
        future_close = factor.groupby("security_id")[
            "adj_close"
        ].shift(-horizon)
        factor[f"fwd_ret_{horizon}"] = (
            future_close / factor["adj_close"] - 1.0
        )

    factor = factor.sort_values(
        ["date", "security_id"]
    ).reset_index(drop=True)
    return factor


# ---------------------------------------------------------------------------
# 2. Cross-sectional IC time series
# ---------------------------------------------------------------------------

def _ic_for_group(
    group: pd.DataFrame,
    factor_column: str,
    return_column: str,
) -> dict[str, float] | None:
    """Compute Pearson IC and Spearman Rank IC for one date."""
    if len(group) < MIN_IC_OBS:
        return None

    x = group[factor_column]
    y = group[return_column]

    ic = x.corr(y)
    rank_ic = x.rank().corr(y.rank())

    return {
        "n_obs": int(len(group)),
        "ic": float(ic) if pd.notna(ic) else np.nan,
        "rank_ic": float(rank_ic) if pd.notna(rank_ic) else np.nan,
    }


def compute_ic_timeseries(factor: pd.DataFrame) -> pd.DataFrame:
    """Compute daily IC and Rank IC for every variant and horizon."""
    records: list[dict[str, object]] = []

    for variant in FACTOR_VARIANTS:
        column = variant["column"]

        for horizon in HORIZONS:
            return_column = f"fwd_ret_{horizon}"

            subset = factor.loc[
                factor["enters_cross_section"]
                & factor[column].notna()
                & factor[return_column].notna(),
                ["date", column, return_column],
            ]

            for date, group in subset.groupby("date", sort=True):
                result = _ic_for_group(group, column, return_column)
                if result is None:
                    continue
                records.append(
                    {
                        "date": date,
                        "factor": variant["name"],
                        "role": variant["role"],
                        "horizon": horizon,
                        **result,
                    }
                )

    timeseries = pd.DataFrame(records)
    timeseries["sample"] = np.where(
        timeseries["date"] < EVAL_START,
        "warmup",
        "evaluation",
    )
    timeseries = timeseries.sort_values(
        ["factor", "horizon", "date"]
    ).reset_index(drop=True)

    return timeseries


# ---------------------------------------------------------------------------
# 3. Summary statistics
# ---------------------------------------------------------------------------

def _t_stat_pvalue(series: pd.Series) -> tuple[float, float]:
    """Return the one-sample t-statistic and two-sided p-value."""
    values = series.dropna()
    n = len(values)
    if n < 2:
        return np.nan, np.nan

    std = values.std(ddof=1)
    if pd.isna(std) or std == 0:
        return np.nan, np.nan

    t_stat = values.mean() / (std / np.sqrt(n))
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    return float(t_stat), p_value


def summarize_ic(
    timeseries: pd.DataFrame,
    sample: str,
) -> pd.DataFrame:
    """Summarize IC and Rank IC by factor and horizon.

    ICIR is ``mean(IC) / std(IC)`` using the sample standard deviation.  The
    annualized ICIR multiplies by ``sqrt(252)``.  The t-statistic is the
    standard one-sample time-series t-statistic of the IC series.
    """
    records: list[dict[str, object]] = []

    for (factor_name, role, horizon), group in timeseries.groupby(
        ["factor", "role", "horizon"],
        sort=False,
    ):
        ic = group["ic"].dropna()
        rank_ic = group["rank_ic"].dropna()

        n_days = int(len(ic))
        mean_ic = float(ic.mean()) if n_days else np.nan
        std_ic = float(ic.std(ddof=1)) if n_days > 1 else np.nan
        icir = mean_ic / std_ic if std_ic and pd.notna(std_ic) else np.nan
        ic_t_stat, ic_p_value = _t_stat_pvalue(ic)

        rank_n_days = int(len(rank_ic))
        mean_rank_ic = (
            float(rank_ic.mean()) if rank_n_days else np.nan
        )
        std_rank_ic = (
            float(rank_ic.std(ddof=1)) if rank_n_days > 1 else np.nan
        )
        rank_icir = (
            mean_rank_ic / std_rank_ic
            if std_rank_ic and pd.notna(std_rank_ic)
            else np.nan
        )
        rank_t_stat, rank_p_value = _t_stat_pvalue(rank_ic)

        records.append(
            {
                "sample": sample,
                "factor": factor_name,
                "role": role,
                "horizon": int(horizon),
                "n_days": n_days,
                "avg_n_obs": float(group["n_obs"].mean()),
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "icir": icir,
                "icir_annualized": (
                    icir * np.sqrt(252.0) if pd.notna(icir) else np.nan
                ),
                "ic_t_stat": ic_t_stat,
                "ic_p_value": ic_p_value,
                "ic_positive_rate": (
                    float((ic > 0).mean()) if n_days else np.nan
                ),
                "mean_rank_ic": mean_rank_ic,
                "std_rank_ic": std_rank_ic,
                "rank_icir": rank_icir,
                "rank_icir_annualized": (
                    rank_icir * np.sqrt(252.0)
                    if pd.notna(rank_icir)
                    else np.nan
                ),
                "rank_ic_t_stat": rank_t_stat,
                "rank_ic_p_value": rank_p_value,
                "rank_ic_positive_rate": (
                    float((rank_ic > 0).mean())
                    if rank_n_days
                    else np.nan
                ),
                "start_date": str(group["date"].min().date()),
                "end_date": str(group["date"].max().date()),
            }
        )

    return pd.DataFrame(records)


def build_subperiod_summary(timeseries: pd.DataFrame) -> pd.DataFrame:
    """Summarize IC by the two evaluation sub-periods."""
    parts = []

    for label, start, end in SUBPERIODS:
        subset = timeseries[
            (timeseries["date"] >= start)
            & (timeseries["date"] <= end)
        ]
        parts.append(summarize_ic(subset, label))

    return pd.concat(parts, ignore_index=True)


def build_decay_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Build the compact IC-decay table used by the decay figure."""
    return summary[
        [
            "factor",
            "role",
            "horizon",
            "mean_ic",
            "mean_rank_ic",
            "n_days",
        ]
    ].copy()


# ---------------------------------------------------------------------------
# 4. Factor rank autocorrelation
# ---------------------------------------------------------------------------

def _row_correlation(
    x: np.ndarray,
    y: np.ndarray,
    min_obs: int,
) -> float | None:
    """Pearson correlation over the finite common entries of two rows."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < min_obs:
        return None

    x_valid = x[mask]
    y_valid = y[mask]
    if np.std(x_valid) == 0 or np.std(y_valid) == 0:
        return None

    return float(np.corrcoef(x_valid, y_valid)[0, 1])


def compute_autocorrelation(factor: pd.DataFrame) -> pd.DataFrame:
    """Compute cross-sectional rank autocorrelation at several lags.

    For each date, the factor is ranked across the eligible cross-section.
    The rank vector is then correlated with the rank vector ``lag`` dates
    earlier over the common securities.  ``one_minus_autocorr`` is a rough
    factor-persistence/turnover proxy, not portfolio turnover.
    """
    records: list[dict[str, object]] = []

    for variant in FACTOR_VARIANTS:
        column = variant["column"]

        eligible = factor.loc[
            factor["enters_cross_section"],
            ["date", "security_id", column],
        ]
        pivot = eligible.pivot(
            index="date",
            columns="security_id",
            values=column,
        ).sort_index()
        ranks = pivot.rank(axis=1)

        for lag in AUTOCORR_LAGS:
            current = ranks.iloc[lag:]
            lagged = ranks.iloc[:-lag]

            correlations = []
            for i in range(len(current)):
                value = _row_correlation(
                    current.iloc[i].to_numpy(dtype=float),
                    lagged.iloc[i].to_numpy(dtype=float),
                    MIN_IC_OBS,
                )
                if value is not None:
                    correlations.append(value)

            if correlations:
                mean_corr = float(np.mean(correlations))
                median_corr = float(np.median(correlations))
            else:
                mean_corr = np.nan
                median_corr = np.nan

            records.append(
                {
                    "factor": variant["name"],
                    "role": variant["role"],
                    "lag": lag,
                    "mean_rank_autocorr": mean_corr,
                    "median_rank_autocorr": median_corr,
                    "n_days": len(correlations),
                    "one_minus_autocorr": (
                        1.0 - mean_corr if pd.notna(mean_corr) else np.nan
                    ),
                }
            )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 5. Validation
# ---------------------------------------------------------------------------

def validate_results(
    factor: pd.DataFrame,
    timeseries: pd.DataFrame,
    summary: pd.DataFrame,
    subperiod: pd.DataFrame,
    autocorrelation: pd.DataFrame,
) -> pd.DataFrame:
    """Validate formulas, bounds and sample construction."""
    checks: list[dict[str, object]] = []

    def add(check: str, value: object, status: str = "info") -> None:
        checks.append({"check": check, "value": value, "status": status})

    duplicate_count = int(
        timeseries.duplicated(
            ["factor", "horizon", "date"]
        ).sum()
    )
    add(
        "duplicate_factor_horizon_date",
        duplicate_count,
        "pass" if duplicate_count == 0 else "fail",
    )

    add("timeseries_rows", len(timeseries))
    add("factors", int(timeseries["factor"].nunique()))
    add("horizons", int(timeseries["horizon"].nunique()))
    add("min_n_obs", int(timeseries["n_obs"].min()))

    ic_values = timeseries["ic"].dropna()
    rank_ic_values = timeseries["rank_ic"].dropna()
    add("ic_min", float(ic_values.min()))
    add("ic_max", float(ic_values.max()))
    add("rank_ic_min", float(rank_ic_values.min()))
    add("rank_ic_max", float(rank_ic_values.max()))

    ic_bounds_ok = bool(
        ic_values.between(-1.0, 1.0).all()
        and rank_ic_values.between(-1.0, 1.0).all()
    )
    add(
        "ic_bounds_in_minus1_1",
        ic_bounds_ok,
        "pass" if ic_bounds_ok else "fail",
    )

    evaluation = timeseries[timeseries["sample"] == "evaluation"]
    add("evaluation_first_date", str(evaluation["date"].min().date()))
    add("evaluation_last_date", str(evaluation["date"].max().date()))
    add("summary_rows", len(summary))
    add("subperiod_rows", len(subperiod))
    add("autocorr_rows", len(autocorrelation))

    # Forward-return formula check: recompute from adj_close and compare.
    check = factor.sort_values(["security_id", "date"]).copy()
    max_diff = 0.0
    for horizon in HORIZONS:
        expected = (
            check.groupby("security_id")["adj_close"].shift(-horizon)
            / check["adj_close"]
            - 1.0
        )
        diff = (check[f"fwd_ret_{horizon}"] - expected).abs().max()
        max_diff = max(max_diff, float(diff))
    add(
        "forward_return_formula_max_abs_diff",
        max_diff,
        "pass" if max_diff < 1e-12 else "fail",
    )

    # Cross-check one IC observation against scipy's Pearson/Spearman.
    crosscheck_row = timeseries[
        (timeseries["sample"] == "evaluation")
        & (timeseries["factor"] == MAIN_FACTOR)
        & (timeseries["horizon"] == 1)
    ].iloc[0]
    crosscheck_date = crosscheck_row["date"]
    crosscheck = factor.loc[
        (factor["date"] == crosscheck_date)
        & factor["enters_cross_section"]
        & factor["rev5_z"].notna()
        & factor["fwd_ret_1"].notna(),
        ["rev5_z", "fwd_ret_1"],
    ]
    pearson_value = float(
        stats.pearsonr(crosscheck["rev5_z"], crosscheck["fwd_ret_1"]).statistic
    )
    spearman_value = float(
        stats.spearmanr(
            crosscheck["rev5_z"],
            crosscheck["fwd_ret_1"],
        ).statistic
    )
    pearson_diff = abs(pearson_value - float(crosscheck_row["ic"]))
    spearman_diff = abs(spearman_value - float(crosscheck_row["rank_ic"]))
    add(
        "pearson_crosscheck_max_abs_diff",
        pearson_diff,
        "pass" if pearson_diff < 1e-12 else "fail",
    )
    add(
        "spearman_crosscheck_max_abs_diff",
        spearman_diff,
        "pass" if spearman_diff < 1e-12 else "fail",
    )

    # Cross-check one ICIR/t-stat calculation from the time series.
    summary_row = summary[
        (summary["factor"] == MAIN_FACTOR)
        & (summary["horizon"] == 1)
    ].iloc[0]
    ic_sample = evaluation[
        (evaluation["factor"] == MAIN_FACTOR)
        & (evaluation["horizon"] == 1)
    ]["ic"]
    recomputed_mean = float(ic_sample.mean())
    recomputed_std = float(ic_sample.std(ddof=1))
    recomputed_icir = recomputed_mean / recomputed_std
    recomputed_t = recomputed_mean / (
        recomputed_std / np.sqrt(len(ic_sample))
    )
    icir_diff = abs(recomputed_icir - float(summary_row["icir"]))
    t_diff = abs(recomputed_t - float(summary_row["ic_t_stat"]))
    add(
        "icir_recompute_max_abs_diff",
        icir_diff,
        "pass" if icir_diff < 1e-12 else "fail",
    )
    add(
        "t_stat_recompute_max_abs_diff",
        t_diff,
        "pass" if t_diff < 1e-12 else "fail",
    )

    # Cross-check the eligible-row count against the B2 summary.
    if B2_SUMMARY_FILE.exists():
        b2 = pd.read_csv(B2_SUMMARY_FILE)
        expected_eligible = int(
            b2.loc[b2["metric"] == "eligible_rows", "value"].iloc[0]
        )
        actual_eligible = int(factor["enters_cross_section"].sum())
        add(
            "eligible_rows_vs_b2",
            actual_eligible,
            "pass" if actual_eligible == expected_eligible else "fail",
        )
    else:
        add("eligible_rows_vs_b2", "b2 summary missing", "info")

    return pd.DataFrame(checks)


# ---------------------------------------------------------------------------
# 6. Figures
# ---------------------------------------------------------------------------

def _evaluation_sample(timeseries: pd.DataFrame) -> pd.DataFrame:
    return timeseries[timeseries["sample"] == "evaluation"].copy()


def plot_ic_series(timeseries: pd.DataFrame) -> None:
    """60-day moving average of IC and Rank IC for main and control factors.

    Daily IC is very noisy; the moving average makes the time-series signal
    readable.  The unsmoothed daily series is available in
    ``factor_ic_timeseries.csv``.
    """
    data = _evaluation_sample(timeseries)
    window = 60

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 10),
        sharex=True,
    )

    colors = {
        MAIN_FACTOR: "tab:blue",
        CONTROL_FACTOR: "tab:orange",
    }

    for row, horizon in enumerate(HORIZONS):
        for col, metric in enumerate(["ic", "rank_ic"]):
            ax = axes[row, col]

            for factor_name in (MAIN_FACTOR, CONTROL_FACTOR):
                subset = (
                    data[
                        (data["factor"] == factor_name)
                        & (data["horizon"] == horizon)
                    ]
                    .sort_values("date")
                    .set_index("date")
                )
                smoothed = subset[metric].rolling(
                    window=window,
                    min_periods=30,
                ).mean()
                ax.plot(
                    smoothed.index,
                    smoothed,
                    label=factor_name,
                    color=colors[factor_name],
                    linewidth=1.8,
                )

            ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
            ax.grid(alpha=0.3)
            metric_label = "IC" if metric == "ic" else "Rank IC"
            ax.set_title(
                f"{metric_label} — {horizon}-day horizon (60-day MA)"
            )
            ax.set_ylabel(metric_label)
            ax.legend(fontsize=8, loc="upper right")

    for ax in axes[-1, :]:
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlabel("Date")

    fig.suptitle(
        "Factor IC time series — 60-day moving average "
        "(evaluation sample, 2016–2025)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(IC_SERIES_FIGURE, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ic_histogram(timeseries: pd.DataFrame) -> None:
    """Histogram of the main factor's IC and Rank IC by horizon."""
    data = _evaluation_sample(timeseries)

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))

    for row, horizon in enumerate(HORIZONS):
        for col, metric in enumerate(["ic", "rank_ic"]):
            ax = axes[row, col]
            values = data[
                (data["factor"] == MAIN_FACTOR)
                & (data["horizon"] == horizon)
            ][metric].dropna()

            ax.hist(
                values,
                bins=50,
                alpha=0.75,
                color="tab:blue" if metric == "ic" else "tab:green",
            )
            ax.axvline(0.0, color="black", linewidth=0.8, linestyle="--")
            ax.axvline(
                values.mean(),
                color="tab:red",
                linewidth=1.0,
                linestyle="-",
                label=f"mean = {values.mean():.4f}",
            )
            metric_label = "IC" if metric == "ic" else "Rank IC"
            ax.set_title(f"{metric_label} — {horizon}-day horizon")
            ax.set_xlabel(metric_label)
            ax.set_ylabel("Frequency")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9)

    fig.suptitle(
        "Main factor IC and Rank IC distribution "
        "(evaluation sample, 2016–2025)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(IC_HIST_FIGURE, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ic_decay(summary: pd.DataFrame) -> None:
    """Mean IC and Rank IC across forward horizons."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, metric, title in [
        (axes[0], "mean_ic", "Mean IC by horizon"),
        (axes[1], "mean_rank_ic", "Mean Rank IC by horizon"),
    ]:
        for factor_name in (MAIN_FACTOR, CONTROL_FACTOR):
            subset = summary[
                summary["factor"] == factor_name
            ].sort_values("horizon")
            ax.plot(
                subset["horizon"],
                subset[metric],
                marker="o",
                label=factor_name,
            )

        ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xticks(list(HORIZONS))
        ax.set_xticklabels([f"{h}d" for h in HORIZONS])
        ax.set_xlabel("Forward horizon")
        ax.set_ylabel(
            "Mean IC" if metric == "mean_ic" else "Mean Rank IC"
        )
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("IC decay (evaluation sample, 2016–2025)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(IC_DECAY_FIGURE, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ic_cumulative(timeseries: pd.DataFrame) -> None:
    """Cumulative IC of the main factor by horizon."""
    data = _evaluation_sample(timeseries)

    fig, ax = plt.subplots(figsize=(11, 5))

    for horizon in HORIZONS:
        subset = data[
            (data["factor"] == MAIN_FACTOR)
            & (data["horizon"] == horizon)
        ].sort_values("date")
        ax.plot(
            subset["date"],
            subset["ic"].cumsum(),
            label=f"{horizon}d horizon",
        )

    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Cumulative IC of the main reversal factor")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative IC")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(IC_CUMULATIVE_FIGURE, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_autocorrelation(autocorrelation: pd.DataFrame) -> None:
    """Mean rank autocorrelation by factor and lag."""
    factors = [MAIN_FACTOR, CONTROL_FACTOR]
    lags = list(AUTOCORR_LAGS)
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.5))

    for offset, factor_name in enumerate(factors):
        subset = autocorrelation[
            autocorrelation["factor"] == factor_name
        ].set_index("lag").reindex(lags)
        positions = np.arange(len(lags)) + offset * width
        ax.bar(
            positions,
            subset["mean_rank_autocorr"],
            width=width,
            label=factor_name,
        )

    ax.set_xticks(np.arange(len(lags)) + width / 2)
    ax.set_xticklabels([f"lag {lag}" for lag in lags])
    ax.set_ylabel("Mean rank autocorrelation")
    ax.set_title("Factor rank autocorrelation")
    ax.axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(AUTOCORR_FIGURE, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Output
# ---------------------------------------------------------------------------

def write_outputs(
    timeseries: pd.DataFrame,
    summary: pd.DataFrame,
    subperiod: pd.DataFrame,
    decay: pd.DataFrame,
    autocorrelation: pd.DataFrame,
    validation: pd.DataFrame,
) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    timeseries.to_csv(
        IC_TIMESERIES_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        IC_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    subperiod.to_csv(
        IC_SUBPERIOD_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    decay.to_csv(
        IC_DECAY_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    autocorrelation.to_csv(
        AUTOCORR_FILE,
        index=False,
        encoding="utf-8-sig",
    )
    validation.to_csv(
        VALIDATION_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ---------------------------------------------------------------------------
# 8. Main
# ---------------------------------------------------------------------------

def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("因子检验：IC / Rank IC / ICIR / IC 衰减")
    print("=" * 60)

    print("\n正在读取因子面板...")
    factor = load_factor_panel()
    print(f"因子记录：{len(factor):,}")

    print("正在计算前向收益...")
    factor = add_forward_returns(factor)

    print("正在计算横截面 IC / Rank IC...")
    timeseries = compute_ic_timeseries(factor)

    evaluation = timeseries[timeseries["sample"] == "evaluation"]
    print(f"评估期 IC 记录：{len(evaluation):,}")

    print("正在汇总 IC/ICIR 与分时段结果...")
    summary = summarize_ic(evaluation, "evaluation")
    subperiod = build_subperiod_summary(timeseries)
    decay = build_decay_table(summary)

    print("正在计算因子自相关...")
    autocorrelation = compute_autocorrelation(factor)

    print("正在校验...")
    validation = validate_results(
        factor,
        timeseries,
        summary,
        subperiod,
        autocorrelation,
    )

    failures = validation[validation["status"] == "fail"]
    if len(failures):
        print("\n校验失败：")
        print(failures.to_string(index=False))
        raise ValueError("Factor IC validation failed")

    print("正在保存表格与图表...")
    write_outputs(
        timeseries,
        summary,
        subperiod,
        decay,
        autocorrelation,
        validation,
    )

    plot_ic_series(timeseries)
    plot_ic_histogram(timeseries)
    plot_ic_decay(summary)
    plot_ic_cumulative(timeseries)
    plot_autocorrelation(autocorrelation)

    print("\n" + "=" * 60)
    print("因子检验完成")
    print("=" * 60)

    main_summary = summary[
        summary["factor"].isin([MAIN_FACTOR, CONTROL_FACTOR])
    ][
        [
            "factor",
            "horizon",
            "n_days",
            "mean_ic",
            "icir",
            "icir_annualized",
            "ic_t_stat",
            "ic_p_value",
            "ic_positive_rate",
            "mean_rank_ic",
            "rank_icir",
            "rank_ic_t_stat",
            "rank_ic_p_value",
            "rank_ic_positive_rate",
        ]
    ]
    print("\n主因子与对照因子（评估期 2016–2025）：")
    print(main_summary.to_string(index=False))

    print("\n因子自相关：")
    print(
        autocorrelation[
            autocorrelation["factor"].isin(
                [MAIN_FACTOR, CONTROL_FACTOR]
            )
        ].to_string(index=False)
    )

    print("\n校验明细：")
    print(validation.to_string(index=False))

    print("\n输出文件：")
    print(IC_TIMESERIES_FILE)
    print(IC_SUMMARY_FILE)
    print(IC_SUBPERIOD_FILE)
    print(IC_DECAY_FILE)
    print(AUTOCORR_FILE)
    print(VALIDATION_FILE)
    print(IC_SERIES_FIGURE)
    print(IC_HIST_FIGURE)
    print(IC_DECAY_FIGURE)
    print(IC_CUMULATIVE_FIGURE)
    print(AUTOCORR_FIGURE)


if __name__ == "__main__":
    main()
