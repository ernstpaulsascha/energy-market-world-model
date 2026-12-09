#!/usr/bin/env python3
"""Build aligned 2010-2026 weekly panel with strict zero-lookahead publication rules.

Joins raw EIA weekly petroleum data (data/raw/eia/*.csv) and CFTC Disaggregated
Futures-Only COT data (data/raw/cftc/cftc_energy_cot.csv) onto a regular weekly
Friday decision grid (W-FRI) and writes data/processed/weekly_panel.parquet.

Strict Anti-Lookahead Publication Rules:
  1. EIA weekly spot prices (WTI, NY Harbor ULSD): week-ending Friday prices are
     observable by Friday market close -> release_date = period.
  2. EIA Weekly Petroleum Status Report (distillate stocks, refinery utilization,
     distillate exports, distillate product supplied): week-ending Friday period P
     is published the following Wednesday -> release_date = P + 5 days.
     Therefore, on decision Friday F, only reports with P <= F - 7 days are visible.
  3. CFTC Disaggregated COT (NYMEX WTI & NY Harbor ULSD): positions as of Tuesday T
     are published Friday afternoon -> release_date = T + 3 days.
  4. Derived indicators (distillate_inv_z 5-year seasonal norm, EWMA realized_vol)
     are strictly causal (backward-looking only).

Usage:
  uv run python scripts/build_panel.py
  uv run python scripts/build_panel.py --start 2010-01-01 --out data/processed/weekly_panel.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas import COTNetPositions, MarketState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_EIA_DIR = PROJECT_ROOT / "data" / "raw" / "eia"
DEFAULT_CFTC_CSV = PROJECT_ROOT / "data" / "raw" / "cftc" / "cftc_energy_cot.csv"
DEFAULT_OUT_PARQUET = PROJECT_ROOT / "data" / "processed" / "weekly_panel.parquet"

GALLONS_PER_BARREL = 42.0
EIA_WPSR_PUBLICATION_LAG_DAYS = 5  # Friday week-ending -> following Wednesday release
CFTC_PUBLICATION_LAG_DAYS = 3      # Tuesday as-of -> Friday afternoon release
EWMA_VOL_ALPHA = 0.06              # RiskMetrics lambda = 0.94


def load_eia_series(eia_dir: Path, name: str) -> pd.DataFrame:
    """Load one raw EIA weekly CSV with standardized columns [period, <name>]."""
    path = eia_dir / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing EIA raw file: {path}. Run `uv run python scripts/download_eia.py` first."
        )
    df = pd.read_csv(path)
    out = pd.DataFrame(
        {
            "period": pd.to_datetime(df["period"], errors="coerce"),
            name: pd.to_numeric(df["value"], errors="coerce"),
        }
    )
    out = out.dropna(subset=["period", name]).drop_duplicates(subset=["period"]).sort_values("period")
    return out.reset_index(drop=True)


def compute_causal_seasonal_zscore(
    df: pd.DataFrame,
    date_col: str = "period",
    value_col: str = "distillate_stocks",
    lookback_years: int = 5,
) -> pd.Series:
    """Compute strictly causal z-score vs. the prior 5-year same-week seasonal norm.

    For each row at week-of-year w, uses ONLY prior years' observations for week w
    (strictly excluding the current observation via shift(1)). Falls back to a
    strictly causal trailing 52-week rolling z-score if fewer than 2 prior same-week
    observations exist at the very start of raw history.
    """
    ordered = df.sort_values(date_col).copy()
    iso_week = ordered[date_col].dt.isocalendar().week.astype(int).clip(upper=52)
    ordered["_iso_week"] = iso_week

    grouped = ordered.groupby("_iso_week")[value_col]
    seasonal_mean = grouped.transform(
        lambda s: s.shift(1).rolling(window=lookback_years, min_periods=2).mean()
    )
    seasonal_std = grouped.transform(
        lambda s: s.shift(1).rolling(window=lookback_years, min_periods=2).std(ddof=1)
    )

    # Causal fallback for early burn-in rows (< 2 prior years of the same ISO week)
    fallback_mean = ordered[value_col].shift(1).rolling(window=52, min_periods=12).mean()
    fallback_std = ordered[value_col].shift(1).rolling(window=52, min_periods=12).std(ddof=1)

    mean = seasonal_mean.combine_first(fallback_mean)
    std = seasonal_std.combine_first(fallback_std).replace(0.0, np.nan)
    z = (ordered[value_col] - mean) / std
    return z.reindex(df.index)


def compute_causal_ewma_vol(prices: pd.Series, alpha: float = EWMA_VOL_ALPHA) -> pd.Series:
    """Compute strictly causal annualized EWMA volatility of weekly log returns."""
    log_ret = np.log(prices / prices.shift(1))
    weekly_std = log_ret.ewm(alpha=alpha, adjust=False, min_periods=4).std()
    return weekly_std * np.sqrt(52.0)


def load_cftc_pivoted(cftc_csv: Path) -> pd.DataFrame:
    """Load CFTC energy COT CSV and pivot NYMEX WTI & ULSD onto report_date with release_date."""
    if not cftc_csv.exists():
        raise FileNotFoundError(
            f"Missing CFTC raw file: {cftc_csv}. Run `uv run python scripts/download_cftc.py` first."
        )
    raw = pd.read_csv(cftc_csv)
    raw["report_date"] = pd.to_datetime(raw["report_date"], errors="coerce")
    raw = raw.dropna(subset=["report_date", "contract"]).sort_values("report_date")

    required_contracts = {"wti", "ulsd"}
    present_contracts = set(raw["contract"].unique())
    missing = required_contracts - present_contracts
    if missing:
        raise ValueError(f"CFTC CSV missing required contracts {missing}; found {present_contracts}.")

    wti = (
        raw[raw["contract"] == "wti"]
        .drop_duplicates(subset=["report_date"], keep="last")
        .set_index("report_date")[["open_interest", "prod_merc_net", "swap_net", "managed_money_net"]]
        .rename(
            columns={
                "open_interest": "wti_cot_oi",
                "prod_merc_net": "wti_cot_producer_net",
                "swap_net": "wti_cot_swap_dealer_net",
                "managed_money_net": "wti_cot_managed_money_net",
            }
        )
    )
    ulsd = (
        raw[raw["contract"] == "ulsd"]
        .drop_duplicates(subset=["report_date"], keep="last")
        .set_index("report_date")[["open_interest", "prod_merc_net", "swap_net", "managed_money_net"]]
        .rename(
            columns={
                "open_interest": "ulsd_cot_oi",
                "prod_merc_net": "ulsd_cot_producer_net",
                "swap_net": "ulsd_cot_swap_dealer_net",
                "managed_money_net": "ulsd_cot_managed_money_net",
            }
        )
    )

    merged = wti.join(ulsd, how="inner").reset_index().sort_values("report_date")
    merged = merged.rename(columns={"report_date": "cftc_report_date"})
    merged["cftc_release_date"] = merged["cftc_report_date"] + pd.Timedelta(days=CFTC_PUBLICATION_LAG_DAYS)

    # Combined energy (WTI + ULSD) net positions and OI-normalized shares
    merged["cot_total_oi"] = merged["wti_cot_oi"] + merged["ulsd_cot_oi"]
    merged["cot_producer_net"] = merged["wti_cot_producer_net"] + merged["ulsd_cot_producer_net"]
    merged["cot_swap_dealer_net"] = merged["wti_cot_swap_dealer_net"] + merged["ulsd_cot_swap_dealer_net"]
    merged["cot_managed_money_net"] = merged["wti_cot_managed_money_net"] + merged["ulsd_cot_managed_money_net"]

    return merged.sort_values("cftc_release_date").reset_index(drop=True)


def build_weekly_panel(
    eia_dir: Path,
    cftc_csv: Path,
    start_date: str = "2010-01-01",
    end_date: str | None = None,
) -> pd.DataFrame:
    """Assemble the zero-lookahead weekly panel from raw EIA and CFTC datasets."""
    # 1. Spot prices (observable on Friday close -> release_date = period)
    wti = load_eia_series(eia_dir, "wti_spot_price")
    ulsd = load_eia_series(eia_dir, "ulsd_spot_price")
    prices = pd.merge(wti, ulsd, on="period", how="inner").sort_values("period").reset_index(drop=True)
    prices = prices.rename(
        columns={
            "period": "eia_price_date",
            "wti_spot_price": "wti_price",
            "ulsd_spot_price": "ulsd_price_gal",
        }
    )
    prices["ulsd_price"] = prices["ulsd_price_gal"] * GALLONS_PER_BARREL
    prices["crack_spread"] = prices["ulsd_price"] - prices["wti_price"]
    prices["wti_log_return"] = np.log(prices["wti_price"] / prices["wti_price"].shift(1))
    prices["wti_4w_return"] = (prices["wti_price"] / prices["wti_price"].shift(4)) - 1.0
    prices["wti_12w_return"] = (prices["wti_price"] / prices["wti_price"].shift(12)) - 1.0
    prices["crack_change"] = prices["crack_spread"] - prices["crack_spread"].shift(1)
    prices["crack_4w_change"] = prices["crack_spread"] - prices["crack_spread"].shift(4)
    prices["realized_vol"] = compute_causal_ewma_vol(prices["wti_price"])
    prices["eia_price_release_date"] = prices["eia_price_date"]

    # Optional NYMEX WTI futures term structure (strictly causal: release_date = period)
    fut_c1_path = eia_dir / "wti_fut_c1.csv"
    fut_c4_path = eia_dir / "wti_fut_c4.csv"
    if fut_c1_path.exists() and fut_c4_path.exists():
        c1 = load_eia_series(eia_dir, "wti_fut_c1")
        c4 = load_eia_series(eia_dir, "wti_fut_c4")
        fut = pd.merge(c1, c4, on="period", how="inner").sort_values("period")
        fut = fut.rename(columns={"period": "eia_fut_release_date"})
        fut["wti_term_structure_1_4m"] = (fut["wti_fut_c1"] - fut["wti_fut_c4"]) / fut["wti_fut_c1"].replace(0.0, np.nan)
    else:
        fut = None

    # 2. Weekly Petroleum Status Report (published following Wednesday -> release_date = period + 5d)
    stocks = load_eia_series(eia_dir, "distillate_stocks")
    stocks["distillate_inv_z"] = compute_causal_seasonal_zscore(
        stocks, date_col="period", value_col="distillate_stocks", lookback_years=5
    )
    ref_util = load_eia_series(eia_dir, "refinery_util")
    exports = load_eia_series(eia_dir, "distillate_exports")
    supplied = load_eia_series(eia_dir, "distillate_supplied")

    wpsr = (
        stocks.merge(ref_util, on="period", how="inner")
        .merge(exports, on="period", how="inner")
        .merge(supplied, on="period", how="inner")
        .sort_values("period")
        .reset_index(drop=True)
    )
    wpsr = wpsr.rename(columns={"period": "eia_wpsr_period"})
    wpsr["eia_wpsr_release_date"] = wpsr["eia_wpsr_period"] + pd.Timedelta(days=EIA_WPSR_PUBLICATION_LAG_DAYS)

    # 3. CFTC Disaggregated COT (Tuesday report published Friday afternoon -> release_date = report_date + 3d)
    cftc = load_cftc_pivoted(cftc_csv)

    # 4. Determine common weekly Friday grid strictly covered by all three sources
    earliest_available = max(
        pd.Timestamp(start_date),
        prices["eia_price_release_date"].min(),
        wpsr["eia_wpsr_release_date"].min(),
        cftc["cftc_release_date"].min(),
    )
    latest_available = min(
        prices["eia_price_release_date"].max(),
        wpsr["eia_wpsr_release_date"].max(),
        cftc["cftc_release_date"].max(),
    )
    if end_date:
        latest_available = min(latest_available, pd.Timestamp(end_date))

    grid_dates = pd.date_range(start=earliest_available, end=latest_available, freq="W-FRI")
    if grid_dates.empty:
        raise RuntimeError(
            f"Empty common weekly grid between {earliest_available.date()} and {latest_available.date()}."
        )
    panel = pd.DataFrame({"week_date": grid_dates})

    # 5. Strictly backward-looking as-of joins (direction="backward" guarantees release_date <= week_date)
    panel = pd.merge_asof(
        panel,
        prices.sort_values("eia_price_release_date"),
        left_on="week_date",
        right_on="eia_price_release_date",
        direction="backward",
        tolerance=pd.Timedelta(days=14),
    )
    panel = pd.merge_asof(
        panel,
        wpsr.sort_values("eia_wpsr_release_date"),
        left_on="week_date",
        right_on="eia_wpsr_release_date",
        direction="backward",
        tolerance=pd.Timedelta(days=14),
    )
    panel = pd.merge_asof(
        panel,
        cftc.sort_values("cftc_release_date"),
        left_on="week_date",
        right_on="cftc_release_date",
        direction="backward",
        tolerance=pd.Timedelta(days=14),
    )
    if fut is not None:
        panel = pd.merge_asof(
            panel,
            fut.sort_values("eia_fut_release_date"),
            left_on="week_date",
            right_on="eia_fut_release_date",
            direction="backward",
            tolerance=pd.Timedelta(days=14),
        )
    else:
        panel["wti_term_structure_1_4m"] = np.nan

    # 6. Weekly COT flow deltas (strictly backward differences)
    for col in (
        "cot_producer_net",
        "cot_swap_dealer_net",
        "cot_managed_money_net",
        "wti_cot_producer_net",
        "wti_cot_swap_dealer_net",
        "wti_cot_managed_money_net",
        "ulsd_cot_producer_net",
        "ulsd_cot_swap_dealer_net",
        "ulsd_cot_managed_money_net",
    ):
        panel[f"delta_{col}"] = panel[col].diff()

    # Drop any leading burn-in rows where causal z-score or vol is still NaN
    core_cols = [
        "week_date",
        "wti_price",
        "ulsd_price",
        "crack_spread",
        "distillate_stocks",
        "distillate_inv_z",
        "refinery_util",
        "distillate_exports",
        "distillate_supplied",
        "realized_vol",
        "cot_producer_net",
        "cot_swap_dealer_net",
        "cot_managed_money_net",
        "cot_total_oi",
    ]
    before_drop = len(panel)
    panel = panel.dropna(subset=core_cols).reset_index(drop=True)
    if len(panel) < before_drop:
        logger.info("Dropped %d rows with incomplete burn-in/missing core fields.", before_drop - len(panel))

    return panel


def row_to_market_state(row: pd.Series | dict[str, Any]) -> MarketState:
    """Convert one row of weekly_panel.parquet into the frozen MarketState schema."""
    week_ts = pd.Timestamp(row["week_date"])
    return MarketState(
        week_date=week_ts.date(),
        wti_price=float(row["wti_price"]),
        ulsd_price=float(row["ulsd_price"]),
        crack_spread=float(row["crack_spread"]),
        distillate_inv_z=float(row["distillate_inv_z"]),
        refinery_util=float(row["refinery_util"]),
        realized_vol=float(row["realized_vol"]),
        cot_net_by_group=COTNetPositions(
            producer=float(row["cot_producer_net"]),
            swap_dealer=float(row["cot_swap_dealer_net"]),
            managed_money=float(row["cot_managed_money_net"]),
        ),
    )


def verify_panel_integrity(panel: pd.DataFrame) -> None:
    """Verify zero missing-date gaps, strict anti-lookahead invariants, and schema validity."""
    if panel.empty:
        raise ValueError("Built weekly panel is empty.")

    # 1. Monotonic weekly Friday spacing (exactly 7 days between consecutive rows)
    diffs = panel["week_date"].diff().dropna()
    bad_gaps = diffs[diffs != pd.Timedelta(days=7)]
    if not bad_gaps.empty:
        raise ValueError(
            f"Found {len(bad_gaps)} non-7-day gaps in week_date (first at index {bad_gaps.index[0]})."
        )

    # 2. Strict anti-lookahead invariants
    if not (panel["eia_price_release_date"] <= panel["week_date"]).all():
        raise AssertionError("Lookahead violation: eia_price_release_date > week_date.")
    if not (panel["eia_wpsr_release_date"] <= panel["week_date"]).all():
        raise AssertionError("Lookahead violation: eia_wpsr_release_date > week_date.")
    if not (panel["eia_wpsr_period"] < panel["week_date"]).all():
        raise AssertionError(
            "Lookahead violation: EIA WPSR week-ending period is not strictly before week_date."
        )
    if not (panel["cftc_release_date"] <= panel["week_date"]).all():
        raise AssertionError("Lookahead violation: cftc_release_date > week_date.")
    if not (panel["cftc_report_date"] < panel["week_date"]).all():
        raise AssertionError("Lookahead violation: CFTC Tuesday report_date is not strictly before week_date.")
    if "eia_fut_release_date" in panel.columns:
        valid_fut = panel["eia_fut_release_date"].notna()
        if valid_fut.any() and not (panel.loc[valid_fut, "eia_fut_release_date"] <= panel.loc[valid_fut, "week_date"]).all():
            raise AssertionError("Lookahead violation: eia_fut_release_date > week_date.")

    # 3. Validate every row against the frozen MarketState Pydantic contract
    for _, row in panel.iterrows():
        row_to_market_state(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build zero-lookahead weekly_panel.parquet from raw EIA + CFTC data.")
    parser.add_argument("--eia-dir", type=Path, default=DEFAULT_EIA_DIR, help="Directory containing raw EIA CSVs.")
    parser.add_argument("--cftc-csv", type=Path, default=DEFAULT_CFTC_CSV, help="Path to parsed CFTC energy COT CSV.")
    parser.add_argument("--start", default="2010-01-01", help="Panel start date YYYY-MM-DD (default: 2010-01-01).")
    parser.add_argument("--end", default=None, help="Optional panel end date YYYY-MM-DD.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PARQUET, help="Output Parquet path.")
    args = parser.parse_args()

    panel = build_weekly_panel(
        eia_dir=args.eia_dir,
        cftc_csv=args.cftc_csv,
        start_date=args.start,
        end_date=args.end,
    )
    verify_panel_integrity(panel)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(args.out, index=False)

    meta = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(panel)),
        "min_week_date": str(panel["week_date"].min().date()),
        "max_week_date": str(panel["week_date"].max().date()),
        "columns": list(panel.columns),
        "lookahead_verified": True,
        "market_state_schema_verified": True,
    }
    meta_path = args.out.with_suffix(".metadata.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    logger.info(
        "Built and verified %s: %d weekly rows (%s -> %s), %d columns.",
        args.out,
        len(panel),
        panel["week_date"].min().date(),
        panel["week_date"].max().date(),
        panel.shape[1],
    )


if __name__ == "__main__":
    main()
