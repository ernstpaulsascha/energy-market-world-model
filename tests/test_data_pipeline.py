"""Offline unit tests for CFTC parsing and zero-lookahead weekly panel building."""

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.build_panel import (
    GALLONS_PER_BARREL,
    build_weekly_panel,
    compute_causal_seasonal_zscore,
    row_to_market_state,
    verify_panel_integrity,
)
from scripts.download_cftc import parse_cftc_disagg_csv


def test_parse_cftc_disagg_handles_rename_and_double_underscore() -> None:
    sample_csv = (
        "Market_and_Exchange_Names,Report_Date_as_YYYY-MM-DD,CFTC_Contract_Market_Code,"
        "Open_Interest_All,Prod_Merc_Positions_Long_All,Prod_Merc_Positions_Short_All,"
        "Swap_Positions_Long_All,Swap__Positions_Short_All,"
        "M_Money_Positions_Long_All,M_Money_Positions_Short_All\n"
        '"CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE",2012-01-03,067651,'
        "1500000,300000,450000,200000,250000,350000,120000\n"
        '"NO. 2 HEATING OIL, N.Y. HARBOR - NEW YORK MERCANTILE EXCHANGE",2012-01-03,022651,'
        "320000,80000,140000,40000,35000,75000,25000\n"
        '"NY HARBOR ULSD - NEW YORK MERCANTILE EXCHANGE",2023-09-19,022651,'
        "350000,90000,150000,50000,45000,80000,20000\n"
        '"CRUDE OIL, LIGHT SWEET-WTI - ICE FUTURES EUROPE",2023-09-19,067411,'
        "500000,100000,100000,50000,50000,60000,40000\n"
    ).encode("utf-8")

    df = parse_cftc_disagg_csv(sample_csv)
    assert len(df) == 3  # ICE Europe (067411) must be excluded
    assert set(df["contract"]) == {"wti", "ulsd"}

    wti_row = df[df["contract"] == "wti"].iloc[0]
    assert wti_row["prod_merc_net"] == -150000.0
    assert wti_row["swap_net"] == -50000.0
    assert wti_row["managed_money_net"] == 230000.0

    ulsd_rows = df[df["contract"] == "ulsd"].sort_values("report_date")
    assert list(ulsd_rows["report_date"]) == ["2012-01-03", "2023-09-19"]
    assert ulsd_rows.iloc[1]["managed_money_net"] == 60000.0


def test_causal_seasonal_zscore_has_zero_lookahead() -> None:
    dates = pd.date_range("2005-01-07", "2012-12-28", freq="W-FRI")
    rng = np.random.default_rng(7)
    base_stocks = 130_000.0 + 5_000.0 * np.sin(np.arange(len(dates)) * 2 * np.pi / 52.0) + rng.normal(0, 1500, len(dates))

    df_a = pd.DataFrame({"period": dates, "distillate_stocks": base_stocks})
    df_b = df_a.copy()
    # Massively perturb future observations starting in 2011
    df_b.loc[df_b["period"] >= "2011-01-01", "distillate_stocks"] += 999_999.0

    z_a = compute_causal_seasonal_zscore(df_a)
    z_b = compute_causal_seasonal_zscore(df_b)

    pre_2011 = df_a["period"] < "2011-01-01"
    pd.testing.assert_series_equal(z_a[pre_2011], z_b[pre_2011])


def test_build_weekly_panel_zero_lookahead_and_parquet_roundtrip(tmp_path: Path) -> None:
    eia_dir = tmp_path / "eia"
    eia_dir.mkdir()

    # Generate 2005-2011 weekly Friday EIA data so 5y seasonal z-score is warmed up by 2010
    fridays = pd.date_range("2005-01-07", "2011-06-24", freq="W-FRI")
    n = len(fridays)
    idx = np.arange(n, dtype=float)

    wti_vals = 70.0 + 10.0 * np.sin(idx / 15.0)
    ulsd_gal_vals = 2.20 + 0.30 * np.sin(idx / 15.0 + 0.2)
    # Use unique monotonic-plus-seasonal stocks so we can verify exact lag week
    stock_vals = 120_000.0 + idx * 10.0 + 2000.0 * np.sin(idx * 2 * np.pi / 52.0)
    util_vals = 85.0 + 5.0 * np.cos(idx / 10.0)
    export_vals = 900.0 + idx
    supplied_vals = 3800.0 + 200.0 * np.sin(idx / 8.0)

    series_map = {
        "wti_spot_price": wti_vals,
        "ulsd_spot_price": ulsd_gal_vals,
        "distillate_stocks": stock_vals,
        "refinery_util": util_vals,
        "distillate_exports": export_vals,
        "distillate_supplied": supplied_vals,
    }
    for name, vals in series_map.items():
        pd.DataFrame({"period": fridays.strftime("%Y-%m-%d"), "value": vals}).to_csv(
            eia_dir / f"{name}.csv", index=False
        )

    # CFTC Tuesday reports (every Tuesday = Friday - 3 days) from 2010 onward
    cftc_tuesdays = pd.date_range("2010-01-05", "2011-06-21", freq="W-TUE")
    cftc_rows = []
    for i, dt in enumerate(cftc_tuesdays):
        for contract, mult in (("wti", 1.0), ("ulsd", 0.25)):
            cftc_rows.append(
                {
                    "report_date": dt.strftime("%Y-%m-%d"),
                    "contract": contract,
                    "cftc_code": "067651" if contract == "wti" else "022651",
                    "market_name": contract.upper(),
                    "open_interest": 1_000_000.0 * mult,
                    "prod_merc_long": 200_000.0 * mult,
                    "prod_merc_short": (300_000.0 + i * 100.0) * mult,
                    "swap_long": 150_000.0 * mult,
                    "swap_short": 170_000.0 * mult,
                    "managed_money_long": (280_000.0 + i * 50.0) * mult,
                    "managed_money_short": 120_000.0 * mult,
                    "prod_merc_net": (-100_000.0 - i * 100.0) * mult,
                    "swap_net": -20_000.0 * mult,
                    "managed_money_net": (160_000.0 + i * 50.0) * mult,
                }
            )
    cftc_csv = tmp_path / "cftc_energy_cot.csv"
    pd.DataFrame(cftc_rows).to_csv(cftc_csv, index=False)

    panel = build_weekly_panel(eia_dir=eia_dir, cftc_csv=cftc_csv, start_date="2010-01-01")
    verify_panel_integrity(panel)

    # Verify exact publication lags on a sample Friday
    row = panel.iloc[10]
    assert row["eia_price_date"] == row["week_date"]
    # EIA WPSR for Friday F isn't published until F+5d -> Friday F sees F-7d (released Wed F-2d)
    assert row["eia_wpsr_period"] == row["week_date"] - pd.Timedelta(days=7)
    assert row["eia_wpsr_release_date"] == row["week_date"] - pd.Timedelta(days=2)
    # CFTC Tuesday report (F-3d) is released Friday afternoon (F)
    assert row["cftc_report_date"] == row["week_date"] - pd.Timedelta(days=3)
    assert row["cftc_release_date"] == row["week_date"]

    # Verify ULSD conversion, crack spread identity, and causal macro momentum features
    assert np.isclose(row["ulsd_price"], row["ulsd_price_gal"] * GALLONS_PER_BARREL)
    assert np.isclose(row["crack_spread"], row["ulsd_price"] - row["wti_price"])
    assert "wti_4w_return" in panel.columns and panel["wti_4w_return"].notna().all()
    assert "wti_12w_return" in panel.columns and panel["wti_12w_return"].notna().all()
    assert "wti_term_structure_1_4m" in panel.columns
    expected_4w = (panel.iloc[10]["wti_price"] / panel.iloc[6]["wti_price"]) - 1.0
    assert np.isclose(panel.iloc[10]["wti_4w_return"], expected_4w, atol=1e-9)

    # Verify optional NYMEX futures term-structure join is strictly causal when present
    pd.DataFrame({"period": fridays.strftime("%Y-%m-%d"), "value": wti_vals + 1.0}).to_csv(
        eia_dir / "wti_fut_c1.csv", index=False
    )
    pd.DataFrame({"period": fridays.strftime("%Y-%m-%d"), "value": wti_vals - 1.0}).to_csv(
        eia_dir / "wti_fut_c4.csv", index=False
    )
    panel_fut = build_weekly_panel(eia_dir=eia_dir, cftc_csv=cftc_csv, start_date="2010-01-01")
    verify_panel_integrity(panel_fut)
    assert panel_fut["wti_term_structure_1_4m"].notna().all()
    assert (panel_fut["wti_term_structure_1_4m"] > 0.0).all()  # c1 > c4 -> backwardation > 0

    # Verify Parquet roundtrip and MarketState schema conversion
    parquet_path = tmp_path / "weekly_panel.parquet"
    panel.to_parquet(parquet_path, index=False)
    reloaded = pd.read_parquet(parquet_path)
    assert len(reloaded) == len(panel)
    ms = row_to_market_state(reloaded.iloc[-1])
    assert ms.wti_price > 0
    assert ms.realized_vol >= 0
