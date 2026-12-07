#!/usr/bin/env python3
"""Download CFTC Disaggregated Futures-Only COT annual ZIP archives (2010-2026).

Downloads untouched annual ZIP files from CFTC's public Historical Compressed portal
(no API key needed) into data/raw/cftc/ and extracts a clean combined CSV for:
  - NYMEX WTI Crude Oil (CFTC Contract Market Code: 067651)
  - NYMEX NY Harbor ULSD / No. 2 Heating Oil (CFTC Contract Market Code: 022651)

Usage:
  uv run python scripts/download_cftc.py
  uv run python scripts/download_cftc.py --start-year 2010 --end-year 2026 --refresh-latest
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "raw" / "cftc"
CFTC_ZIP_URL_TEMPLATE = "https://www.cftc.gov/files/dea/history/fut_disagg_txt_{year}.zip"

# Official CFTC Contract Market Codes (stable across the 2013 Heating Oil -> ULSD rename
# and recent WTI-Physical naming updates on NYMEX).
CONTRACT_CODES: dict[str, str] = {
    "067651": "wti",
    "022651": "ulsd",
}


def _normalize_col(col: str) -> str:
    """Normalize CFTC header quirks (spaces, double underscores, casing)."""
    cleaned = col.strip()
    cleaned = re.sub(r"[\s\-]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned.lower()


def _pick_column(col_map: dict[str, str], candidates: tuple[str, ...]) -> str:
    for cand in candidates:
        norm = _normalize_col(cand)
        if norm in col_map:
            return col_map[norm]
    raise KeyError(f"None of expected CFTC columns {candidates} found in {sorted(col_map.keys())[:25]}")


def _http_get_bytes(url: str, timeout: int = 60, max_retries: int = 3) -> bytes:
    headers = {"User-Agent": "energy-market-world-model/0.1 (research)"}
    req = urllib.request.Request(url, headers=headers)
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            last_err = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
        wait_s = 2**attempt
        logger.warning("Attempt %d/%d failed for %s: %s. Retrying in %ds...", attempt, max_retries, url, last_err, wait_s)
        time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def parse_cftc_disagg_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Parse a raw CFTC Disaggregated Futures-Only .txt file and filter to NYMEX WTI & ULSD."""
    df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
    col_map = {_normalize_col(c): c for c in df.columns}

    market_col = _pick_column(col_map, ("Market_and_Exchange_Names", "Market_and_Exchange_Name"))
    code_col = _pick_column(col_map, ("CFTC_Contract_Market_Code",))
    date_col = _pick_column(
        col_map,
        (
            "Report_Date_as_YYYY_MM_DD",
            "Report_Date_as_MM_DD_YYYY",
            "As_of_Date_In_Form_YYYY_MM_DD",
        ),
    )
    oi_col = _pick_column(col_map, ("Open_Interest_All",))
    prod_long_col = _pick_column(
        col_map, ("Prod_Merc_Positions_Long_All", "Producer_Merchant_Poll_Long_All")
    )
    prod_short_col = _pick_column(
        col_map, ("Prod_Merc_Positions_Short_All", "Producer_Merchant_Poll_Short_All")
    )
    swap_long_col = _pick_column(
        col_map, ("Swap_Positions_Long_All", "Swap_Dealers_Long_All")
    )
    swap_short_col = _pick_column(
        col_map, ("Swap_Positions_Short_All", "Swap_Dealers_Short_All")
    )
    mm_long_col = _pick_column(
        col_map, ("M_Money_Positions_Long_All", "Mngd_Money_Long_All")
    )
    mm_short_col = _pick_column(
        col_map, ("M_Money_Positions_Short_All", "Mngd_Money_Short_All")
    )

    codes = df[code_col].astype(str).str.strip().str.zfill(6)
    mask = codes.isin(CONTRACT_CODES.keys())
    sub = df.loc[mask].copy()
    if sub.empty:
        return pd.DataFrame()

    sub["contract"] = codes.loc[mask].map(CONTRACT_CODES)
    out = pd.DataFrame(
        {
            "report_date": pd.to_datetime(sub[date_col], errors="coerce"),
            "contract": sub["contract"].values,
            "cftc_code": codes.loc[mask].values,
            "market_name": sub[market_col].astype(str).str.strip().values,
            "open_interest": pd.to_numeric(sub[oi_col], errors="coerce").values,
            "prod_merc_long": pd.to_numeric(sub[prod_long_col], errors="coerce").values,
            "prod_merc_short": pd.to_numeric(sub[prod_short_col], errors="coerce").values,
            "swap_long": pd.to_numeric(sub[swap_long_col], errors="coerce").values,
            "swap_short": pd.to_numeric(sub[swap_short_col], errors="coerce").values,
            "managed_money_long": pd.to_numeric(sub[mm_long_col], errors="coerce").values,
            "managed_money_short": pd.to_numeric(sub[mm_short_col], errors="coerce").values,
        }
    )
    out = out.dropna(subset=["report_date", "open_interest"])
    out["prod_merc_net"] = out["prod_merc_long"] - out["prod_merc_short"]
    out["swap_net"] = out["swap_long"] - out["swap_short"]
    out["managed_money_net"] = out["managed_money_long"] - out["managed_money_short"]
    out["report_date"] = out["report_date"].dt.strftime("%Y-%m-%d")
    return out


def extract_cftc_zip(zip_path: Path) -> pd.DataFrame:
    """Read the disaggregated text table inside a CFTC annual ZIP archive."""
    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        txt_members = [
            name for name in zf.namelist() if name.lower().endswith((".txt", ".csv")) and not name.startswith("__MACOSX")
        ]
        if not txt_members:
            raise RuntimeError(f"No .txt or .csv member found inside {zip_path}: {zf.namelist()}")
        for member in txt_members:
            parsed = parse_cftc_disagg_csv(zf.read(member))
            if not parsed.empty:
                frames.append(parsed)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    current_year = datetime.now(timezone.utc).year
    parser = argparse.ArgumentParser(
        description="Download CFTC Disaggregated Futures-Only COT reports (2010-2026) into data/raw/cftc/."
    )
    parser.add_argument("--start-year", type=int, default=2010, help="First calendar year to download (default: 2010).")
    parser.add_argument("--end-year", type=int, default=current_year, help=f"Last calendar year (default: {current_year}).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for raw CFTC archives.")
    parser.add_argument("--force", action="store_true", help="Re-download all annual ZIP files.")
    parser.add_argument(
        "--refresh-latest",
        action="store_true",
        help="Re-download only the final year's ZIP (useful for weekly updates).",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_frames: list[pd.DataFrame] = []
    downloaded_years: list[int] = []
    missing_years: list[int] = []

    for year in range(args.start_year, args.end_year + 1):
        zip_path = args.out_dir / f"fut_disagg_txt_{year}.zip"
        should_download = args.force or not zip_path.exists() or (args.refresh_latest and year == args.end_year)

        if should_download:
            url = CFTC_ZIP_URL_TEMPLATE.format(year=year)
            logger.info("Downloading CFTC Disaggregated COT %d from %s...", year, url)
            try:
                content = _http_get_bytes(url)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    logger.warning("Year %d archive not found (404) at %s; skipping.", year, url)
                    missing_years.append(year)
                    continue
                raise
            zip_path.write_bytes(content)
            logger.info("Saved %s (%.1f KB)", zip_path.name, len(content) / 1024.0)
        else:
            logger.info("Using cached %s", zip_path.name)

        frame = extract_cftc_zip(zip_path)
        logger.info("Parsed %d NYMEX WTI/ULSD COT rows from %d", len(frame), year)
        if not frame.empty:
            all_frames.append(frame)
            downloaded_years.append(year)

    if not all_frames:
        raise RuntimeError("No CFTC COT rows were parsed from any annual archive.")

    combined = (
        pd.concat(all_frames, ignore_index=True)
        .drop_duplicates(subset=["report_date", "contract"], keep="last")
        .sort_values(["report_date", "contract"])
        .reset_index(drop=True)
    )
    out_csv = args.out_dir / "cftc_energy_cot.csv"
    combined.to_csv(out_csv, index=False)

    summary: dict[str, Any] = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "years_loaded": downloaded_years,
        "years_missing_404": missing_years,
        "total_rows": int(len(combined)),
        "contracts": {
            contract: {
                "rows": int(len(grp)),
                "min_report_date": str(grp["report_date"].min()),
                "max_report_date": str(grp["report_date"].max()),
                "market_names": sorted(grp["market_name"].unique().tolist()),
            }
            for contract, grp in combined.groupby("contract")
        },
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Wrote %s (%d total rows, %s -> %s)",
        out_csv,
        len(combined),
        combined["report_date"].min(),
        combined["report_date"].max(),
    )


if __name__ == "__main__":
    main()
