#!/usr/bin/env python3
"""Download weekly EIA petroleum series (2005-2026) into data/raw/eia/.

Supports two free public access modes:
  1. EIA Open Data API v2 (JSON, recommended — requires free EIA_API_KEY env var or --api-key).
  2. Direct EIA historical .xls downloads (no API key required; requires xlrd to parse .xls).

Default start date is 2005-01-01 so that the strictly causal 5-year seasonal norm
z-score for US distillate stocks is fully warmed up by 2010-01-01.

Usage:
  uv run python scripts/download_eia.py
  uv run python scripts/download_eia.py --source api --api-key YOUR_KEY
  uv run python scripts/download_eia.py --source xls
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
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
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "raw" / "eia"
EIA_API_BASE = "https://api.eia.gov/v2"
EIA_XLS_BASE = "https://www.eia.gov/dnav/pet/hist_xls"


@dataclass(frozen=True)
class EIASeriesSpec:
    name: str
    series_code: str
    legacy_id: str
    v2_route: str
    units: str
    description: str
    is_spot_price: bool


EIA_SERIES: tuple[EIASeriesSpec, ...] = (
    EIASeriesSpec(
        name="wti_spot_price",
        series_code="RWTC",
        legacy_id="PET.RWTC.W",
        v2_route="petroleum/pri/spt",
        units="$/bbl",
        description="Cushing, OK WTI Spot Price FOB (Weekly)",
        is_spot_price=True,
    ),
    EIASeriesSpec(
        name="ulsd_spot_price",
        series_code="EER_EPD2DXL0_PF4_Y35NY_DPG",
        legacy_id="PET.EER_EPD2DXL0_PF4_Y35NY_DPG.W",
        v2_route="petroleum/pri/spt",
        units="$/gal",
        description="New York Harbor Ultra-Low Sulfur No 2 Diesel Spot Price (Weekly)",
        is_spot_price=True,
    ),
    EIASeriesSpec(
        name="distillate_stocks",
        series_code="WDISTUS1",
        legacy_id="PET.WDISTUS1.W",
        v2_route="petroleum/stoc/wstk",
        units="thousand_bbl",
        description="U.S. Ending Stocks of Distillate Fuel Oil (Weekly)",
        is_spot_price=False,
    ),
    EIASeriesSpec(
        name="refinery_util",
        series_code="WPULEUS3",
        legacy_id="PET.WPULEUS3.W",
        v2_route="petroleum/pnp/wiup",
        units="percent",
        description="U.S. Percent Utilization of Refinery Operable Capacity (Weekly)",
        is_spot_price=False,
    ),
    EIASeriesSpec(
        name="distillate_exports",
        series_code="WDIEXUS2",
        legacy_id="PET.WDIEXUS2.W",
        v2_route="petroleum/move/wkly",
        units="thousand_bbl_per_day",
        description="U.S. Exports of Distillate Fuel Oil (Weekly)",
        is_spot_price=False,
    ),
    EIASeriesSpec(
        name="distillate_supplied",
        series_code="WDIUPUS2",
        legacy_id="PET.WDIUPUS2.W",
        v2_route="petroleum/cons/wpsup",
        units="thousand_bbl_per_day",
        description="U.S. Product Supplied of Distillate Fuel Oil (Weekly)",
        is_spot_price=False,
    ),
)

# Optional NYMEX WTI futures curve series (Day 9: term-structure backwardation/contango context)
EIA_OPTIONAL_FUTURES_SERIES: tuple[EIASeriesSpec, ...] = (
    EIASeriesSpec(
        name="wti_fut_c1",
        series_code="RCLC1",
        legacy_id="PET.RCLC1.W",
        v2_route="petroleum/pri/fut",
        units="$/bbl",
        description="Cushing, OK Crude Oil Future Contract 1 (Weekly)",
        is_spot_price=True,
    ),
    EIASeriesSpec(
        name="wti_fut_c4",
        series_code="RCLC4",
        legacy_id="PET.RCLC4.W",
        v2_route="petroleum/pri/fut",
        units="$/bbl",
        description="Cushing, OK Crude Oil Future Contract 4 (Weekly)",
        is_spot_price=True,
    ),
)


def _load_dotenv_key(env_path: Path, key_name: str = "EIA_API_KEY") -> str | None:
    """Minimal .env reader so we don't require python-dotenv."""
    if not env_path.exists():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key_name:
            return v.strip().strip('"').strip("'")
    return None


def resolve_api_key(cli_key: str | None) -> str | None:
    if cli_key:
        return cli_key
    env_val = os.environ.get("EIA_API_KEY")
    if env_val:
        return env_val
    return _load_dotenv_key(PROJECT_ROOT / ".env", "EIA_API_KEY")


def _http_get_bytes(url: str, timeout: int = 45, max_retries: int = 3) -> bytes:
    headers = {"User-Agent": "energy-market-world-model/0.1 (research)"}
    req = urllib.request.Request(url, headers=headers)
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            wait_s = 2**attempt
            logger.warning("Attempt %d/%d failed for %s: %s. Retrying in %ds...", attempt, max_retries, url, exc, wait_s)
            time.sleep(wait_s)
    assert last_err is not None
    raise last_err


def _fetch_eia_api_v2_route(
    spec: EIASeriesSpec,
    api_key: str,
    start_date: str,
    end_date: str | None,
) -> list[dict[str, Any]]:
    """Fetch weekly observations from EIA API v2 with pagination."""
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 5000

    while True:
        params: list[tuple[str, str]] = [
            ("api_key", api_key),
            ("frequency", "weekly"),
            ("data[0]", "value"),
            ("facets[series][]", spec.series_code),
            ("start", start_date),
            ("sort[0][column]", "period"),
            ("sort[0][direction]", "asc"),
            ("offset", str(offset)),
            ("length", str(page_size)),
        ]
        if end_date:
            params.append(("end", end_date))

        url = f"{EIA_API_BASE}/{spec.v2_route}/data/?{urllib.parse.urlencode(params)}"
        payload = json.loads(_http_get_bytes(url).decode("utf-8"))
        response = payload.get("response", {})
        batch = response.get("data", [])
        if not batch:
            break
        rows.extend(batch)
        total = int(response.get("total", len(rows)))
        offset += len(batch)
        if offset >= total or len(batch) < page_size:
            break
    return rows


def _fetch_eia_api_legacy_fallback(
    spec: EIASeriesSpec,
    api_key: str,
    start_date: str,
    end_date: str | None,
) -> list[dict[str, Any]]:
    """Fallback to EIA API v2 /seriesid/ compatibility endpoint."""
    params = urllib.parse.urlencode({"api_key": api_key})
    url = f"{EIA_API_BASE}/seriesid/{spec.legacy_id}?{params}"
    payload = json.loads(_http_get_bytes(url).decode("utf-8"))
    data = payload.get("response", {}).get("data", [])
    filtered: list[dict[str, Any]] = []
    for row in data:
        period = str(row.get("period", ""))
        if period < start_date:
            continue
        if end_date and period > end_date:
            continue
        filtered.append(row)
    return filtered


def download_series_api(
    spec: EIASeriesSpec,
    api_key: str,
    out_dir: Path,
    start_date: str,
    end_date: str | None,
) -> pd.DataFrame:
    """Download one series via EIA API v2 (trying structured route, then /seriesid/)."""
    try:
        rows = _fetch_eia_api_v2_route(spec, api_key, start_date, end_date)
    except urllib.error.HTTPError as exc:
        logger.warning(
            "Structured v2 route '%s' failed for %s (%s); trying /seriesid/%s...",
            spec.v2_route,
            spec.name,
            exc,
            spec.legacy_id,
        )
        rows = []

    if not rows:
        rows = _fetch_eia_api_legacy_fallback(spec, api_key, start_date, end_date)

    if not rows:
        raise RuntimeError(f"EIA API returned 0 rows for series {spec.name} ({spec.series_code}).")

    raw_json_path = out_dir / f"{spec.name}.json"
    raw_json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    df = pd.DataFrame(rows)
    if "period" not in df.columns or "value" not in df.columns:
        raise RuntimeError(f"Unexpected EIA API payload columns for {spec.name}: {list(df.columns)}")

    out = pd.DataFrame(
        {
            "period": pd.to_datetime(df["period"], errors="coerce"),
            "value": pd.to_numeric(df["value"], errors="coerce"),
        }
    )
    out = out.dropna(subset=["period", "value"]).drop_duplicates(subset=["period"]).sort_values("period")
    out["period"] = out["period"].dt.strftime("%Y-%m-%d")
    out.to_csv(out_dir / f"{spec.name}.csv", index=False)
    return out


def parse_eia_xls(xls_path: Path, start_date: str, end_date: str | None) -> pd.DataFrame:
    """Parse an EIA weekly historical .xls workbook ('Data 1' sheet)."""
    try:
        raw = pd.read_excel(xls_path, sheet_name="Data 1", skiprows=2)
    except ImportError as exc:
        raise RuntimeError(
            "Reading EIA .xls files requires 'xlrd'. Either install it (`uv add xlrd`) "
            "or set EIA_API_KEY to use the free JSON API v2 (`--source api`)."
        ) from exc

    if raw.shape[1] < 2:
        raise RuntimeError(f"Unexpected .xls layout in {xls_path}: columns={list(raw.columns)}")

    out = pd.DataFrame(
        {
            "period": pd.to_datetime(raw.iloc[:, 0], errors="coerce"),
            "value": pd.to_numeric(raw.iloc[:, 1], errors="coerce"),
        }
    )
    out = out.dropna(subset=["period", "value"]).drop_duplicates(subset=["period"]).sort_values("period")
    out = out[out["period"] >= pd.Timestamp(start_date)]
    if end_date:
        out = out[out["period"] <= pd.Timestamp(end_date)]
    out["period"] = out["period"].dt.strftime("%Y-%m-%d")
    return out


def download_series_xls(
    spec: EIASeriesSpec,
    out_dir: Path,
    start_date: str,
    end_date: str | None,
) -> pd.DataFrame:
    """Download one series directly from EIA's public historical .xls table."""
    url = f"{EIA_XLS_BASE}/{spec.series_code}w.xls"
    xls_path = out_dir / f"{spec.name}.xls"
    xls_bytes = _http_get_bytes(url)
    xls_path.write_bytes(xls_bytes)

    df = parse_eia_xls(xls_path, start_date=start_date, end_date=end_date)
    if df.empty:
        raise RuntimeError(f"Parsed 0 rows from {xls_path} ({url}).")
    df.to_csv(out_dir / f"{spec.name}.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download EIA weekly petroleum datasets into data/raw/eia/.")
    parser.add_argument(
        "--source",
        choices=("auto", "api", "xls"),
        default="auto",
        help="Download source: 'api' (EIA API v2 JSON), 'xls' (public .xls tables), or 'auto'.",
    )
    parser.add_argument("--api-key", default=None, help="EIA API v2 key (overrides EIA_API_KEY env/.env).")
    parser.add_argument("--start", default="2005-01-01", help="Start date YYYY-MM-DD (default: 2005-01-01 for 5y norm).")
    parser.add_argument("--end", default=None, help="Optional end date YYYY-MM-DD.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for raw EIA files.")
    parser.add_argument("--force", action="store_true", help="Re-download even if CSV already exists.")
    parser.add_argument(
        "--include-futures",
        action="store_true",
        help="Also download optional NYMEX WTI futures contracts 1 & 4 (RCLC1, RCLC4) for term structure.",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    api_key = resolve_api_key(args.api_key)

    source = args.source
    if source == "auto":
        source = "api" if api_key else "xls"
        logger.info("Auto-selected EIA source: %s", source)

    if source == "api" and not api_key:
        raise SystemExit(
            "Error: --source api selected, but no EIA API key was found.\n"
            "Get a free instant key at https://www.eia.gov/opendata/register.php, then set EIA_API_KEY\n"
            "(in your shell or .env), or pass --source xls for direct historical .xls downloads."
        )

    summary: dict[str, Any] = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "start_date": args.start,
        "end_date": args.end,
        "series": {},
    }

    series_to_download = list(EIA_SERIES) + (list(EIA_OPTIONAL_FUTURES_SERIES) if args.include_futures else [])
    for spec in series_to_download:
        csv_path = args.out_dir / f"{spec.name}.csv"
        if csv_path.exists() and not args.force:
            existing = pd.read_csv(csv_path)
            logger.info(
                "Skipping %s (already exists: %d rows, %s to %s). Use --force to refresh.",
                spec.name,
                len(existing),
                existing["period"].min() if not existing.empty else "n/a",
                existing["period"].max() if not existing.empty else "n/a",
            )
            summary["series"][spec.name] = {
                **asdict(spec),
                "rows": int(len(existing)),
                "min_period": str(existing["period"].min()) if not existing.empty else None,
                "max_period": str(existing["period"].max()) if not existing.empty else None,
            }
            continue

        logger.info("Downloading EIA series '%s' (%s) via %s...", spec.name, spec.series_code, source)
        if source == "api":
            assert api_key is not None
            df = download_series_api(spec, api_key, args.out_dir, args.start, args.end)
        else:
            df = download_series_xls(spec, args.out_dir, args.start, args.end)

        logger.info(
            "Saved %s: %d weekly rows (%s -> %s)",
            spec.name,
            len(df),
            df["period"].min(),
            df["period"].max(),
        )
        summary["series"][spec.name] = {
            **asdict(spec),
            "rows": int(len(df)),
            "min_period": str(df["period"].min()),
            "max_period": str(df["period"].max()),
        }

    (args.out_dir / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Done. Metadata written to %s", args.out_dir / "metadata.json")


if __name__ == "__main__":
    main()
