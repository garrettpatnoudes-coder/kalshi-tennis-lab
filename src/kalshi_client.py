"""Read-only public Kalshi REST client for discovering live tennis markets.

This script uses ONLY Kalshi's unauthenticated, public market-data endpoints
(``https://external-api.kalshi.com/trade-api/v2``). It never sends API keys
and never places or modifies orders.

Usage examples:
    python3 src/kalshi_client.py
    python3 -m src.kalshi_client --save
    python3 -m src.kalshi_client --limit 15 --include-doubles
    python3 -m src.kalshi_client --series KXATPMATCH KXWTAMATCH
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from src.fees import taker_fee
except ImportError:  # Allows direct execution via `python3 src/kalshi_client.py`
    from fees import taker_fee

BASE_URL = "https://external-api.kalshi.com/trade-api/v2"
DEFAULT_TIMEOUT_SECONDS = 15
DEFAULT_RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

TOUR_KEYWORDS = ("ATP", "WTA", "CHALLENGER", "ITF")
EXCLUDED_TICKER_KEYWORDS = ("EXACT", "PICKLEBALL")


@dataclass(frozen=True)
class TennisMarketSummary:
    """Clean, display-ready summary of one open Kalshi tennis market."""

    series_ticker: str
    ticker: str
    match_title: str
    yes_bid: float | None
    yes_ask: float | None
    spread: float | None
    volume: float
    taker_fee_1c: float | None
    fee_type: str
    fee_multiplier: float


class KalshiPublicClient:
    """Strictly read-only HTTP GET client for Kalshi's public REST API."""

    def __init__(
        self,
        base_url: str = BASE_URL,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = self._build_session()

    @staticmethod
    def _build_session() -> requests.Session:
        """Create a reusable HTTP session with safe retries for transient errors."""
        session = requests.Session()
        session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "kalshi-tennis-lab/0.1 (read-only paper-trading research)",
            }
        )
        retry = Retry(
            total=3,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Perform a single read-only GET request and return decoded JSON."""
        url = f"{self.base_url}/{path.lstrip('/')}"
        response = self.session.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def discover_tennis_series(self, include_doubles: bool = False) -> list[dict[str, Any]]:
        """Discover ATP, WTA, Challenger, and ITF match series on Kalshi.

        Uses Kalshi's exact ``"Tennis"`` tag (avoiding Table Tennis and Soccer)
        and filters out non-tennis items such as Pickleball or exact-score props.
        """
        payload = self._get("/series", params={"category": "Sports"})
        all_series = payload.get("series", [])

        matched: list[dict[str, Any]] = []
        for series in all_series:
            tags = series.get("tags") or []
            if "Tennis" not in tags:
                continue

            ticker = (series.get("ticker") or "").upper()
            title = (series.get("title") or "").upper()

            if any(bad in ticker or bad in title for bad in EXCLUDED_TICKER_KEYWORDS):
                continue
            if not any(tour in ticker for tour in TOUR_KEYWORDS):
                continue

            is_singles_match = ticker.endswith("MATCH")
            is_doubles_match = include_doubles and ticker.endswith("DOUBLES")
            if is_singles_match or is_doubles_match:
                matched.append(series)

        return sorted(matched, key=lambda item: item.get("ticker", ""))

    def fetch_open_events(self, series_ticker: str) -> list[dict[str, Any]]:
        """Fetch all open events (with nested markets) for a single series ticker."""
        events: list[dict[str, Any]] = []
        cursor: str | None = None

        while True:
            params: dict[str, Any] = {
                "series_ticker": series_ticker,
                "status": "open",
                "with_nested_markets": "true",
                "limit": 200,
            }
            if cursor:
                params["cursor"] = cursor

            payload = self._get("/events", params=params)
            batch = payload.get("events") or []
            events.extend(batch)

            cursor = payload.get("cursor")
            if not cursor or not batch:
                break

        return events

    def fetch_market(self, ticker: str) -> dict[str, Any]:
        """Fetch a single Kalshi market object by ticker (strictly read-only GET)."""
        payload = self._get(f"/markets/{ticker}")
        return payload.get("market") or payload

    def scan_open_tennis_markets(
        self,
        series_tickers: list[str] | None = None,
        include_doubles: bool = False,
    ) -> dict[str, Any]:
        """Discover active tennis series and fetch all currently open match markets."""
        discovered_series = self.discover_tennis_series(include_doubles=include_doubles)
        series_by_ticker = {s["ticker"]: s for s in discovered_series}

        if series_tickers:
            selected_tickers = [t.upper() for t in series_tickers]
            selected_series = [
                series_by_ticker.get(t, {"ticker": t, "title": t, "fee_type": "quadratic", "fee_multiplier": 1})
                for t in selected_tickers
            ]
        else:
            selected_series = discovered_series

        events_by_series: dict[str, list[dict[str, Any]]] = {}
        for series in selected_series:
            ticker = series["ticker"]
            events_by_series[ticker] = self.fetch_open_events(ticker)

        return {
            "captured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "base_url": self.base_url,
            "series": selected_series,
            "events_by_series": events_by_series,
        }


def _parse_dollars(market: dict[str, Any], dollars_key: str, cents_key: str) -> float | None:
    """Parse a Kalshi price in dollars from either *_dollars strings or legacy cent ints."""
    raw_dollars = market.get(dollars_key)
    if raw_dollars not in (None, ""):
        return float(raw_dollars)
    raw_cents = market.get(cents_key)
    if raw_cents not in (None, ""):
        return float(raw_cents) / 100.0
    return None


def _parse_volume(market: dict[str, Any]) -> float:
    """Parse contract volume from Kalshi's volume_fp string or legacy volume int."""
    for key in ("volume_fp", "volume"):
        val = market.get(key)
        if val not in (None, ""):
            return float(val)
    return 0.0


def _build_match_label(event: dict[str, Any], market: dict[str, Any]) -> str:
    """Combine the match matchup and specific player side into a clean label."""
    event_title = (event.get("title") or "").strip()
    player_side = (market.get("yes_sub_title") or market.get("title") or "").strip()

    if event_title and player_side and player_side.lower() not in event_title.lower():
        return f"{event_title} ({player_side})"
    return event_title or player_side or market.get("ticker", "")


def summarize_snapshot(snapshot: dict[str, Any]) -> list[TennisMarketSummary]:
    """Convert a raw Kalshi API snapshot into sorted, display-ready market rows."""
    series_meta = {s["ticker"]: s for s in snapshot.get("series", [])}
    rows: list[TennisMarketSummary] = []

    for series_ticker, events in snapshot.get("events_by_series", {}).items():
        meta = series_meta.get(series_ticker, {})
        fee_type = str(meta.get("fee_type") or "quadratic")
        fee_mult = float(meta.get("fee_multiplier") if meta.get("fee_multiplier") is not None else 1.0)

        for event in events:
            for market in event.get("markets") or []:
                status = (market.get("status") or "").lower()
                if status not in ("active", "open"):
                    continue

                yes_bid = _parse_dollars(market, "yes_bid_dollars", "yes_bid")
                yes_ask = _parse_dollars(market, "yes_ask_dollars", "yes_ask")
                spread = (
                    round(yes_ask - yes_bid, 4)
                    if yes_bid is not None and yes_ask is not None
                    else None
                )
                volume = _parse_volume(market)
                fee_1c = (
                    taker_fee(contracts=1, price=yes_ask, multiplier=fee_mult)
                    if yes_ask is not None and 0.0 <= yes_ask <= 1.0
                    else None
                )

                rows.append(
                    TennisMarketSummary(
                        series_ticker=series_ticker,
                        ticker=market.get("ticker", ""),
                        match_title=_build_match_label(event, market),
                        yes_bid=yes_bid,
                        yes_ask=yes_ask,
                        spread=spread,
                        volume=volume,
                        taker_fee_1c=fee_1c,
                        fee_type=fee_type,
                        fee_multiplier=fee_mult,
                    )
                )

    rows.sort(
        key=lambda r: (
            -r.volume,
            r.spread if r.spread is not None else 999.0,
            r.ticker,
        )
    )
    return rows


def save_snapshot(snapshot: dict[str, Any], output_dir: Path = DEFAULT_RAW_DIR) -> Path:
    """Write a raw Kalshi market snapshot to data/raw/ with a UTC timestamp."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = snapshot.get("captured_at_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    safe_ts = ts.replace("-", "").replace(":", "")
    file_path = output_dir / f"kalshi_tennis_snapshot_{safe_ts}.json"
    file_path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    return file_path


def _truncate(text: str, width: int) -> str:
    """Truncate long strings neatly with an ellipsis to keep table alignment clean."""
    if len(text) <= width:
        return text
    return text[: width - 1] + "…"


def _fmt_price(value: float | None) -> str:
    return f"${value:.2f}" if value is not None else "  -  "


def format_summary_table(
    snapshot: dict[str, Any],
    rows: list[TennisMarketSummary],
    limit: int = 25,
) -> str:
    """Format a readable plain-text report of discovered series and open markets."""
    header = (
        f"{'TICKER':<40} {'MATCH / PLAYER':<36} "
        f"{'YES BID/ASK':<13} {'SPREAD':>7} {'VOLUME':>10} {'TAKER FEE':>10}"
    )
    lines: list[str] = []
    lines.append(f"Kalshi Public Tennis Market Scan (UTC: {snapshot.get('captured_at_utc')})")
    lines.append("=" * len(header))

    # Series overview
    lines.append("Discovered Tennis Match Series (ATP, WTA, Challenger, ITF):")
    for series in snapshot.get("series", []):
        st = series["ticker"]
        events = snapshot.get("events_by_series", {}).get(st, [])
        n_markets = sum(
            1
            for ev in events
            for m in (ev.get("markets") or [])
            if (m.get("status") or "").lower() in ("active", "open")
        )
        fee_type = series.get("fee_type", "quadratic")
        maker_note = "maker fee ON (M=1)" if fee_type == "quadratic_with_maker_fees" else "maker fee $0 (M=0)"
        lines.append(
            f"  - {st:<24} | {series.get('title', ''):<32} | "
            f"{len(events):>3} matches ({n_markets:>3} contracts) | {maker_note}"
        )

    lines.append("")
    if not rows:
        lines.append("No open tennis match markets are currently live.")
        return "\n".join(lines)

    shown = rows if limit <= 0 else rows[:limit]

    lines.append(header)
    lines.append("-" * len(header))

    for row in shown:
        bid_ask = f"{_fmt_price(row.yes_bid)}/{_fmt_price(row.yes_ask)}"
        spread_str = f"${row.spread:.2f}" if row.spread is not None else "-"
        vol_str = f"{row.volume:,.0f}"
        fee_str = f"${row.taker_fee_1c:.2f}" if row.taker_fee_1c is not None else "-"
        lines.append(
            f"{_truncate(row.ticker, 40):<40} "
            f"{_truncate(row.match_title, 36):<36} "
            f"{bid_ask:<13} {spread_str:>7} {vol_str:>10} {fee_str:>10}"
        )

    lines.append("-" * len(header))
    lines.append(
        f"Showing {len(shown)} of {len(rows)} open contracts "
        f"(sorted by highest volume, then tightest spread)."
    )
    lines.append(
        "Note: Taker fee shown is for 1 contract bought at the Yes Ask "
        "(rounded up to the nearest cent via src/fees.py)."
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the read-only Kalshi tennis scanner."""
    parser = argparse.ArgumentParser(
        description="Scan live open tennis markets from Kalshi's public read-only API."
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save the raw JSON snapshot into data/raw/ with a UTC timestamp.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Maximum rows to print in the table (default: 25; use 0 for all).",
    )
    parser.add_argument(
        "--series",
        nargs="+",
        default=None,
        help="Optional list of specific Kalshi series tickers to scan (e.g. KXATPMATCH KXWTAMATCH).",
    )
    parser.add_argument(
        "--include-doubles",
        action="store_true",
        help="Include doubles tennis match series in addition to singles.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the read-only tennis scan, print the table, and optionally save JSON."""
    args = parse_args(argv)
    client = KalshiPublicClient()
    snapshot = client.scan_open_tennis_markets(
        series_tickers=args.series,
        include_doubles=args.include_doubles,
    )
    rows = summarize_snapshot(snapshot)
    print(format_summary_table(snapshot, rows, limit=args.limit))

    if args.save:
        saved_path = save_snapshot(snapshot)
        print(f"\nSaved raw snapshot to: {saved_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
