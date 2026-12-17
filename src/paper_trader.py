"""Strictly paper-trading Kalshi live tennis scanner, SQLite ledger, and settlement grader.

Guardrails (per AGENTS.md):
- **Paper-trading ONLY:** Uses ONLY Kalshi's unauthenticated public read-only
  REST API. Never places, amends, or cancels live orders and never handles
  Kalshi trading credentials.
- **No fake 1500 Elo trades:** Unknown, ambiguous, low-history, or unknown-surface
  markets are STILL logged into ``market_snapshots`` so we build clean Kalshi
  price history, but are marked with an explicit ``coverage_status`` and NEVER
  generate paper trades.
- **Milestone 3 anti-trap filters enforced live:** Candidate trades require
  matched players with sufficient history, verified surface, tight liquid book
  (default ``spread <= $0.04`` and non-zero bid/ask), ``<= 15%`` max market
  disagreement cap, no recent retirement (last 2 matches), no long layoff
  (``> 75`` days), and positive net edge after exact ``src/fees.py`` fees.
- **Separate taker & maker tracking:** Evaluates Yes Ask (taker) and Yes Bid
  (maker, with series-accurate ``M=1`` on ``quadratic_with_maker_fees`` and
  ``M=0`` otherwise) separately.

CLI usage:
    python3 -m src.paper_trader --scan
    python3 -m src.paper_trader --settle
    python3 -m src.paper_trader --list-pending
    python3 -m src.paper_trader --update-scout --trade-id 1 --status confirm --notes "Healthy on hard" --adjusted-prob 0.61
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

import requests

try:
    from src.data_loader import (
        DEFAULT_FULL_PROCESSED_PATH,
        DEFAULT_PROCESSED_PATH,
        NormalizedMatch,
        build_dataset,
        load_normalized_matches,
    )
    from src.elo_model import (
        DEFAULT_V2_FEATURES,
        DEFAULT_V3_FEATURES,
        EloConfig,
        EvaluatedMatch,
        LogisticCalibrator,
        SurfaceEloModel,
    )
    from src.fees import expected_value_per_contract, order_fee
    from src.kalshi_client import KalshiPublicClient, _parse_dollars, _parse_volume
    from src.player_matcher import DEFAULT_ALIASES_PATH, MatchResult, PlayerNameMatcher
except ImportError:  # Allows direct execution via `python3 src/paper_trader.py`
    from data_loader import (
        DEFAULT_FULL_PROCESSED_PATH,
        DEFAULT_PROCESSED_PATH,
        NormalizedMatch,
        build_dataset,
        load_normalized_matches,
    )
    from elo_model import (
        DEFAULT_V2_FEATURES,
        DEFAULT_V3_FEATURES,
        EloConfig,
        EvaluatedMatch,
        LogisticCalibrator,
        SurfaceEloModel,
    )
    from fees import expected_value_per_contract, order_fee
    from kalshi_client import KalshiPublicClient, _parse_dollars, _parse_volume
    from player_matcher import DEFAULT_ALIASES_PATH, MatchResult, PlayerNameMatcher

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "ledger" / "paper_trades.db"
DEFAULT_SCOREBOARD_PATH = REPO_ROOT / "reports" / "live_scoreboard.md"

VALID_SCOUT_STATUSES = ("pending", "confirm", "downgrade", "skip")

# Explicit venue -> surface fallback for common ATP/WTA/Challenger/ITF stops
KNOWN_TOURNAMENT_SURFACES: dict[str, str] = {
    "australian open": "Hard",
    "french open": "Clay",
    "roland garros": "Clay",
    "wimbledon": "Grass",
    "us open": "Hard",
    "indian wells": "Hard",
    "miami": "Hard",
    "monte carlo": "Clay",
    "madrid": "Clay",
    "rome": "Clay",
    "internazionali": "Clay",
    "canada": "Hard",
    "montreal": "Hard",
    "toronto": "Hard",
    "cincinnati": "Hard",
    "shanghai": "Hard",
    "paris masters": "Hard",
    "rolex paris": "Hard",
    "atp finals": "Hard",
    "wta finals": "Hard",
    "united cup": "Hard",
    "queen's": "Grass",
    "queens": "Grass",
    "halle": "Grass",
    "eastbourne": "Grass",
    "mallorca": "Grass",
    "s-hertogenbosch": "Grass",
    "stuttgart": "Grass",
    "blumenau": "Clay",
    "la paz": "Clay",
    "nonthaburi": "Hard",
    "antalya": "Clay",
    "monastir": "Hard",
    "punta cana": "Clay",
    "rio de janeiro": "Clay",
    "buenos aires": "Clay",
    "santiago": "Clay",
    "barcelona": "Clay",
    "hamburg": "Clay",
    "munich": "Clay",
    "geneva": "Clay",
    "lyon": "Clay",
    "brisbane": "Hard",
    "adelaide": "Hard",
    "auckland": "Hard",
    "dubai": "Hard",
    "doha": "Hard",
    "acapulco": "Hard",
    "rotterdam": "Hard",
    "marseille": "Hard",
    "delray beach": "Hard",
    "dallas": "Hard",
    "vienna": "Hard",
    "basel": "Hard",
    "beijing": "Hard",
    "tokyo": "Hard",
    "wuhan": "Hard",
    "guanzate": "Hard",
}


@dataclass(frozen=True)
class PaperTraderConfig:
    """Risk, liquidity, and Milestone 3 anti-trap thresholds for live paper trading."""

    contracts: int = 10
    edge_threshold: float = 0.03
    max_spread: float = 0.04
    max_disagreement: float = 0.15
    min_player_matches: int = 10
    max_layoff_days: int = 75
    skip_recent_retirement: bool = True
    cal_train_start: str = "2019-01-01"
    l2_reg: float = 5.0


def init_db(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create (or open) the SQLite paper-trading ledger with both core tables."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS market_snapshots (
            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_utc TEXT NOT NULL,
            series_ticker TEXT NOT NULL,
            event_ticker TEXT NOT NULL,
            market_ticker TEXT NOT NULL,
            tour TEXT NOT NULL,
            player_a TEXT NOT NULL,
            player_b TEXT NOT NULL,
            surface TEXT,
            yes_bid REAL,
            yes_ask REAL,
            spread REAL,
            volume REAL,
            open_interest REAL,
            fee_type TEXT,
            fee_multiplier REAL,
            model_prob_v2 REAL,
            edge_taker REAL,
            edge_maker REAL,
            coverage_status TEXT NOT NULL,
            unmatched_players TEXT NOT NULL DEFAULT '[]',
            rules_primary TEXT NOT NULL DEFAULT '',
            rules_secondary TEXT NOT NULL DEFAULT '',
            settled_status TEXT,
            settlement_value REAL,
            settled_at_utc TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_snapshots_ticker_ts
            ON market_snapshots (market_ticker, timestamp_utc);

        CREATE TABLE IF NOT EXISTS paper_trades (
            trade_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at_utc TEXT NOT NULL,
            snapshot_id INTEGER REFERENCES market_snapshots(snapshot_id),
            series_ticker TEXT NOT NULL,
            event_ticker TEXT NOT NULL,
            market_ticker TEXT NOT NULL,
            tour TEXT NOT NULL,
            player_a TEXT NOT NULL,
            player_b TEXT NOT NULL,
            surface TEXT NOT NULL,
            order_type TEXT NOT NULL CHECK (order_type IN ('taker', 'maker')),
            contracts INTEGER NOT NULL DEFAULT 10,
            entry_price REAL NOT NULL,
            market_mid_prob REAL NOT NULL,
            fee_multiplier REAL NOT NULL,
            entry_fee REAL NOT NULL,
            model_prob_v2 REAL NOT NULL,
            expected_edge_per_contract REAL NOT NULL,
            scout_status TEXT NOT NULL DEFAULT 'pending'
                CHECK (scout_status IN ('pending', 'confirm', 'downgrade', 'skip')),
            scout_notes TEXT NOT NULL DEFAULT '',
            scout_adjusted_prob REAL,
            status TEXT NOT NULL DEFAULT 'open'
                CHECK (status IN ('open', 'settled', 'void')),
            kalshi_result TEXT,
            kalshi_closing_prob REAL,
            settlement_value REAL,
            gross_pnl REAL,
            net_pnl REAL,
            settled_at_utc TEXT,
            UNIQUE (market_ticker, order_type)
        );

        CREATE INDEX IF NOT EXISTS idx_trades_status
            ON paper_trades (status, scout_status);
        """
    )
    conn.commit()
    return conn


def infer_tour_and_elo_pool(series_ticker: str) -> tuple[str, str]:
    """Map a Kalshi series ticker to ``(display_tour, elo_pool_tour)``."""
    st = series_ticker.upper()
    if "WTACHALLENGER" in st:
        return "WTA_CHALLENGER", "WTA"
    if "ATPCHALLENGER" in st or "CHALLENGER" in st:
        return "ATP_CHALLENGER", "ATP"
    if "ITFW" in st:
        return "ITF_W", "WTA"
    if "ITF" in st:
        return "ITF_M", "ATP"
    if "WTA" in st:
        return "WTA", "WTA"
    return "ATP", "ATP"


def _parse_open_interest(market: dict[str, Any]) -> float:
    for key in ("open_interest_fp", "open_interest"):
        val = market.get(key)
        if val not in (None, ""):
            return float(val)
    return 0.0


def _parse_book_size(market: dict[str, Any], key: str) -> float | None:
    val = market.get(key)
    if val not in (None, ""):
        return float(val)
    return None


def extract_players_from_event_market(
    event: dict[str, Any],
    market: dict[str, Any],
) -> tuple[str, str]:
    """Extract ``(player_a_yes_side, player_b_opponent)`` from event nested markets or rules_primary."""
    player_a = (market.get("yes_sub_title") or market.get("title") or "").strip()
    if player_a.lower().endswith(" wins"):
        player_a = player_a[:-5].strip()

    # Prefer the sibling market's yes_sub_title inside the same 2-sided match event
    siblings = [
        (m.get("yes_sub_title") or "").strip()
        for m in (event.get("markets") or [])
        if m.get("ticker") != market.get("ticker") and (m.get("yes_sub_title") or "").strip()
    ]
    if len(siblings) == 1:
        return player_a, siblings[0]

    # Fallback: parse "wins the <Player 1> vs <Player 2> professional ..." from rules_primary
    rp = market.get("rules_primary") or ""
    match_re = re.search(
        r"wins the (.+?) vs\.? (.+?)(?: professional| men's| women's| tennis| match)",
        rp,
        flags=re.IGNORECASE,
    )
    if match_re:
        p1, p2 = match_re.group(1).strip(), match_re.group(2).strip()
        if player_a.lower() == p1.lower():
            return player_a, p2
        if player_a.lower() == p2.lower():
            return player_a, p1
        return player_a or p1, p2

    return player_a, ""


def infer_match_tier(display_tour: str) -> str:
    """Map display tour label (``ATP``, ``ATP_CHALLENGER``, ``ITF_M``, etc.) to Elo ``match_tier``."""
    dt = display_tour.upper()
    if "CHALLENGER" in dt:
        return "Challenger"
    if "ITF" in dt:
        return "ITF"
    return "Tour"


def _strip_tourney_prefix(name: str) -> str:
    cleaned = name.strip().lower()
    cleaned = re.sub(
        r"^(?:atp challenger |wta challenger |atp |wta |itf |ch |m15 |m25 |w15 |w25 |w35 |w50 |w60 |w75 |w100 )",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+(?:ch|itf|qual|q|\d+)$", "", cleaned).strip()
    return cleaned


def build_tournament_surface_lookup(matches: list[NormalizedMatch]) -> dict[str, str]:
    """Build a lowercase tournament-name -> surface lookup from historical matches + known stops.

    Uses exact tournament names plus unambiguous (>=80% consistent) prefix-stripped
    Challenger/ITF city names so multi-surface venues are never misclassified.
    """
    exact_counts: dict[str, Counter[str]] = {}
    city_counts: dict[str, Counter[str]] = {}
    for m in matches:
        if m.surface not in ("Hard", "Clay", "Grass"):
            continue
        raw = (m.tourney_name or "").strip().lower()
        if not raw:
            continue
        exact_counts.setdefault(raw, Counter())[m.surface] += 1
        city = _strip_tourney_prefix(raw)
        if len(city) >= 4:
            city_counts.setdefault(city, Counter())[m.surface] += 1

    lookup: dict[str, str] = {}
    for city, cnts in city_counts.items():
        top_surf, top_n = cnts.most_common(1)[0]
        total = sum(cnts.values())
        if top_n / total >= 0.80:
            lookup[city] = top_surf

    for raw, cnts in exact_counts.items():
        top_surf, top_n = cnts.most_common(1)[0]
        total = sum(cnts.values())
        if top_n / total >= 0.75:
            lookup[raw] = top_surf

    # Verified static seeds take highest precedence for famous stops
    lookup.update(KNOWN_TOURNAMENT_SURFACES)
    return lookup


def infer_surface_from_market(
    event: dict[str, Any],
    market: dict[str, Any],
    surface_lookup: dict[str, str],
) -> str | None:
    """Safely detect Hard/Clay/Grass from rules_primary tournament metadata, else return None.

    Uses strict word-boundary matching restricted to the tournament clause (never player
    names or substrings like ``'halle'`` inside ``'challenger'``).
    """
    rp = (market.get("rules_primary") or "").lower()
    ev_title = (event.get("title") or "").lower()

    # Direct tournament clause extraction ("in the 2026 ATP Challenger La Paz Round Of 32")
    clause_match = re.search(
        r"in the (?:20\d\d\s+)?(.+?)(?:\s+round|\s+quarterfinal|\s+semifinal|\s+final|\s+qualification|, then|$)",
        rp,
    )
    if clause_match:
        raw_tourney = clause_match.group(1).strip()
        if raw_tourney in surface_lookup:
            return surface_lookup[raw_tourney]
        stripped = _strip_tourney_prefix(raw_tourney)
        if stripped in surface_lookup:
            return surface_lookup[stripped]

        # Word-boundary fallback strictly inside the stripped tournament name
        for venue in sorted(surface_lookup, key=len, reverse=True):
            if len(venue) >= 5 and re.search(rf"(?<![a-z0-9]){re.escape(venue)}(?![a-z0-9])", stripped):
                return surface_lookup[venue]
        return None

    # Only if rules_primary had no "in the <tournament>" clause, check event title with word boundaries
    for venue in sorted(surface_lookup, key=len, reverse=True):
        if len(venue) >= 5 and re.search(rf"(?<![a-z0-9]){re.escape(venue)}(?![a-z0-9])", ev_title):
            return surface_lookup[venue]

    return None


def infer_best_of(tour: str, rules_primary: str) -> int:
    """ATP men's Grand Slam singles matches are best-of-5; all others are best-of-3."""
    if tour == "ATP":
        rp_low = (rules_primary or "").lower()
        if any(
            slam in rp_low
            for slam in ("australian open", "french open", "roland garros", "wimbledon", "us open")
        ):
            return 5
    return 3


def load_live_v3_engine(
    processed_path: Path = DEFAULT_FULL_PROCESSED_PATH,
    aliases_path: Path = DEFAULT_ALIASES_PATH,
    config: PaperTraderConfig | None = None,
) -> tuple[SurfaceEloModel, LogisticCalibrator, PlayerNameMatcher, dict[str, str], str]:
    """Load multi-tier history, warm up V3 Elo, fit calibration strictly on past matches, and build matcher."""
    cfg = config or PaperTraderConfig()
    if not processed_path.exists():
        tiers_mode = "all" if processed_path == DEFAULT_FULL_PROCESSED_PATH else "tour"
        matches, _ = build_dataset(tiers=tiers_mode, output_path=processed_path)
    else:
        matches = load_normalized_matches(processed_path)

    elo_cfg = EloConfig.v3_default()
    model = SurfaceEloModel(elo_cfg)
    has_tour = any(m.match_tier == "Tour" for m in matches)
    evaluated = model.evaluate_chronologically(
        matches, record_tiers=("Tour",) if has_tour else None
    )

    # Fit V3 calibration strictly on past non-walkover Tour matches (high box-score fidelity)
    train_slice = [
        e for e in evaluated if e.match.tourney_date >= cfg.cal_train_start and not e.match.is_walkover
    ]
    calibrator = LogisticCalibrator(
        feature_names=DEFAULT_V3_FEATURES,
        l2_reg=cfg.l2_reg,
        layoff_threshold_days=elo_cfg.layoff_threshold_days,
    ).fit(train_slice)

    roster: dict[str, set[str]] = {"ATP": set(), "WTA": set()}
    for m in matches:
        if m.tour in roster:
            roster[m.tour].add(m.winner)
            roster[m.tour].add(m.loser)

    matcher = PlayerNameMatcher(roster_by_tour=roster, aliases_path=aliases_path)
    surface_lookup = build_tournament_surface_lookup(matches)
    latest_date = max((m.match_date for m in matches), default="")
    return model, calibrator, matcher, surface_lookup, latest_date


# Backward-compatible alias for Milestone 4 callers
load_live_v2_engine = load_live_v3_engine


def predict_live_v3_probability(
    model: SurfaceEloModel,
    calibrator: LogisticCalibrator,
    elo_tour: str,
    player_a_elo_name: str,
    player_b_elo_name: str,
    surface: str,
    best_of: int,
    match_date: str,
    match_tier: str = "Tour",
) -> tuple[float, Any, Any]:
    """Generate a strictly pre-match calibrated V3 probability ``P(player_a wins)``."""
    pred = model.predict_match(
        tour=elo_tour,
        player_a=player_a_elo_name,
        player_b=player_b_elo_name,
        surface=surface,
        best_of=best_of,
        match_date=match_date,
        match_tier=match_tier,
    )
    ctx_a = pred.player_a_context
    ctx_b = pred.player_b_context

    dummy_match = NormalizedMatch(
        match_id="live",
        tour=elo_tour,
        match_tier=match_tier,
        tourney_date=match_date,
        match_date=match_date,
        tourney_id="live",
        tourney_name="live",
        round="R32",
        round_order=4,
        match_num=1,
        surface=surface,
        best_of=best_of,
        winner=player_a_elo_name,
        loser=player_b_elo_name,
        score="",
        is_retirement=False,
        is_walkover=False,
    )
    ev = EvaluatedMatch(
        match=dummy_match,
        prob_winner=pred.prob_a,
        prob_winner_bo3=pred.prob_a_bo3,
        winner_overall_elo=pred.player_a_overall_elo,
        loser_overall_elo=pred.player_b_overall_elo,
        winner_effective_elo=pred.player_a_effective_elo,
        loser_effective_elo=pred.player_b_effective_elo,
        winner_surface_matches=pred.player_a_surface_matches,
        loser_surface_matches=pred.player_b_surface_matches,
        elo_updated=False,
        raw_elo_prob_winner=pred.prob_a,
        winner_days_since_last=ctx_a.days_since_last if ctx_a else None,
        loser_days_since_last=ctx_b.days_since_last if ctx_b else None,
        winner_retired_last_1=ctx_a.retired_last_1 if ctx_a else False,
        loser_retired_last_1=ctx_b.retired_last_1 if ctx_b else False,
        winner_retired_last_2=ctx_a.retired_last_2 if ctx_a else False,
        loser_retired_last_2=ctx_b.retired_last_2 if ctx_b else False,
        winner_matches_last_7d=ctx_a.matches_last_7d if ctx_a else 0,
        loser_matches_last_7d=ctx_b.matches_last_7d if ctx_b else 0,
        winner_sets_last_7d=ctx_a.sets_last_7d if ctx_a else 0,
        loser_sets_last_7d=ctx_b.sets_last_7d if ctx_b else 0,
        winner_matches_last_14d=ctx_a.matches_last_14d if ctx_a else 0,
        loser_matches_last_14d=ctx_b.matches_last_14d if ctx_b else 0,
        winner_sets_last_14d=ctx_a.sets_last_14d if ctx_a else 0,
        loser_sets_last_14d=ctx_b.sets_last_14d if ctx_b else 0,
        winner_games_elo=ctx_a.games_elo if ctx_a else pred.player_a_overall_elo,
        loser_games_elo=ctx_b.games_elo if ctx_b else pred.player_b_overall_elo,
        winner_games_matches=ctx_a.games_matches if ctx_a else 0,
        loser_games_matches=ctx_b.games_matches if ctx_b else 0,
        winner_hold_rating=ctx_a.shrunk_hold_rating if ctx_a else 0.0,
        loser_hold_rating=ctx_b.shrunk_hold_rating if ctx_b else 0.0,
        winner_break_rating=ctx_a.shrunk_break_rating if ctx_a else 0.0,
        loser_break_rating=ctx_b.shrunk_break_rating if ctx_b else 0.0,
        winner_svpt_rating=ctx_a.shrunk_svpt_rating if ctx_a else 0.0,
        loser_svpt_rating=ctx_b.shrunk_svpt_rating if ctx_b else 0.0,
        winner_retpt_rating=ctx_a.shrunk_retpt_rating if ctx_a else 0.0,
        loser_retpt_rating=ctx_b.shrunk_retpt_rating if ctx_b else 0.0,
    )
    prob_v3 = calibrator.predict_prob_winner(ev)
    return prob_v3, ctx_a, ctx_b


# Backward-compatible alias for Milestone 4 callers
predict_live_v2_probability = predict_live_v3_probability


def _evaluate_coverage(
    res_a: MatchResult,
    res_b: MatchResult,
    model: SurfaceEloModel,
    elo_tour: str,
    surface: str | None,
    min_player_matches: int,
) -> tuple[str, list[str]]:
    """Determine explicit coverage status; never allow unrated or ambiguous players into trades."""
    unmatched: list[str] = []
    ambiguous = False
    for r in (res_a, res_b):
        if r.status == "ambiguous":
            ambiguous = True
            unmatched.append(f"{r.query} [ambiguous: {', '.join(r.candidates)}]")
        elif r.status != "matched":
            unmatched.append(r.query)

    if ambiguous:
        return "ambiguous_name", unmatched
    if unmatched:
        return "unrated_player", unmatched

    assert res_a.matched_name is not None and res_b.matched_name is not None
    snap_a = model.get_player_snapshot(elo_tour, res_a.matched_name)
    snap_b = model.get_player_snapshot(elo_tour, res_b.matched_name)
    if snap_a.overall_matches < min_player_matches or snap_b.overall_matches < min_player_matches:
        return "low_history", []

    if surface is None:
        return "unknown_surface", []

    return "matched", []


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def estimate_match_start_utc(market: dict[str, Any]) -> datetime | None:
    """Estimate scheduled match start UTC from Kalshi's tennis market timestamps.

    Kalshi sets ``expected_expiration_time`` and ``occurrence_datetime`` to
    ``scheduled_start + 3 hours`` (and ``latest_expiration_time`` to
    ``scheduled_start + 7 days``). Returns ``None`` when no timestamp is present.
    """
    for key in ("occurrence_datetime", "expected_expiration_time"):
        dt = _parse_iso_utc(market.get(key))
        if dt is not None:
            return dt - timedelta(hours=3)
    latest_dt = _parse_iso_utc(market.get("latest_expiration_time"))
    if latest_dt is not None:
        return latest_dt - timedelta(days=7)
    return None


def is_market_in_play_or_started(market: dict[str, Any], now_utc: datetime) -> bool:
    """Return True when a market has reached or passed its estimated scheduled start time."""
    est_start = estimate_match_start_utc(market)
    if est_start is None:
        return False
    return now_utc >= est_start


def run_scan(
    db_path: Path = DEFAULT_DB_PATH,
    config: PaperTraderConfig | None = None,
    client: KalshiPublicClient | None = None,
    model: SurfaceEloModel | None = None,
    calibrator: LogisticCalibrator | None = None,
    matcher: PlayerNameMatcher | None = None,
    surface_lookup: dict[str, str] | None = None,
    latest_hist_date: str | None = None,
    series_tickers: list[str] | None = None,
    include_doubles: bool = False,
    now_utc: datetime | None = None,
    scoreboard_path: Path | None = None,
) -> dict[str, Any]:
    """Scan live open Kalshi tennis markets, persist snapshots, and flag paper-trade candidates."""
    cfg = config or PaperTraderConfig()
    ts_dt = now_utc or datetime.now(timezone.utc)
    ts_str = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    scan_date_str = ts_dt.date().isoformat()

    if model is None or calibrator is None or matcher is None or surface_lookup is None:
        model, calibrator, matcher, surface_lookup, latest_hist_date = load_live_v3_engine(config=cfg)

    kalshi = client or KalshiPublicClient()
    try:
        snapshot = kalshi.scan_open_tennis_markets(
            series_tickers=series_tickers,
            include_doubles=include_doubles,
        )
    except requests.RequestException as exc:
        print(f"Warning: Could not connect to Kalshi public API ({exc}). Proceeding with 0 live snapshots.")
        snapshot = {
            "captured_at_utc": ts_str,
            "base_url": getattr(kalshi, "base_url", "https://external-api.kalshi.com/trade-api/v2"),
            "series": [],
            "events_by_series": {},
        }
    series_meta = {s["ticker"]: s for s in snapshot.get("series", [])}

    conn = init_db(db_path)
    coverage_counts: Counter[str] = Counter()
    unmatched_counter: Counter[str] = Counter()
    new_trades: list[dict[str, Any]] = []
    anti_trap_skips: Counter[str] = Counter()
    total_snapshots = 0

    try:
        for series_ticker, events in snapshot.get("events_by_series", {}).items():
            meta = series_meta.get(series_ticker, {})
            fee_type = str(meta.get("fee_type") or "quadratic")
            fee_mult = float(meta.get("fee_multiplier") if meta.get("fee_multiplier") is not None else 1.0)
            maker_mult = fee_mult if fee_type == "quadratic_with_maker_fees" else 0.0
            display_tour, elo_tour = infer_tour_and_elo_pool(series_ticker)
            match_tier = infer_match_tier(display_tour)

            for event in events:
                event_ticker = str(event.get("event_ticker") or "")
                for market in event.get("markets") or []:
                    if (market.get("status") or "").lower() not in ("active", "open"):
                        continue

                    market_ticker = str(market.get("ticker") or "")
                    player_a, player_b = extract_players_from_event_market(event, market)
                    surface = infer_surface_from_market(event, market, surface_lookup)
                    yes_bid = _parse_dollars(market, "yes_bid_dollars", "yes_bid")
                    yes_ask = _parse_dollars(market, "yes_ask_dollars", "yes_ask")
                    spread = (
                        round(yes_ask - yes_bid, 4)
                        if yes_bid is not None and yes_ask is not None
                        else None
                    )
                    volume = _parse_volume(market)
                    open_interest = _parse_open_interest(market)
                    ask_size = _parse_book_size(market, "yes_ask_size_fp")
                    bid_size = _parse_book_size(market, "yes_bid_size_fp")
                    rules_primary = str(market.get("rules_primary") or "")
                    rules_secondary = str(market.get("rules_secondary") or "")

                    res_a = matcher.match(player_a, elo_tour)
                    res_b = matcher.match(player_b, elo_tour)
                    coverage_status, unmatched_list = _evaluate_coverage(
                        res_a=res_a,
                        res_b=res_b,
                        model=model,
                        elo_tour=elo_tour,
                        surface=surface,
                        min_player_matches=cfg.min_player_matches,
                    )
                    coverage_counts[coverage_status] += 1
                    for u_name in unmatched_list:
                        unmatched_counter[f"[{elo_tour}] {u_name}"] += 1

                    model_prob_v2: float | None = None
                    edge_taker: float | None = None
                    edge_maker: float | None = None
                    ctx_a = None

                    if coverage_status == "matched":
                        assert res_a.matched_name and res_b.matched_name and surface
                        best_of = infer_best_of(display_tour, rules_primary)
                        model_prob_v2, ctx_a, _ = predict_live_v3_probability(
                            model=model,
                            calibrator=calibrator,
                            elo_tour=elo_tour,
                            player_a_elo_name=res_a.matched_name,
                            player_b_elo_name=res_b.matched_name,
                            surface=surface,
                            best_of=best_of,
                            match_date=scan_date_str,
                            match_tier=match_tier,
                        )
                        if yes_ask is not None and 0.01 <= yes_ask <= 0.99:
                            edge_taker = expected_value_per_contract(
                                win_prob=model_prob_v2,
                                price=yes_ask,
                                contracts=cfg.contracts,
                                order_type="taker",
                                multiplier=fee_mult,
                            )
                        if yes_bid is not None and 0.01 <= yes_bid <= 0.99:
                            edge_maker = expected_value_per_contract(
                                win_prob=model_prob_v2,
                                price=yes_bid,
                                contracts=cfg.contracts,
                                order_type="maker",
                                multiplier=maker_mult,
                            )

                    cur = conn.execute(
                        """
                        INSERT INTO market_snapshots (
                            timestamp_utc, series_ticker, event_ticker, market_ticker, tour,
                            player_a, player_b, surface, yes_bid, yes_ask, spread, volume,
                            open_interest, fee_type, fee_multiplier, model_prob_v2,
                            edge_taker, edge_maker, coverage_status, unmatched_players,
                            rules_primary, rules_secondary
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            ts_str,
                            series_ticker,
                            event_ticker,
                            market_ticker,
                            display_tour,
                            player_a,
                            player_b,
                            surface,
                            yes_bid,
                            yes_ask,
                            spread,
                            volume,
                            open_interest,
                            fee_type,
                            fee_mult,
                            model_prob_v2,
                            edge_taker,
                            edge_maker,
                            coverage_status,
                            json.dumps(unmatched_list),
                            rules_primary,
                            rules_secondary,
                        ),
                    )
                    snapshot_id = cur.lastrowid
                    total_snapshots += 1

                    if coverage_status != "matched" or model_prob_v2 is None or surface is None:
                        continue

                    # Pre-match guard: never generate new paper trades once scheduled start has passed
                    if is_market_in_play_or_started(market, ts_dt):
                        anti_trap_skips["in_play_or_started"] += 1
                        continue

                    # Liquidity & spread safety gate (strictly non-zero book, tight spread)
                    if (
                        yes_bid is None
                        or yes_ask is None
                        or spread is None
                        or not (0.01 <= yes_bid < yes_ask <= 0.99)
                        or spread > cfg.max_spread
                    ):
                        anti_trap_skips["spread_or_empty_book"] += 1
                        continue

                    market_mid = 0.5 * (yes_bid + yes_ask)

                    # Milestone 3 anti-trap gates
                    if abs(model_prob_v2 - market_mid) > cfg.max_disagreement:
                        anti_trap_skips["max_disagreement"] += 1
                        continue
                    if cfg.skip_recent_retirement and ctx_a is not None and ctx_a.retired_last_2:
                        anti_trap_skips["recent_retirement"] += 1
                        continue
                    if (
                        ctx_a is not None
                        and ctx_a.days_since_last is not None
                        and ctx_a.days_since_last > cfg.max_layoff_days
                    ):
                        anti_trap_skips["long_layoff"] += 1
                        continue

                    # Evaluate hypothetical TAKER and MAKER paper entries separately
                    for otype, entry_p, edge_val, mult, book_sz in (
                        ("taker", yes_ask, edge_taker, fee_mult, ask_size),
                        ("maker", yes_bid, edge_maker, maker_mult, bid_size),
                    ):
                        if edge_val is None or edge_val < cfg.edge_threshold:
                            continue
                        if book_sz is not None and book_sz <= 0:
                            anti_trap_skips[f"zero_{otype}_size"] += 1
                            continue

                        exists = conn.execute(
                            "SELECT 1 FROM paper_trades WHERE market_ticker = ? AND order_type = ?",
                            (market_ticker, otype),
                        ).fetchone()
                        if exists:
                            continue

                        fee_dollars = order_fee(
                            contracts=cfg.contracts,
                            price=entry_p,
                            order_type=otype,
                            multiplier=mult,
                        )
                        t_cur = conn.execute(
                            """
                            INSERT INTO paper_trades (
                                created_at_utc, snapshot_id, series_ticker, event_ticker,
                                market_ticker, tour, player_a, player_b, surface, order_type,
                                contracts, entry_price, market_mid_prob, fee_multiplier,
                                entry_fee, model_prob_v2, expected_edge_per_contract,
                                scout_status, scout_notes, status
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', '', 'open')
                            """,
                            (
                                ts_str,
                                snapshot_id,
                                series_ticker,
                                event_ticker,
                                market_ticker,
                                display_tour,
                                player_a,
                                player_b,
                                surface,
                                otype,
                                cfg.contracts,
                                entry_p,
                                market_mid,
                                mult,
                                fee_dollars,
                                model_prob_v2,
                                edge_val,
                            ),
                        )
                        new_trades.append(
                            {
                                "trade_id": t_cur.lastrowid,
                                "market_ticker": market_ticker,
                                "tour": display_tour,
                                "player_a": player_a,
                                "player_b": player_b,
                                "surface": surface,
                                "order_type": otype,
                                "entry_price": entry_p,
                                "entry_fee": fee_dollars,
                                "model_prob_v2": model_prob_v2,
                                "market_mid_prob": market_mid,
                                "edge_per_contract": edge_val,
                            }
                        )

        conn.commit()
        target_sb = scoreboard_path or (DEFAULT_SCOREBOARD_PATH if db_path == DEFAULT_DB_PATH else None)
        if target_sb is not None:
            report_md, _ = generate_live_scoreboard_markdown(conn, now_utc_str=ts_str)
            target_sb.parent.mkdir(parents=True, exist_ok=True)
            target_sb.write_text(report_md, encoding="utf-8")
    finally:
        conn.close()

    staleness_days = None
    if latest_hist_date:
        try:
            staleness_days = max(0, (ts_dt.date() - date.fromisoformat(latest_hist_date)).days)
        except ValueError:
            staleness_days = None

    return {
        "timestamp_utc": ts_str,
        "db_path": str(db_path),
        "total_snapshots": total_snapshots,
        "coverage_counts": dict(coverage_counts),
        "new_trades": new_trades,
        "anti_trap_skips": dict(anti_trap_skips),
        "top_unmatched": unmatched_counter.most_common(15),
        "latest_hist_date": latest_hist_date,
        "staleness_days": staleness_days,
    }


def _parse_settlement(market_data: dict[str, Any], fallback_entry_price: float | None = None) -> tuple[bool, str, str, float | None]:
    """Determine if a Kalshi market is settled and extract exact settlement price.

    Returns:
        ``(is_settled, trade_status ['settled'|'void'], kalshi_result, settlement_value)``
    """
    status = str(market_data.get("status") or "").lower()
    result = str(market_data.get("result") or "").lower()
    raw_sv = market_data.get("settlement_value_dollars")

    is_done = status in ("finalized", "settled", "determined", "closed") and (
        result in ("yes", "no", "scalar", "void") or raw_sv not in (None, "")
    )
    if not is_done and status in ("finalized", "settled"):
        is_done = True

    if not is_done:
        return False, "open", "", None

    if result == "void":
        return True, "void", "void", fallback_entry_price

    if raw_sv not in (None, ""):
        sv = float(raw_sv)
        res_label = result or ("yes" if sv >= 0.999 else ("no" if sv <= 0.001 else "scalar"))
        return True, "settled", res_label, sv

    if result == "yes":
        return True, "settled", "yes", 1.0
    if result == "no":
        return True, "settled", "no", 0.0

    return False, "open", "", None


def _last_pre_settlement_prob(conn: sqlite3.Connection, market_ticker: str, fallback: float) -> float:
    """Return the most recent pre-settlement Kalshi bid/ask midpoint stored in market_snapshots."""
    row = conn.execute(
        """
        SELECT yes_bid, yes_ask
        FROM market_snapshots
        WHERE market_ticker = ?
          AND settled_status IS NULL
          AND yes_bid IS NOT NULL AND yes_ask IS NOT NULL
          AND yes_bid > 0 AND yes_ask < 1 AND yes_bid < yes_ask
        ORDER BY timestamp_utc DESC, snapshot_id DESC
        LIMIT 1
        """,
        (market_ticker,),
    ).fetchone()
    if row is not None:
        return 0.5 * (float(row["yes_bid"]) + float(row["yes_ask"]))
    return fallback


def _brier(pairs: list[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def generate_live_scoreboard_markdown(
    conn: sqlite3.Connection,
    now_utc_str: str,
) -> tuple[str, dict[str, Any]]:
    """Build ``reports/live_scoreboard.md`` comparing Raw V2, V2+Scout, and Kalshi's own price."""
    settled_trades = conn.execute(
        "SELECT * FROM paper_trades WHERE status IN ('settled', 'void') ORDER BY settled_at_utc, trade_id"
    ).fetchall()
    open_trades = conn.execute(
        "SELECT * FROM paper_trades WHERE status = 'open' ORDER BY created_at_utc, trade_id"
    ).fetchall()
    snap_summary = conn.execute(
        """
        SELECT COUNT(*) AS total,
               SUM(CASE WHEN coverage_status = 'matched' THEN 1 ELSE 0 END) AS matched,
               SUM(CASE WHEN settled_status IS NOT NULL THEN 1 ELSE 0 END) AS settled
        FROM market_snapshots
        """
    ).fetchone()

    # Binary settled trades (settlement_value in {0.0, 1.0}; deduplicated per market_ticker for Brier)
    binary_by_ticker: dict[str, sqlite3.Row] = {}
    for row in settled_trades:
        if row["status"] == "settled" and row["settlement_value"] in (0.0, 1.0):
            binary_by_ticker.setdefault(row["market_ticker"], row)

    raw_v2_pairs: list[tuple[float, float]] = []
    scout_pairs: list[tuple[float, float]] = []
    kalshi_pairs: list[tuple[float, float]] = []

    for row in binary_by_ticker.values():
        y = float(row["settlement_value"])
        p_v2 = float(row["model_prob_v2"])
        p_kalshi = float(row["kalshi_closing_prob"] if row["kalshi_closing_prob"] is not None else row["market_mid_prob"])
        raw_v2_pairs.append((p_v2, y))
        kalshi_pairs.append((p_kalshi, y))

        if row["scout_status"] != "skip":
            p_scout = float(row["scout_adjusted_prob"]) if row["scout_adjusted_prob"] is not None else p_v2
            scout_pairs.append((p_scout, y))

    # Also compute Brier across ALL settled matched snapshots (deduped by latest pre-settlement per ticker)
    snap_settled_rows = conn.execute(
        """
        SELECT market_ticker, model_prob_v2, yes_bid, yes_ask, settlement_value
        FROM market_snapshots
        WHERE coverage_status = 'matched'
          AND model_prob_v2 IS NOT NULL
          AND settlement_value IN (0.0, 1.0)
        ORDER BY timestamp_utc DESC, snapshot_id DESC
        """
    ).fetchall()
    snap_v2_pairs: list[tuple[float, float]] = []
    snap_kalshi_pairs: list[tuple[float, float]] = []
    seen_snap_tickers: set[str] = set()
    for srow in snap_settled_rows:
        tk = srow["market_ticker"]
        if tk in seen_snap_tickers:
            continue
        seen_snap_tickers.add(tk)
        y = float(srow["settlement_value"])
        snap_v2_pairs.append((float(srow["model_prob_v2"]), y))
        if srow["yes_bid"] is not None and srow["yes_ask"] is not None:
            snap_kalshi_pairs.append((0.5 * (float(srow["yes_bid"]) + float(srow["yes_ask"])), y))

    brier_raw_v2 = _brier(raw_v2_pairs)
    brier_scout = _brier(scout_pairs)
    brier_kalshi = _brier(kalshi_pairs)

    def summarize_pnl(rows: list[sqlite3.Row]) -> dict[str, float]:
        n = len(rows)
        wins = sum(1 for r in rows if r["status"] == "settled" and r["settlement_value"] == 1.0)
        resolved_bin = sum(1 for r in rows if r["status"] == "settled" and r["settlement_value"] in (0.0, 1.0))
        gross = sum(float(r["gross_pnl"] or 0.0) for r in rows)
        fees = sum(float(r["entry_fee"] or 0.0) for r in rows if r["status"] != "void")
        net = sum(float(r["net_pnl"] or 0.0) for r in rows)
        risked = sum(int(r["contracts"]) * float(r["entry_price"]) + float(r["entry_fee"] or 0.0) for r in rows)
        return {
            "count": n,
            "win_rate": (wins / resolved_bin) if resolved_bin > 0 else 0.0,
            "gross": gross,
            "fees": fees,
            "net": net,
            "roi": (net / risked) if risked > 0 else 0.0,
        }

    taker_all = summarize_pnl([r for r in settled_trades if r["order_type"] == "taker"])
    maker_all = summarize_pnl([r for r in settled_trades if r["order_type"] == "maker"])
    taker_scout = summarize_pnl(
        [r for r in settled_trades if r["order_type"] == "taker" and r["scout_status"] != "skip"]
    )
    maker_scout = summarize_pnl(
        [r for r in settled_trades if r["order_type"] == "maker" and r["scout_status"] != "skip"]
    )

    def _fmt_brier(val: float | None) -> str:
        return f"{val:.4f}" if val is not None else "N/A (0 settled)"

    def _fmt_d(val: float, signed: bool = False) -> str:
        if val < 0:
            return f"-${abs(val):,.2f}"
        if signed and val > 0:
            return f"+${val:,.2f}"
        return f"${val:,.2f}"

    lines = [
        "# Live Paper-Trading Scoreboard — Kalshi Tennis Lab",
        "",
        f"*Updated UTC: {now_utc_str} | Strictly paper-trading ledger (`ledger/paper_trades.db`).*",
        "",
        "## 1. Running Probability Accuracy (Brier Score — Lower Is Better)",
        "",
        "| Forecaster (Settled Binary Paper-Traded Markets) | Settled Markets | Brier Score |",
        "| :--- | ---: | ---: |",
        f"| 1. Raw V3 Calibrated Elo | {len(raw_v2_pairs):,} | {_fmt_brier(brier_raw_v2)} |",
        f"| 2. V3 Elo + Context Scout (excl. `skip`) | {len(scout_pairs):,} | {_fmt_brier(brier_scout)} |",
        f"| 3. Kalshi Pre-Settlement Price | {len(kalshi_pairs):,} | {_fmt_brier(brier_kalshi)} |",
        "",
        f"- **All settled matched snapshots (N={len(snap_v2_pairs):,}):** "
        f"Raw V3 Elo Brier = `{_fmt_brier(_brier(snap_v2_pairs))}` | "
        f"Kalshi Market Brier = `{_fmt_brier(_brier(snap_kalshi_pairs))}`.",
        f"- **Snapshot database totals:** {int(snap_summary['total'] or 0):,} snapshots logged "
        f"({int(snap_summary['matched'] or 0):,} matched to Elo DB, {int(snap_summary['settled'] or 0):,} settled).",
        "",
        "## 2. Simulated Paper-Trading P&L (Exact `src/fees.py` Fees)",
        "",
        "| Book / Filter | Settled Trades | Win Rate | Gross P&L | Kalshi Fees | Net P&L | ROI |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Taker (All Logged) | {int(taker_all['count']):,} | {taker_all['win_rate']:.2%} | "
        f"{_fmt_d(taker_all['gross'], True)} | {_fmt_d(taker_all['fees'])} | **{_fmt_d(taker_all['net'], True)}** | {taker_all['roi']:+.2%} |",
        f"| Taker (Scout Active — excl. `skip`) | {int(taker_scout['count']):,} | {taker_scout['win_rate']:.2%} | "
        f"{_fmt_d(taker_scout['gross'], True)} | {_fmt_d(taker_scout['fees'])} | **{_fmt_d(taker_scout['net'], True)}** | {taker_scout['roi']:+.2%} |",
        f"| Maker (All Logged, 100% fill ref) | {int(maker_all['count']):,} | {maker_all['win_rate']:.2%} | "
        f"{_fmt_d(maker_all['gross'], True)} | {_fmt_d(maker_all['fees'])} | **{_fmt_d(maker_all['net'], True)}** | {maker_all['roi']:+.2%} |",
        f"| Maker (Scout Active — excl. `skip`) | {int(maker_scout['count']):,} | {maker_scout['win_rate']:.2%} | "
        f"{_fmt_d(maker_scout['gross'], True)} | {_fmt_d(maker_scout['fees'])} | **{_fmt_d(maker_scout['net'], True)}** | {maker_scout['roi']:+.2%} |",
        "",
        "## 3. Open Paper Positions & Scout Queue",
        "",
        f"- Currently open paper trades: **{len(open_trades):,}** "
        f"(pending Context Scout review: **{sum(1 for r in open_trades if r['scout_status'] == 'pending'):,}**).",
        "",
    ]

    if open_trades:
        lines.append("| Trade ID | Ticker | Match (`Yes` Side) | Order | Entry | Model V3 | Edge/c | Scout |")
        lines.append("| ---: | :--- | :--- | :---: | ---: | ---: | ---: | :---: |")
        for r in open_trades[:25]:
            lines.append(
                f"| {r['trade_id']} | `{r['market_ticker']}` | {r['player_a']} vs {r['player_b']} | "
                f"{r['order_type']} | ${float(r['entry_price']):.2f} | {float(r['model_prob_v2']):.1%} | "
                f"${float(r['expected_edge_per_contract']):+.3f} | `{r['scout_status']}` |"
            )
        lines.append("")

    metrics = {
        "settled_trades": len(settled_trades),
        "open_trades": len(open_trades),
        "brier_raw_v2": brier_raw_v2,
        "brier_scout": brier_scout,
        "brier_kalshi": brier_kalshi,
        "taker_all": taker_all,
        "maker_all": maker_all,
        "taker_scout": taker_scout,
        "maker_scout": maker_scout,
    }
    return "\n".join(lines), metrics


def run_settle(
    db_path: Path = DEFAULT_DB_PATH,
    scoreboard_path: Path = DEFAULT_SCOREBOARD_PATH,
    client: KalshiPublicClient | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Query Kalshi public API for settled markets in our DB, grade trades, and update scoreboard."""
    ts_str = (now_utc or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    kalshi = client or KalshiPublicClient()
    conn = init_db(db_path)

    newly_settled_trades = 0
    newly_settled_snapshots = 0

    try:
        open_trade_tickers = {
            row["market_ticker"]
            for row in conn.execute("SELECT DISTINCT market_ticker FROM paper_trades WHERE status = 'open'").fetchall()
        }
        unsettled_snap_tickers = {
            row["market_ticker"]
            for row in conn.execute(
                "SELECT DISTINCT market_ticker FROM market_snapshots WHERE settled_status IS NULL"
            ).fetchall()
        }
        tickers_to_check = sorted(open_trade_tickers | unsettled_snap_tickers)

        for ticker in tickers_to_check:
            try:
                mkt = kalshi.fetch_market(ticker)
            except Exception:
                continue

            is_done, trade_status, k_result, sv = _parse_settlement(mkt)
            if not is_done:
                continue

            # Compute leak-free pre-settlement Kalshi midpoint BEFORE marking snapshots settled
            closing_prob = _last_pre_settlement_prob(conn, ticker, fallback=0.5)

            # Update unsettled snapshots for this ticker
            snap_cur = conn.execute(
                """
                UPDATE market_snapshots
                SET settled_status = ?, settlement_value = ?, settled_at_utc = ?
                WHERE market_ticker = ? AND settled_status IS NULL
                """,
                (str(mkt.get("status") or trade_status), sv, ts_str, ticker),
            )
            newly_settled_snapshots += snap_cur.rowcount

            # Grade open paper trades on this ticker
            open_rows = conn.execute(
                "SELECT * FROM paper_trades WHERE market_ticker = ? AND status = 'open'",
                (ticker,),
            ).fetchall()
            for tr in open_rows:
                entry_p = float(tr["entry_price"])
                contracts = int(tr["contracts"])
                fee = float(tr["entry_fee"])
                mkt_close = _last_pre_settlement_prob(
                    conn, ticker, fallback=float(tr["market_mid_prob"])
                )

                if trade_status == "void":
                    settle_val = entry_p
                    gross_pnl = 0.0
                    net_pnl = 0.0
                else:
                    assert sv is not None
                    settle_val = sv
                    gross_pnl = contracts * (settle_val - entry_p)
                    net_pnl = gross_pnl - fee

                conn.execute(
                    """
                    UPDATE paper_trades
                    SET status = ?, kalshi_result = ?, kalshi_closing_prob = ?,
                        settlement_value = ?, gross_pnl = ?, net_pnl = ?, settled_at_utc = ?
                    WHERE trade_id = ?
                    """,
                    (
                        trade_status,
                        k_result,
                        mkt_close if mkt_close is not None else closing_prob,
                        settle_val,
                        gross_pnl,
                        net_pnl,
                        ts_str,
                        tr["trade_id"],
                    ),
                )
                newly_settled_trades += 1

        conn.commit()
        report_md, metrics = generate_live_scoreboard_markdown(conn, now_utc_str=ts_str)
    finally:
        conn.close()

    scoreboard_path.parent.mkdir(parents=True, exist_ok=True)
    scoreboard_path.write_text(report_md, encoding="utf-8")

    return {
        "timestamp_utc": ts_str,
        "checked_tickers": len(tickers_to_check),
        "newly_settled_trades": newly_settled_trades,
        "newly_settled_snapshots": newly_settled_snapshots,
        "scoreboard_path": str(scoreboard_path),
        "metrics": metrics,
    }


def update_scout_verdict(
    trade_id: int,
    status: str,
    notes: str = "",
    adjusted_prob: float | None = None,
    db_path: Path = DEFAULT_DB_PATH,
    scoreboard_path: Path | None = None,
) -> dict[str, Any]:
    """Record a Context Scout verdict (``confirm`` / ``downgrade`` / ``skip``) on a paper trade."""
    status_low = status.strip().lower()
    if status_low not in VALID_SCOUT_STATUSES:
        raise ValueError(f"scout_status must be one of {VALID_SCOUT_STATUSES}, got {status!r}.")
    if adjusted_prob is not None and not (0.0 <= adjusted_prob <= 1.0):
        raise ValueError(f"adjusted_prob must be between 0.0 and 1.0, got {adjusted_prob!r}.")

    conn = init_db(db_path)
    try:
        cur = conn.execute(
            """
            UPDATE paper_trades
            SET scout_status = ?, scout_notes = ?, scout_adjusted_prob = ?
            WHERE trade_id = ?
            """,
            (status_low, notes.strip(), adjusted_prob, trade_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            raise ValueError(f"No paper trade found with trade_id={trade_id}.")
        row = conn.execute("SELECT * FROM paper_trades WHERE trade_id = ?", (trade_id,)).fetchone()
        target_sb = scoreboard_path or (DEFAULT_SCOREBOARD_PATH if db_path == DEFAULT_DB_PATH else None)
        if target_sb is not None:
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            report_md, _ = generate_live_scoreboard_markdown(conn, now_utc_str=now_str)
            target_sb.parent.mkdir(parents=True, exist_ok=True)
            target_sb.write_text(report_md, encoding="utf-8")
        return dict(row)
    finally:
        conn.close()


def list_pending_trades(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all open paper trades waiting for Context Scout review."""
    conn = init_db(db_path)
    try:
        rows = conn.execute(
            """
            SELECT trade_id, created_at_utc, series_ticker, market_ticker, tour,
                   player_a, player_b, surface, order_type, contracts, entry_price,
                   market_mid_prob, model_prob_v2, expected_edge_per_contract, scout_status
            FROM paper_trades
            WHERE status = 'open' AND scout_status = 'pending'
            ORDER BY trade_id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _print_scan_summary(result: dict[str, Any]) -> None:
    print(f"Kalshi Paper-Trader Live Scan (UTC: {result['timestamp_utc']})")
    print("=" * 84)
    print(f"SQLite Ledger: {result['db_path']}")
    print(f"Snapshots saved this run: {result['total_snapshots']}")
    if result.get("latest_hist_date"):
        stale = result.get("staleness_days")
        stale_note = f" ({stale} days behind today — refresh data_loader when newer tour CSVs publish)" if stale and stale > 30 else ""
        print(f"Historical Elo DB latest match: {result['latest_hist_date']}{stale_note}")
    print("Coverage breakdown:")
    for status, cnt in sorted(result["coverage_counts"].items()):
        print(f"  - {status:<20}: {cnt}")

    if result["anti_trap_skips"]:
        print("Matched markets filtered out by safety/anti-trap gates:")
        for reason, cnt in sorted(result["anti_trap_skips"].items()):
            print(f"  - {reason:<24}: {cnt}")

    trades = result["new_trades"]
    print(f"\nNew candidate paper trades logged: {len(trades)}")
    for t in trades:
        print(
            f"  [#{t['trade_id']}] {t['market_ticker']} | {t['player_a']} vs {t['player_b']} ({t['surface']}) | "
            f"{t['order_type'].upper()} @ ${t['entry_price']:.2f} (fee ${t['entry_fee']:.2f}) | "
            f"V3={t['model_prob_v2']:.1%} vs Mid={t['market_mid_prob']:.1%} | Edge=${t['edge_per_contract']:+.3f}/c"
        )

    if result["top_unmatched"]:
        print("\nTop unmatched / ambiguous players (add main-tour aliases to data/processed/player_aliases.json):")
        for name, cnt in result["top_unmatched"][:10]:
            print(f"  - {name} ({cnt} markets)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strictly paper-trading Kalshi tennis scanner, SQLite ledger, and settlement grader."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scan", action="store_true", help="Fetch live Kalshi tennis markets, save snapshots, and flag paper trades.")
    mode.add_argument("--settle", action="store_true", help="Check Kalshi public API for settled markets, grade P&L/Brier, and update live scoreboard.")
    mode.add_argument("--list-pending", action="store_true", help="List open paper trades awaiting Context Scout review.")
    mode.add_argument("--update-scout", action="store_true", help="Record a Context Scout verdict on a paper trade.")

    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite ledger path (default: ledger/paper_trades.db).")
    parser.add_argument("--scoreboard", type=Path, default=DEFAULT_SCOREBOARD_PATH, help="Live scoreboard Markdown path.")
    parser.add_argument("--contracts", type=int, default=10, help="Paper contracts per trade (default: 10).")
    parser.add_argument("--edge-threshold", type=float, default=0.03, help="Minimum net EV per contract (default: 0.03).")
    parser.add_argument("--max-spread", type=float, default=0.04, help="Maximum bid/ask spread allowed (default: 0.04).")
    parser.add_argument("--max-disagreement", type=float, default=0.15, help="Max |model - market| cap (default: 0.15).")
    parser.add_argument("--min-matches", type=int, default=10, help="Min prior Elo matches per player (default: 10).")
    parser.add_argument("--series", nargs="+", default=None, help="Optional subset of Kalshi series tickers to scan.")
    parser.add_argument("--include-doubles", action="store_true", help="Include doubles tennis series during --scan.")

    # Flags for --update-scout
    parser.add_argument("--trade-id", type=int, help="Trade ID to update (with --update-scout).")
    parser.add_argument("--status", choices=VALID_SCOUT_STATUSES, help="Scout verdict: confirm, downgrade, or skip.")
    parser.add_argument("--notes", default="", help="Concise scouting rationale.")
    parser.add_argument("--adjusted-prob", type=float, default=None, help="Optional scout-adjusted win probability [0, 1].")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.scan:
        cfg = PaperTraderConfig(
            contracts=args.contracts,
            edge_threshold=args.edge_threshold,
            max_spread=args.max_spread,
            max_disagreement=args.max_disagreement,
            min_player_matches=args.min_matches,
        )
        result = run_scan(
            db_path=args.db,
            config=cfg,
            series_tickers=args.series,
            include_doubles=args.include_doubles,
            scoreboard_path=args.scoreboard,
        )
        _print_scan_summary(result)
        return 0

    if args.settle:
        result = run_settle(db_path=args.db, scoreboard_path=args.scoreboard)
        m = result["metrics"]
        print(f"Settlement check complete (UTC: {result['timestamp_utc']})")
        print(f"  Tickers checked: {result['checked_tickers']}")
        print(
            f"  Newly settled: {result['newly_settled_trades']} trades, "
            f"{result['newly_settled_snapshots']} snapshots"
        )
        print(f"  Scoreboard updated: {result['scoreboard_path']}")
        print(
            f"  Running Brier -> Raw V3: {m['brier_raw_v2']} | "
            f"V3+Scout: {m['brier_scout']} | Kalshi: {m['brier_kalshi']}"
        )
        return 0

    if args.list_pending:
        pending = list_pending_trades(db_path=args.db)
        print(json.dumps(pending, indent=2))
        return 0

    if args.update_scout:
        if args.trade_id is None or args.status is None:
            raise SystemExit("--update-scout requires both --trade-id and --status.")
        updated = update_scout_verdict(
            trade_id=args.trade_id,
            status=args.status,
            notes=args.notes,
            adjusted_prob=args.adjusted_prob,
            db_path=args.db,
            scoreboard_path=args.scoreboard,
        )
        print(
            f"Updated trade #{updated['trade_id']} ({updated['market_ticker']}): "
            f"scout_status={updated['scout_status']}, adjusted_prob={updated['scout_adjusted_prob']}"
        )
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
