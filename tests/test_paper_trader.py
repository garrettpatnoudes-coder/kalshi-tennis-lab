"""Offline SQLite snapshot, anti-trap, Context Scout, and mocked settlement tests."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from src.elo_model import EloConfig, LogisticCalibrator, SurfaceEloModel
from src.fees import maker_fee, taker_fee
from src.paper_trader import (
    PaperTraderConfig,
    list_pending_trades,
    run_scan,
    run_settle,
    update_scout_verdict,
)
from src.player_matcher import PlayerNameMatcher


class _FakeKalshiClient:
    """Deterministic mock of KalshiPublicClient for offline scan & settlement tests."""

    def __init__(self, open_snapshot: dict[str, Any], settled_by_ticker: dict[str, dict[str, Any]] | None = None) -> None:
        self._open_snapshot = open_snapshot
        self._settled = settled_by_ticker or {}

    def scan_open_tennis_markets(
        self,
        series_tickers: list[str] | None = None,
        include_doubles: bool = False,
    ) -> dict[str, Any]:
        return self._open_snapshot

    def fetch_market(self, ticker: str) -> dict[str, Any]:
        if ticker in self._settled:
            return self._settled[ticker]
        return {"ticker": ticker, "status": "active", "result": "", "settlement_value_dollars": None}


def _build_trained_engine() -> tuple[SurfaceEloModel, LogisticCalibrator, PlayerNameMatcher, dict[str, str]]:
    """Build a small deterministic V2 Elo model + calibrator + matcher with known ratings."""
    model = SurfaceEloModel(EloConfig.v2_default())

    # Give Strong Player 15 wins on Hard (recent date 2026-12-05 -> 9 days before scan)
    for i in range(15):
        model.update_match(
            "ATP",
            winner="Sinner J.",
            loser=f"TourOpp {i}",
            surface="Hard",
            match_date="2026-12-05",
            score="6-3 6-4",
        )
    # Give Solid Opponent 12 matches (9 wins, 3 losses) so Elo gap vs Sinner is ~150-200 (~75% V2 prob)
    for i in range(12):
        w, l = ("Fritz T.", f"MidOpp {i}") if i < 9 else (f"MidOpp {i}", "Fritz T.")
        model.update_match(
            "ATP",
            winner=w,
            loser=l,
            surface="Hard",
            match_date="2026-12-06",
            score="6-4 6-4",
        )
    # Give Injured Player 12 matches ending with a recent retirement
    for i in range(11):
        model.update_match(
            "ATP",
            winner="Injured P.",
            loser=f"InjOpp {i}",
            surface="Hard",
            match_date="2026-12-01",
            score="6-4 6-4",
        )
    model.update_match(
        "ATP",
        winner="Fritz T.",
        loser="Injured P.",
        surface="Hard",
        is_retirement=True,
        match_date="2026-12-07",
        score="6-4 2-1 RET",
    )
    # Give Layoff Player 12 wins but last played 166 days before scan (>75d)
    for i in range(12):
        model.update_match(
            "ATP",
            winner="Rusty R.",
            loser=f"RustOpp {i}",
            surface="Hard",
            match_date="2026-07-01",
            score="6-3 6-4",
        )
    # Give Rookie Player only 3 matches (< min_player_matches=10)
    for i in range(3):
        model.update_match(
            "ATP",
            winner="Rookie K.",
            loser=f"RkOpp {i}",
            surface="Hard",
            match_date="2026-12-08",
            score="6-4 6-4",
        )

    # Create a simple deterministic Platt calibrator with known slope on overall_elo_diff
    cal = LogisticCalibrator(feature_names=("overall_elo_diff",), l2_reg=1.0)
    cal.weights = {"overall_elo_diff": 1.6}
    cal.fitted = True

    roster = {
        "ATP": ["Sinner J.", "Fritz T.", "Injured P.", "Rusty R.", "Rookie K."],
        "WTA": [],
    }
    matcher = PlayerNameMatcher(roster_by_tour=roster, aliases_path=None)
    surface_lookup = {"indian wells": "Hard", "miami": "Hard", "nonthaburi": "Hard"}
    return model, cal, matcher, surface_lookup


def _make_open_snapshot() -> dict[str, Any]:
    return {
        "captured_at_utc": "2026-12-14T10:00:00Z",
        "base_url": "https://external-api.kalshi.com/trade-api/v2",
        "series": [
            {
                "ticker": "KXATPMATCH",
                "title": "ATP Singles Match",
                "fee_type": "quadratic_with_maker_fees",
                "fee_multiplier": 1,
            },
            {
                "ticker": "KXITFMATCH",
                "title": "ITF Men's Singles Match",
                "fee_type": "quadratic",
                "fee_multiplier": 1,
            },
        ],
        "events_by_series": {
            "KXATPMATCH": [
                # 1. Clean qualifying trade: Sinner vs Fritz on Hard (V2 ~0.73 vs mid 0.63 -> diff ~0.10 <= 0.15, edge > 0.03)
                {
                    "event_ticker": "KXATPMATCH-26DEC14SINFRI",
                    "title": "Sinner vs Fritz",
                    "markets": [
                        {
                            "ticker": "KXATPMATCH-26DEC14SINFRI-SIN",
                            "status": "active",
                            "yes_sub_title": "Jannik Sinner",
                            "yes_bid_dollars": "0.6200",
                            "yes_ask_dollars": "0.6400",
                            "yes_bid_size_fp": "100.00",
                            "yes_ask_size_fp": "100.00",
                            "volume_fp": "25000.00",
                            "open_interest_fp": "5000.00",
                            "rules_primary": "If Jannik Sinner wins the Jannik Sinner vs Taylor Fritz professional men's tennis match in the 2026 ATP Indian Wells Final, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                        {
                            "ticker": "KXATPMATCH-26DEC14SINFRI-FRI",
                            "status": "active",
                            "yes_sub_title": "Taylor Fritz",
                            "yes_bid_dollars": "0.3600",
                            "yes_ask_dollars": "0.3800",
                            "yes_bid_size_fp": "100.00",
                            "yes_ask_size_fp": "100.00",
                            "volume_fp": "25000.00",
                            "open_interest_fp": "5000.00",
                            "rules_primary": "If Taylor Fritz wins the Jannik Sinner vs Taylor Fritz professional men's tennis match in the 2026 ATP Indian Wells Final, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                    ],
                },
                # 2. Recent retirement trap: Injured P. retired in last match (diff <= 0.15 so retirement filter fires!)
                {
                    "event_ticker": "KXATPMATCH-26DEC14INJFRI",
                    "title": "Injured vs Fritz",
                    "markets": [
                        {
                            "ticker": "KXATPMATCH-26DEC14INJFRI-INJ",
                            "status": "active",
                            "yes_sub_title": "Paul Injured",
                            "yes_bid_dollars": "0.5200",
                            "yes_ask_dollars": "0.5400",
                            "yes_bid_size_fp": "50.00",
                            "yes_ask_size_fp": "50.00",
                            "volume_fp": "4000.00",
                            "open_interest_fp": "800.00",
                            "rules_primary": "If Paul Injured wins the Paul Injured vs Taylor Fritz professional men's tennis match in the 2026 ATP Miami Round Of 32, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                        {
                            "ticker": "KXATPMATCH-26DEC14INJFRI-FRI",
                            "status": "active",
                            "yes_sub_title": "Taylor Fritz",
                            "yes_bid_dollars": "0.4600",
                            "yes_ask_dollars": "0.4800",
                            "yes_bid_size_fp": "50.00",
                            "yes_ask_size_fp": "50.00",
                            "volume_fp": "4000.00",
                            "open_interest_fp": "800.00",
                            "rules_primary": "If Taylor Fritz wins the Paul Injured vs Taylor Fritz professional men's tennis match in the 2026 ATP Miami Round Of 32, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                    ],
                },
                # 3. Long layoff trap: Rusty R. last played 166 days ago (>75d)
                {
                    "event_ticker": "KXATPMATCH-26DEC14RUSFRI",
                    "title": "Rusty vs Fritz",
                    "markets": [
                        {
                            "ticker": "KXATPMATCH-26DEC14RUSFRI-RUS",
                            "status": "active",
                            "yes_sub_title": "Ryan Rusty",
                            "yes_bid_dollars": "0.5400",
                            "yes_ask_dollars": "0.5600",
                            "yes_bid_size_fp": "50.00",
                            "yes_ask_size_fp": "50.00",
                            "volume_fp": "2000.00",
                            "open_interest_fp": "500.00",
                            "rules_primary": "If Ryan Rusty wins the Ryan Rusty vs Taylor Fritz professional men's tennis match in the 2026 ATP Miami Round Of 32, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                        {
                            "ticker": "KXATPMATCH-26DEC14RUSFRI-FRI",
                            "status": "active",
                            "yes_sub_title": "Taylor Fritz",
                            "yes_bid_dollars": "0.4400",
                            "yes_ask_dollars": "0.4600",
                            "yes_bid_size_fp": "50.00",
                            "yes_ask_size_fp": "50.00",
                            "volume_fp": "2000.00",
                            "open_interest_fp": "500.00",
                            "rules_primary": "If Taylor Fritz wins the Ryan Rusty vs Taylor Fritz professional men's tennis match in the 2026 ATP Miami Round Of 32, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                    ],
                },
                # 4. Extreme disagreement trap: Sinner V2 ~0.73 vs market mid 0.50 (diff 0.23 > 0.15) -> blocked!
                {
                    "event_ticker": "KXATPMATCH-26DEC14GAP",
                    "title": "Sinner vs Fritz Gap",
                    "markets": [
                        {
                            "ticker": "KXATPMATCH-26DEC14GAP-SIN",
                            "status": "active",
                            "yes_sub_title": "Jannik Sinner",
                            "yes_bid_dollars": "0.4900",
                            "yes_ask_dollars": "0.5100",
                            "yes_bid_size_fp": "100.00",
                            "yes_ask_size_fp": "100.00",
                            "volume_fp": "10000.00",
                            "open_interest_fp": "2000.00",
                            "rules_primary": "If Jannik Sinner wins the Jannik Sinner vs Taylor Fritz professional men's tennis match in the 2026 ATP Miami Quarterfinal, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                        {
                            "ticker": "KXATPMATCH-26DEC14GAP-FRI",
                            "status": "active",
                            "yes_sub_title": "Taylor Fritz",
                            "yes_bid_dollars": "0.4900",
                            "yes_ask_dollars": "0.5100",
                            "yes_bid_size_fp": "100.00",
                            "yes_ask_size_fp": "100.00",
                            "volume_fp": "10000.00",
                            "open_interest_fp": "2000.00",
                            "rules_primary": "If Taylor Fritz wins the Jannik Sinner vs Taylor Fritz professional men's tennis match in the 2026 ATP Miami Quarterfinal, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                    ],
                },
                # 5. Low-history rookie (<10 matches): logged in snapshots as low_history, NO trade!
                {
                    "event_ticker": "KXATPMATCH-26DEC14ROKFRI",
                    "title": "Rookie vs Fritz",
                    "markets": [
                        {
                            "ticker": "KXATPMATCH-26DEC14ROKFRI-ROK",
                            "status": "active",
                            "yes_sub_title": "Kevin Rookie",
                            "yes_bid_dollars": "0.3000",
                            "yes_ask_dollars": "0.3200",
                            "volume_fp": "1000.00",
                            "open_interest_fp": "200.00",
                            "rules_primary": "If Kevin Rookie wins the Kevin Rookie vs Taylor Fritz professional men's tennis match in the 2026 ATP Miami Round Of 32, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                        {
                            "ticker": "KXATPMATCH-26DEC14ROKFRI-FRI",
                            "status": "active",
                            "yes_sub_title": "Taylor Fritz",
                            "yes_bid_dollars": "0.6800",
                            "yes_ask_dollars": "0.7000",
                            "volume_fp": "1000.00",
                            "open_interest_fp": "200.00",
                            "rules_primary": "If Taylor Fritz wins the Kevin Rookie vs Taylor Fritz professional men's tennis match in the 2026 ATP Miami Round Of 32, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                    ],
                },
                # 6. Wide spread ($0.08 > $0.04): logged in snapshots, NO trade!
                {
                    "event_ticker": "KXATPMATCH-26DEC14WIDE",
                    "title": "Sinner vs Fritz",
                    "markets": [
                        {
                            "ticker": "KXATPMATCH-26DEC14WIDE-SIN",
                            "status": "active",
                            "yes_sub_title": "Jannik Sinner",
                            "yes_bid_dollars": "0.5800",
                            "yes_ask_dollars": "0.6600",
                            "volume_fp": "500.00",
                            "open_interest_fp": "100.00",
                            "rules_primary": "If Jannik Sinner wins the Jannik Sinner vs Taylor Fritz professional men's tennis match in the 2026 ATP Miami Semifinal, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                        {
                            "ticker": "KXATPMATCH-26DEC14WIDE-FRI",
                            "status": "active",
                            "yes_sub_title": "Taylor Fritz",
                            "yes_bid_dollars": "0.3400",
                            "yes_ask_dollars": "0.4200",
                            "volume_fp": "500.00",
                            "open_interest_fp": "100.00",
                            "rules_primary": "If Taylor Fritz wins the Jannik Sinner vs Taylor Fritz professional men's tennis match in the 2026 ATP Miami Semifinal, then the market resolves to Yes.",
                            "rules_secondary": "Standard ATP rules.",
                        },
                    ],
                },
            ],
            "KXITFMATCH": [
                # 7. Unknown ITF players: MUST be saved in market_snapshots as unrated_player, NEVER traded!
                {
                    "event_ticker": "KXITFMATCH-26DEC14UNK",
                    "title": "Unknown A vs Unknown B",
                    "markets": [
                        {
                            "ticker": "KXITFMATCH-26DEC14UNK-A",
                            "status": "active",
                            "yes_sub_title": "Unknown Player A",
                            "yes_bid_dollars": "0.4900",
                            "yes_ask_dollars": "0.5100",
                            "volume_fp": "12000.00",
                            "open_interest_fp": "3000.00",
                            "rules_primary": "If Unknown Player A wins the Unknown Player A vs Unknown Player B professional men's tennis match in the 2026 M25 Nonthaburi Round Of 16, then the market resolves to Yes.",
                            "rules_secondary": "ITF walkovers resolve to $0.50.",
                        },
                        {
                            "ticker": "KXITFMATCH-26DEC14UNK-B",
                            "status": "active",
                            "yes_sub_title": "Unknown Player B",
                            "yes_bid_dollars": "0.4900",
                            "yes_ask_dollars": "0.5100",
                            "volume_fp": "12000.00",
                            "open_interest_fp": "3000.00",
                            "rules_primary": "If Unknown Player B wins the Unknown Player A vs Unknown Player B professional men's tennis match in the 2026 M25 Nonthaburi Round Of 16, then the market resolves to Yes.",
                            "rules_secondary": "ITF walkovers resolve to $0.50.",
                        },
                    ],
                },
            ],
        },
    }


def test_scan_logs_all_snapshots_enforces_anti_trap_and_deduplicates_trades(tmp_path: Path) -> None:
    db_path = tmp_path / "paper_trades.db"
    model, cal, matcher, surf = _build_trained_engine()
    client = _FakeKalshiClient(_make_open_snapshot())
    scan_time = datetime(2026, 12, 14, 10, 0, 0, tzinfo=timezone.utc)

    res1 = run_scan(
        db_path=db_path,
        config=PaperTraderConfig(contracts=10, edge_threshold=0.03, max_spread=0.04, max_disagreement=0.15),
        client=client,
        model=model,
        calibrator=cal,
        matcher=matcher,
        surface_lookup=surf,
        latest_hist_date="2026-12-08",
        now_utc=scan_time,
    )

    # All 14 markets across all 7 events MUST be recorded in market_snapshots
    assert res1["total_snapshots"] == 14
    assert res1["coverage_counts"]["unrated_player"] == 2
    assert res1["coverage_counts"]["low_history"] == 2
    assert res1["coverage_counts"]["matched"] == 10

    # All four anti-trap filters must fire cleanly
    assert res1["anti_trap_skips"]["spread_or_empty_book"] == 2
    assert res1["anti_trap_skips"]["max_disagreement"] >= 2
    assert res1["anti_trap_skips"]["recent_retirement"] >= 1
    assert res1["anti_trap_skips"]["long_layoff"] >= 1

    # Only the clean Sinner vs Fritz market generates paper trades (1 taker + 1 maker)
    assert len(res1["new_trades"]) == 2
    tickers_traded = {t["market_ticker"] for t in res1["new_trades"]}
    order_types = {t["order_type"] for t in res1["new_trades"]}
    assert tickers_traded == {"KXATPMATCH-26DEC14SINFRI-SIN"}
    assert order_types == {"taker", "maker"}

    # Verify exact Kalshi fees (M=1 maker fee on KXATPMATCH!)
    by_type = {t["order_type"]: t for t in res1["new_trades"]}
    assert by_type["taker"]["entry_price"] == pytest.approx(0.64)
    assert by_type["taker"]["entry_fee"] == pytest.approx(taker_fee(10, 0.64))
    assert by_type["maker"]["entry_price"] == pytest.approx(0.62)
    assert by_type["maker"]["entry_fee"] == pytest.approx(maker_fee(10, 0.62, multiplier=1.0))

    # Verify unrated & low-history snapshots have NULL model_prob_v2 (never fake 1500!)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    unrated_rows = conn.execute(
        "SELECT model_prob_v2, coverage_status FROM market_snapshots WHERE coverage_status != 'matched'"
    ).fetchall()
    assert len(unrated_rows) == 4
    assert all(r["model_prob_v2"] is None for r in unrated_rows)
    conn.close()

    # Running --scan a second time logs 14 more snapshots (28 total) with ZERO duplicate trades!
    res2 = run_scan(
        db_path=db_path,
        config=PaperTraderConfig(contracts=10, edge_threshold=0.03, max_spread=0.04, max_disagreement=0.15),
        client=client,
        model=model,
        calibrator=cal,
        matcher=matcher,
        surface_lookup=surf,
        latest_hist_date="2026-12-08",
        now_utc=datetime(2026, 12, 14, 11, 0, 0, tzinfo=timezone.utc),
    )
    assert res2["total_snapshots"] == 14
    assert len(res2["new_trades"]) == 0


def test_scout_verdict_and_mocked_settlement_grades_pnl_and_brier_scoreboard(tmp_path: Path) -> None:
    db_path = tmp_path / "paper_trades.db"
    scoreboard_path = tmp_path / "live_scoreboard.md"
    model, cal, matcher, surf = _build_trained_engine()
    open_snap = _make_open_snapshot()

    # Add a second clean match so we can test Yes win, scalar $0.50 walkover, and Scout skip!
    open_snap["events_by_series"]["KXATPMATCH"].append(
        {
            "event_ticker": "KXATPMATCH-26DEC14SINFRI2",
            "title": "Sinner vs Fritz 2",
            "markets": [
                {
                    "ticker": "KXATPMATCH-26DEC14SINFRI2-SIN",
                    "status": "active",
                    "yes_sub_title": "Jannik Sinner",
                    "yes_bid_dollars": "0.6200",
                    "yes_ask_dollars": "0.6400",
                    "yes_bid_size_fp": "100.00",
                    "yes_ask_size_fp": "100.00",
                    "volume_fp": "15000.00",
                    "open_interest_fp": "4000.00",
                    "rules_primary": "If Jannik Sinner wins the Jannik Sinner vs Taylor Fritz professional men's tennis match in the 2026 ATP Indian Wells Semifinal, then the market resolves to Yes.",
                    "rules_secondary": "Standard ATP rules.",
                },
                {
                    "ticker": "KXATPMATCH-26DEC14SINFRI2-FRI",
                    "status": "active",
                    "yes_sub_title": "Taylor Fritz",
                    "yes_bid_dollars": "0.3600",
                    "yes_ask_dollars": "0.3800",
                    "yes_bid_size_fp": "100.00",
                    "yes_ask_size_fp": "100.00",
                    "volume_fp": "15000.00",
                    "open_interest_fp": "4000.00",
                    "rules_primary": "If Taylor Fritz wins the Jannik Sinner vs Taylor Fritz professional men's tennis match in the 2026 ATP Indian Wells Semifinal, then the market resolves to Yes.",
                    "rules_secondary": "Standard ATP rules.",
                },
            ],
        }
    )

    settled_map = {
        # Match 1 settles YES ($1.00) — e.g., normal win or opponent mid-match retirement!
        "KXATPMATCH-26DEC14SINFRI-SIN": {
            "ticker": "KXATPMATCH-26DEC14SINFRI-SIN",
            "status": "finalized",
            "result": "yes",
            "settlement_value_dollars": "1.0000",
            "last_price_dollars": "0.9900",  # Post-match price: MUST NOT leak into closing Brier!
        },
        # Match 2 settles SCALAR $0.50 (e.g., pre-start walkover fair/ITF settlement)
        "KXATPMATCH-26DEC14SINFRI2-SIN": {
            "ticker": "KXATPMATCH-26DEC14SINFRI2-SIN",
            "status": "finalized",
            "result": "scalar",
            "settlement_value_dollars": "0.5000",
        },
    }

    client = _FakeKalshiClient(open_snap, settled_by_ticker=settled_map)
    run_scan(
        db_path=db_path,
        config=PaperTraderConfig(contracts=10, edge_threshold=0.03, max_spread=0.04, max_disagreement=0.15),
        client=client,
        model=model,
        calibrator=cal,
        matcher=matcher,
        surface_lookup=surf,
        latest_hist_date="2026-12-08",
        now_utc=datetime(2026, 12, 14, 10, 0, 0, tzinfo=timezone.utc),
    )

    # Confirm pending queue has 4 trades (taker+maker for Match 1 & Match 2)
    pending = list_pending_trades(db_path=db_path)
    assert len(pending) == 4

    # Record Context Scout verdicts: confirm Match 1 (raise prob to 0.80), skip Match 2
    for tr in pending:
        if tr["market_ticker"] == "KXATPMATCH-26DEC14SINFRI-SIN":
            update_scout_verdict(
                trade_id=tr["trade_id"],
                status="confirm",
                notes="Both players healthy; indoor hard suits Sinner.",
                adjusted_prob=0.80,
                db_path=db_path,
            )
        else:
            update_scout_verdict(
                trade_id=tr["trade_id"],
                status="skip",
                notes="Pre-match withdrawal rumor.",
                adjusted_prob=None,
                db_path=db_path,
            )

    assert len(list_pending_trades(db_path=db_path)) == 0

    # Settle against mocked finalized markets
    settle_res = run_settle(
        db_path=db_path,
        scoreboard_path=scoreboard_path,
        client=client,
        now_utc=datetime(2026, 12, 14, 18, 0, 0, tzinfo=timezone.utc),
    )
    assert settle_res["newly_settled_trades"] == 4
    assert scoreboard_path.exists()

    # Check exact graded P&L & leak-free pre-settlement Kalshi closing price (0.63, NOT 0.99!)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    m1_taker = conn.execute(
        "SELECT * FROM paper_trades WHERE market_ticker = ? AND order_type = 'taker'",
        ("KXATPMATCH-26DEC14SINFRI-SIN",),
    ).fetchone()
    assert m1_taker["status"] == "settled"
    assert m1_taker["kalshi_result"] == "yes"
    assert m1_taker["kalshi_closing_prob"] == pytest.approx(0.63, abs=1e-9)
    expected_taker_fee = taker_fee(10, 0.64)
    assert m1_taker["gross_pnl"] == pytest.approx(10 * (1.0 - 0.64), abs=1e-9)
    assert m1_taker["net_pnl"] == pytest.approx(10 * (1.0 - 0.64) - expected_taker_fee, abs=1e-9)

    # Check scalar $0.50 walkover trade grading on Match 2 taker
    m2_taker = conn.execute(
        "SELECT * FROM paper_trades WHERE market_ticker = ? AND order_type = 'taker'",
        ("KXATPMATCH-26DEC14SINFRI2-SIN",),
    ).fetchone()
    assert m2_taker["status"] == "settled"
    assert m2_taker["settlement_value"] == pytest.approx(0.50)
    assert m2_taker["net_pnl"] == pytest.approx(10 * (0.50 - 0.64) - expected_taker_fee, abs=1e-9)
    conn.close()

    # Verify Brier scoreboard math:
    # Match 1 settled binary y=1.0:
    #   Scout prob = 0.80 -> Brier = (0.80 - 1.0)^2 = 0.0400
    #   Kalshi pre-settlement mid = 0.63 -> Brier = (0.63 - 1.0)^2 = 0.1369
    metrics = settle_res["metrics"]
    assert metrics["brier_scout"] == pytest.approx(0.04, abs=1e-9)
    assert metrics["brier_kalshi"] == pytest.approx((0.63 - 1.0) ** 2, abs=1e-9)
    assert metrics["brier_scout"] < metrics["brier_kalshi"]

    # Scout skipped Match 2's walkover loss, so Scout-active taker net P&L > All taker net P&L
    assert metrics["taker_scout"]["net"] > metrics["taker_all"]["net"]

    md_text = scoreboard_path.read_text(encoding="utf-8")
    assert "Raw V3 Calibrated Elo" in md_text
    assert "V3 Elo + Context Scout" in md_text
    assert "Kalshi Pre-Settlement Price" in md_text


def test_infer_surface_never_false_matches_substrings_or_player_surnames() -> None:
    from src.paper_trader import infer_surface_from_market

    lookup = {"halle": "Grass", "colombo": "Clay", "la paz": "Clay"}
    # Unknown tournament "Guanzate" with "Challenger" (contains "halle") and player "Andrea Colombo"
    event = {"title": "Oliver Bonding vs Andrea Colombo"}
    market = {
        "rules_primary": (
            "If Andrea Colombo wins the Oliver Bonding vs Andrea Colombo professional men's tennis match "
            "in the 2026 ATP Challenger Guanzate Qualification Final, then the market resolves to Yes."
        )
    }
    assert infer_surface_from_market(event, market, lookup) is None

    # Known tournament still matches cleanly
    known_market = {
        "rules_primary": (
            "If Andrea Colombo wins the Oliver Bonding vs Andrea Colombo professional men's tennis match "
            "in the 2026 ATP Challenger La Paz Round Of 32, then the market resolves to Yes."
        )
    }
    assert infer_surface_from_market(event, known_market, lookup) == "Clay"


def test_known_tournament_surfaces_includes_guanzate() -> None:
    from src.paper_trader import KNOWN_TOURNAMENT_SURFACES, infer_surface_from_market

    assert KNOWN_TOURNAMENT_SURFACES["guanzate"] == "Hard"
    event = {"title": "Robin Catry vs Alec Deckers"}
    market = {
        "rules_primary": (
            "If Robin Catry wins the Robin Catry vs Alec Deckers professional men's tennis match "
            "in the 2026 ATP Challenger Guanzate Round Of 32, then the market resolves to Yes."
        )
    }
    assert infer_surface_from_market(event, market, KNOWN_TOURNAMENT_SURFACES) == "Hard"


def test_prematch_in_play_guard_and_scoreboard_refresh(tmp_path: Path) -> None:
    from src.paper_trader import is_market_in_play_or_started

    model, cal, matcher, surface_lookup = _build_trained_engine()
    now_utc = datetime(2026, 12, 14, 10, 0, 0, tzinfo=timezone.utc)

    # Started 1 hour ago -> expected_expiration_time = now + 2h (since Kalshi sets +3h from start)
    live_market = {
        "ticker": "KXATPMATCH-26DEC14SINFRI-LIVE-SIN",
        "status": "active",
        "title": "Will Jannik Sinner win?",
        "yes_sub_title": "Jannik Sinner",
        "yes_bid_dollars": "0.6000",
        "yes_ask_dollars": "0.6200",
        "yes_bid_size_fp": "100.00",
        "yes_ask_size_fp": "100.00",
        "volume_fp": "50000.00",
        "expected_expiration_time": "2026-12-14T12:00:00Z",
        "rules_primary": "If Jannik Sinner wins the Jannik Sinner vs Taylor Fritz match in the 2026 Indian Wells Final, then the market resolves to Yes.",
        "rules_secondary": "Fair price walkover.",
    }
    # Starts in 2 hours -> expected_expiration_time = now + 5h
    upcoming_market = {
        "ticker": "KXATPMATCH-26DEC14SINFRI-PRE-SIN",
        "status": "active",
        "title": "Will Jannik Sinner win?",
        "yes_sub_title": "Jannik Sinner",
        "yes_bid_dollars": "0.6000",
        "yes_ask_dollars": "0.6200",
        "yes_bid_size_fp": "100.00",
        "yes_ask_size_fp": "100.00",
        "volume_fp": "100.00",
        "expected_expiration_time": "2026-12-14T15:00:00Z",
        "rules_primary": "If Jannik Sinner wins the Jannik Sinner vs Taylor Fritz match in the 2026 Indian Wells Final, then the market resolves to Yes.",
        "rules_secondary": "Fair price walkover.",
    }

    assert is_market_in_play_or_started(live_market, now_utc) is True
    assert is_market_in_play_or_started(upcoming_market, now_utc) is False

    snapshot = {
        "captured_at_utc": "2026-12-14T10:00:00Z",
        "series": [{"ticker": "KXATPMATCH", "fee_type": "quadratic_with_maker_fees", "fee_multiplier": 1}],
        "events_by_series": {
            "KXATPMATCH": [
                {"event_ticker": "KXATPMATCH-26DEC14SINFRI-LIVE", "title": "Sinner vs Fritz", "markets": [live_market]},
                {"event_ticker": "KXATPMATCH-26DEC14SINFRI-PRE", "title": "Sinner vs Fritz", "markets": [upcoming_market]},
            ]
        },
    }

    db_path = tmp_path / "ledger.db"
    sb_path = tmp_path / "live_scoreboard.md"
    res = run_scan(
        db_path=db_path,
        scoreboard_path=sb_path,
        config=PaperTraderConfig(contracts=10, edge_threshold=0.03, max_spread=0.04, max_disagreement=0.25),
        client=_FakeKalshiClient(snapshot),
        model=model,
        calibrator=cal,
        matcher=matcher,
        surface_lookup=surface_lookup,
        latest_hist_date="2026-12-08",
        now_utc=now_utc,
    )

    # Both snapshots are logged, but only the upcoming market generates paper trades
    assert res["total_snapshots"] == 2
    assert res["anti_trap_skips"].get("in_play_or_started") == 1
    assert {t["market_ticker"] for t in res["new_trades"]} == {"KXATPMATCH-26DEC14SINFRI-PRE-SIN"}
    assert sb_path.exists()
    assert "KXATPMATCH-26DEC14SINFRI-PRE-SIN" in sb_path.read_text(encoding="utf-8")

    # Updating scout verdict also refreshes scoreboard markdown
    first_tid = res["new_trades"][0]["trade_id"]
    update_scout_verdict(
        trade_id=first_tid,
        status="confirm",
        notes="Clean pre-match check",
        adjusted_prob=0.72,
        db_path=db_path,
        scoreboard_path=sb_path,
    )
    assert "`confirm`" in sb_path.read_text(encoding="utf-8")


