"""Unit and anti-leakage tests for Elo, data normalization, and backtest math."""

from __future__ import annotations

import math

import pytest

from src.backtest import (
    compute_calibration_table,
    compute_probability_metrics,
    simulate_kalshi_trades,
    verify_chronological_order,
)
from src.data_loader import (
    NormalizedMatch,
    de_vig_odds,
    detect_retirement_and_walkover,
    normalize_surface,
)
from src.elo_model import (
    EloConfig,
    EvaluatedMatch,
    SurfaceEloModel,
    bo3_to_bo5_probability,
    elo_expected_score,
)
from src.fees import taker_fee


def _make_match(
    idx: int,
    date_str: str,
    winner: str,
    loser: str,
    surface: str = "Hard",
    best_of: int = 3,
    tour: str = "ATP",
    round_str: str = "R32",
    round_order: int = 4,
    is_retirement: bool = False,
    is_walkover: bool = False,
    market_winner_prob: float | None = None,
) -> NormalizedMatch:
    return NormalizedMatch(
        match_id=f"m_{idx}",
        tour=tour,
        tourney_date=date_str,
        match_date=date_str,
        tourney_id=f"{date_str[:4]}-t{idx // 4}",
        tourney_name="Test Open",
        round=round_str,
        round_order=round_order,
        match_num=idx,
        surface=surface,
        best_of=best_of,
        winner=winner,
        loser=loser,
        score="W/O" if is_walkover else ("6-4 2-1 RET" if is_retirement else "6-4 6-3"),
        is_retirement=is_retirement,
        is_walkover=is_walkover,
        winner_odds=None,
        loser_odds=None,
        market_winner_prob=market_winner_prob,
        odds_source="pinnacle_close" if market_winner_prob is not None else "",
    )


class TestSurfaceEloModel:
    """Core rating, blending, Bo5, walkover, and retirement tests."""

    def test_surface_debut_never_pulls_strong_player_toward_1500(self) -> None:
        """A 1900 overall player with 0 Grass matches must predict at 1900, never 1500 or 1700."""
        model = SurfaceEloModel()
        # Give Player A strong Hard history so overall Elo climbs well above 1500
        for i in range(25):
            model.update_match("ATP", winner="Player A", loser=f"Opp {i}", surface="Hard")

        snap_a = model.get_player_snapshot("ATP", "Player A")
        assert snap_a.overall_elo > 1800.0
        assert snap_a.surface_matches["Grass"] == 0
        assert "Grass" not in snap_a.surface_elo

        # Pre-match Grass debut effective Elo must equal overall Elo exactly
        eff_grass, weight_grass, grass_n = model.effective_rating("ATP", "Player A", "Grass")
        assert eff_grass == snap_a.overall_elo
        assert weight_grass == 0.0
        assert grass_n == 0

        # Prediction on Grass debut must match overall-Elo win probability against a 1500 player
        pred = model.predict_match("ATP", "Player A", "Newcomer", surface="Grass", best_of=3)
        expected = elo_expected_score(snap_a.overall_elo, 1500.0)
        assert pred.prob_a == pytest.approx(expected, abs=1e-12)

        # After winning their Grass debut, Grass Elo initializes from pre-match overall Elo (not 1500)
        pre_overall = snap_a.overall_elo
        model.update_match("ATP", winner="Player A", loser="Newcomer", surface="Grass")
        post = model.get_player_snapshot("ATP", "Player A")
        assert post.surface_matches["Grass"] == 1
        assert post.surface_elo["Grass"] > pre_overall

    def test_dynamic_surface_blend_weight_increases_with_experience(self) -> None:
        model = SurfaceEloModel(EloConfig(max_surface_weight=0.50, surface_weight_prior=20.0))
        assert model.surface_blend_weight(0) == 0.0
        assert model.surface_blend_weight(20) == pytest.approx(0.25, abs=1e-12)
        assert model.surface_blend_weight(60) == pytest.approx(0.375, abs=1e-12)
        assert model.surface_blend_weight(10_000) < 0.50

        # Build an asymmetric specialist: wins on Clay, loses on Hard
        for i in range(20):
            model.update_match("ATP", winner="Clay King", loser=f"ClayOpp {i}", surface="Clay")
        for i in range(20):
            model.update_match("ATP", winner=f"HardOpp {i}", loser="Clay King", surface="Hard")

        eff_clay, w_clay, n_clay = model.effective_rating("ATP", "Clay King", "Clay")
        eff_hard, w_hard, n_hard = model.effective_rating("ATP", "Clay King", "Hard")
        assert n_clay == 20 and n_hard == 20
        assert w_clay == pytest.approx(0.25, abs=1e-12)
        assert w_hard == pytest.approx(0.25, abs=1e-12)
        assert eff_clay > eff_hard

    def test_best_of_five_increases_favorite_probability_symmetrically(self) -> None:
        assert bo3_to_bo5_probability(0.50) == pytest.approx(0.50, abs=1e-12)
        p5_fav = bo3_to_bo5_probability(0.65)
        p5_dog = bo3_to_bo5_probability(0.35)
        assert p5_fav > 0.65
        assert p5_dog < 0.35
        assert p5_fav + p5_dog == pytest.approx(1.0, abs=1e-12)

        # Verify on model.predict_match
        model = SurfaceEloModel()
        for i in range(10):
            model.update_match("ATP", winner="Favorite", loser=f"Opp {i}", surface="Hard")
        p3 = model.predict_match("ATP", "Favorite", "Underdog", surface="Hard", best_of=3)
        p5 = model.predict_match("ATP", "Favorite", "Underdog", surface="Hard", best_of=5)
        assert p5.prob_a > p3.prob_a
        assert p5.prob_a + p5.prob_b == pytest.approx(1.0, abs=1e-12)

    def test_walkover_does_not_update_elo_or_match_counts(self) -> None:
        model = SurfaceEloModel()
        model.update_match("ATP", winner="Alpha", loser="Beta", surface="Hard")
        before_a = model.get_player_snapshot("ATP", "Alpha")
        before_b = model.get_player_snapshot("ATP", "Beta")

        updated = model.update_match(
            "ATP", winner="Beta", loser="Alpha", surface="Hard", is_walkover=True
        )
        assert updated is False
        assert model.get_player_snapshot("ATP", "Alpha") == before_a
        assert model.get_player_snapshot("ATP", "Beta") == before_b

    def test_retirement_updates_at_reduced_k_weight(self) -> None:
        m_full = SurfaceEloModel(EloConfig(retirement_k_multiplier=0.5))
        m_ret = SurfaceEloModel(EloConfig(retirement_k_multiplier=0.5))

        m_full.update_match("WTA", winner="A", loser="B", surface="Clay", is_retirement=False)
        m_ret.update_match("WTA", winner="A", loser="B", surface="Clay", is_retirement=True)

        gain_full = m_full.get_player_snapshot("WTA", "A").overall_elo - 1500.0
        gain_ret = m_ret.get_player_snapshot("WTA", "A").overall_elo - 1500.0
        assert gain_ret == pytest.approx(0.5 * gain_full, abs=1e-12)

    def test_predict_match_is_pure_read_only(self) -> None:
        model = SurfaceEloModel()
        _ = model.predict_match("ATP", "Unseen One", "Unseen Two", surface="Grass")
        assert model.get_player_snapshot("ATP", "Unseen One").overall_matches == 0
        assert len(model._ratings) == 0


class TestAntiLeakage:
    """Explicit proof that future match outcomes cannot leak into earlier predictions."""

    def test_flipping_future_match_outcomes_produces_bit_for_bit_identical_earlier_predictions(
        self,
    ) -> None:
        players = ["Alcaraz", "Sinner", "Djokovic", "Zverev", "Medvedev", "Fritz"]
        surfaces = ["Hard", "Clay", "Grass"]

        # Build 20 strictly chronological matches across all 3 surfaces
        original_matches: list[NormalizedMatch] = []
        for i in range(20):
            w = players[i % len(players)]
            l = players[(i + 1 + (i // 3)) % len(players)]
            if w == l:
                l = players[(i + 2) % len(players)]
            original_matches.append(
                _make_match(
                    idx=i + 1,
                    date_str=f"2024-{(i // 2) + 1:02d}-10",
                    winner=w,
                    loser=l,
                    surface=surfaces[i % 3],
                    best_of=5 if i % 5 == 0 else 3,
                    is_retirement=(i == 6),
                    is_walkover=(i == 13),
                )
            )

        # Mutate the FUTURE half (matches 11..20): flip every winner & loser, change surfaces/Bo5!
        mutated_future: list[NormalizedMatch] = list(original_matches[:10])
        for m in original_matches[10:]:
            mutated_future.append(
                NormalizedMatch(
                    match_id=m.match_id,
                    tour=m.tour,
                    tourney_date=m.tourney_date,
                    match_date=m.match_date,
                    tourney_id=m.tourney_id,
                    tourney_name=m.tourney_name,
                    round=m.round,
                    round_order=m.round_order,
                    match_num=m.match_num,
                    surface="Grass" if m.surface != "Grass" else "Clay",
                    best_of=5 if m.best_of == 3 else 3,
                    winner=m.loser,  # Flipped outcome!
                    loser=m.winner,  # Flipped outcome!
                    score="6-0 6-0",
                    is_retirement=False,
                    is_walkover=False,
                )
            )

        eval_orig = SurfaceEloModel().evaluate_chronologically(original_matches)
        eval_mut = SurfaceEloModel().evaluate_chronologically(mutated_future)

        # Matches 1..10 (indices 0..9) MUST be bit-for-bit identical (exact `==`, zero drift)
        for idx in range(10):
            assert eval_orig[idx].prob_winner == eval_mut[idx].prob_winner
            assert eval_orig[idx].prob_winner_bo3 == eval_mut[idx].prob_winner_bo3
            assert eval_orig[idx].winner_overall_elo == eval_mut[idx].winner_overall_elo
            assert eval_orig[idx].loser_overall_elo == eval_mut[idx].loser_overall_elo
            assert eval_orig[idx].winner_effective_elo == eval_mut[idx].winner_effective_elo
            assert eval_orig[idx].loser_effective_elo == eval_mut[idx].loser_effective_elo

        # Meanwhile, later predictions (index 15+) MUST differ because prior matches 11..15 flipped
        later_diffs = [
            idx for idx in range(11, 20) if eval_orig[idx].winner_overall_elo != eval_mut[idx].winner_overall_elo
        ]
        assert len(later_diffs) > 0


class TestDataAndBacktestMath:
    """Verify de-vigging, surface/status parsing, scoring metrics, and Kalshi settlement math."""

    def test_de_vig_odds_sums_to_one(self) -> None:
        # Equal odds with 5% overround (1.90 / 1.90) -> exact 50/50
        p1, p2 = de_vig_odds(1.90, 1.90)
        assert p1 == pytest.approx(0.5, abs=1e-12)
        assert p2 == pytest.approx(0.5, abs=1e-12)

        # Asymmetric odds: 1.50 (66.67%) vs 2.80 (35.71%) -> overround 1.0238
        pa, pb = de_vig_odds(1.50, 2.80)
        assert pa + pb == pytest.approx(1.0, abs=1e-12)
        assert pa == pytest.approx((1 / 1.50) / (1 / 1.50 + 1 / 2.80), abs=1e-12)

        with pytest.raises(ValueError):
            de_vig_odds(1.0, 2.0)

    def test_surface_and_status_normalization(self) -> None:
        assert normalize_surface("clay") == "Clay"
        assert normalize_surface("Terre battue") == "Clay"
        assert normalize_surface("dur intérieur") == "Hard"
        assert normalize_surface("Gazon") == "Grass"
        assert normalize_surface("Carpet") is None

        assert detect_retirement_and_walkover("6-4 3-2 RET") == (True, False)
        assert detect_retirement_and_walkover("W/O") == (False, True)
        assert detect_retirement_and_walkover("", "Walkover") == (False, True)
        assert detect_retirement_and_walkover("", "Retired") == (True, False)
        assert detect_retirement_and_walkover("6-4 6-4", "Completed") == (False, False)

    def test_probability_metrics_and_calibration(self) -> None:
        pairs = [(0.8, 1), (0.2, 0), (0.7, 0), (0.3, 1)]
        metrics = compute_probability_metrics(pairs)
        assert metrics.count == 4
        assert metrics.accuracy == pytest.approx(0.50, abs=1e-12)
        expected_brier = (0.04 + 0.04 + 0.49 + 0.49) / 4
        assert metrics.brier_score == pytest.approx(expected_brier, abs=1e-12)
        expected_ll = -(math.log(0.8) + math.log(0.8) + math.log(0.3) + math.log(0.3)) / 4
        assert metrics.log_loss == pytest.approx(expected_ll, abs=1e-12)

        cal = compute_calibration_table([(0.75, 1), (0.75, 1), (0.75, 0)], num_buckets=10)
        assert len(cal) == 10
        bucket_70_80 = cal[7]
        assert bucket_70_80.count == 3
        assert bucket_70_80.mean_predicted == pytest.approx(0.75, abs=1e-12)
        assert bucket_70_80.actual_win_rate == pytest.approx(2 / 3, abs=1e-12)

    def test_chronological_order_check_catches_inversions(self) -> None:
        m1 = _make_match(1, "2024-01-10", "A", "B", round_str="R32", round_order=4)
        m2 = _make_match(2, "2024-01-10", "A", "C", round_str="QF", round_order=6)
        assert verify_chronological_order([m1, m2]) == (True, 0)
        assert verify_chronological_order([m2, m1]) == (False, 1)

    def test_kalshi_retirement_and_walkover_trade_settlement(self) -> None:
        """Retirements settle Yes ($1.00) to official winner; walkovers settle at fair price."""
        # Retirement match: model gives winner 0.75 vs market 0.50 -> buys Winner at Ask $0.51
        ret_match = _make_match(
            1, "2024-05-01", "Alpha", "Beta", is_retirement=True, market_winner_prob=0.50
        )
        ev_ret = EvaluatedMatch(
            match=ret_match,
            prob_winner=0.75,
            prob_winner_bo3=0.75,
            winner_overall_elo=1700.0,
            loser_overall_elo=1500.0,
            winner_effective_elo=1700.0,
            loser_effective_elo=1500.0,
            winner_surface_matches=10,
            loser_surface_matches=10,
            elo_updated=True,
        )
        summary_ret = simulate_kalshi_trades(
            [ev_ret],
            name="ret_test",
            order_type="taker",
            fee_multiplier=1.0,
            half_spread=0.01,
            edge_threshold=0.03,
            contracts=10,
        )
        expected_fee = taker_fee(10, 0.51)
        assert summary_ret.retirement_trades == 1
        assert summary_ret.win_rate == 1.0
        assert summary_ret.net_pnl == pytest.approx(10 * (1.0 - 0.51) - expected_fee, abs=1e-9)

        # Walkover match: settles at fair price ($0.50) instead of $1.00
        wo_match = _make_match(
            2, "2024-05-02", "Alpha", "Beta", is_walkover=True, market_winner_prob=0.50
        )
        ev_wo = EvaluatedMatch(
            match=wo_match,
            prob_winner=0.75,
            prob_winner_bo3=0.75,
            winner_overall_elo=1700.0,
            loser_overall_elo=1500.0,
            winner_effective_elo=1700.0,
            loser_effective_elo=1500.0,
            winner_surface_matches=10,
            loser_surface_matches=10,
            elo_updated=False,
        )
        summary_wo = simulate_kalshi_trades(
            [ev_wo],
            name="wo_test",
            order_type="taker",
            fee_multiplier=1.0,
            half_spread=0.01,
            edge_threshold=0.03,
            contracts=10,
        )
        assert summary_wo.walkover_trades == 1
        # Bought at Ask $0.51, settled at fair $0.50 -> -$0.10 price diff minus fee
        assert summary_wo.net_pnl == pytest.approx(10 * (0.50 - 0.51) - expected_fee, abs=1e-9)
