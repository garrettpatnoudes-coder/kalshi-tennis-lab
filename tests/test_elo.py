"""Unit and anti-leakage tests for Elo V1/V2, calibration, data normalization, and backtest math."""

from __future__ import annotations

from datetime import date, timedelta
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
    DEFAULT_V2_FEATURES,
    EloConfig,
    EvaluatedMatch,
    LogisticCalibrator,
    SurfaceEloModel,
    bo3_to_bo5_probability,
    count_sets_played,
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
    score: str | None = None,
) -> NormalizedMatch:
    default_score = "W/O" if is_walkover else ("6-4 2-1 RET" if is_retirement else "6-4 6-3")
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
        score=score if score is not None else default_score,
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
        for i in range(25):
            model.update_match("ATP", winner="Player A", loser=f"Opp {i}", surface="Hard")

        snap_a = model.get_player_snapshot("ATP", "Player A")
        assert snap_a.overall_elo > 1800.0
        assert snap_a.surface_matches["Grass"] == 0
        assert "Grass" not in snap_a.surface_elo

        eff_grass, weight_grass, grass_n = model.effective_rating("ATP", "Player A", "Grass")
        assert eff_grass == snap_a.overall_elo
        assert weight_grass == 0.0
        assert grass_n == 0

        pred = model.predict_match("ATP", "Player A", "Newcomer", surface="Grass", best_of=3)
        expected = elo_expected_score(snap_a.overall_elo, 1500.0)
        assert pred.prob_a == pytest.approx(expected, abs=1e-12)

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

        model = SurfaceEloModel()
        for i in range(10):
            model.update_match("ATP", winner="Favorite", loser=f"Opp {i}", surface="Hard")
        p3 = model.predict_match("ATP", "Favorite", "Underdog", surface="Hard", best_of=3)
        p5 = model.predict_match("ATP", "Favorite", "Underdog", surface="Hard", best_of=5)
        assert p5.prob_a > p3.prob_a
        assert p5.prob_a + p5.prob_b == pytest.approx(1.0, abs=1e-12)

    def test_walkover_does_not_update_elo_or_match_counts(self) -> None:
        model = SurfaceEloModel()
        model.update_match("ATP", winner="Alpha", loser="Beta", surface="Hard", match_date="2024-01-10")
        before_a = model.get_player_snapshot("ATP", "Alpha")
        before_b = model.get_player_snapshot("ATP", "Beta")

        updated = model.update_match(
            "ATP",
            winner="Beta",
            loser="Alpha",
            surface="Hard",
            is_walkover=True,
            match_date="2024-01-12",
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
        model = SurfaceEloModel(EloConfig.v2_default())
        _ = model.predict_match(
            "ATP", "Unseen One", "Unseen Two", surface="Grass", match_date="2024-07-01"
        )
        assert model.get_player_snapshot("ATP", "Unseen One").overall_matches == 0
        assert len(model._ratings) == 0


class TestV2LayoffFatigueAndCalibration:
    """Milestone 3 V2 layoff decay, return K-boost, fatigue/retirement tracking, and calibration."""

    def test_layoff_decay_only_triggers_beyond_threshold_and_boosts_return_k(self) -> None:
        cfg = EloConfig.v2_default()  # threshold=75d, decay_rate=0.20, layoff_k_boost=0.25
        model = SurfaceEloModel(cfg)
        for i in range(15):
            model.update_match(
                "ATP",
                winner="Veteran",
                loser=f"Opp {i}",
                surface="Hard",
                match_date="2024-01-10",
                score="6-3 6-4",
            )

        raw_elo = model.get_player_snapshot("ATP", "Veteran").overall_elo
        assert raw_elo > 1750.0

        # Normal 45-day off-season break (<= 75 days): zero decay
        eff_45, _, _ = model.effective_rating("ATP", "Veteran", "Hard", match_date="2024-02-24")
        assert eff_45 == pytest.approx(raw_elo, abs=1e-12)

        # Long 260-day injury layoff (> 75 days): rating pulls slightly toward 1500
        eff_260, _, _ = model.effective_rating("ATP", "Veteran", "Hard", match_date="2024-09-26")
        assert 1500.0 < eff_260 < raw_elo

        # Pure read-only check: predicting after layoff did not mutate stored state
        assert model.get_player_snapshot("ATP", "Veteran").overall_elo == raw_elo

        # Return K-factor boosts by exactly (1 + layoff_k_boost) after >75 days
        k_normal = model.k_factor(15, days_since_last=20)
        k_return = model.k_factor(15, days_since_last=200)
        assert k_return == pytest.approx(k_normal * (1.0 + cfg.layoff_k_boost), abs=1e-12)

    def test_recent_retirement_and_short_term_fatigue_tracking(self) -> None:
        assert count_sets_played("6-4 3-6 7-6(4)") == 3
        assert count_sets_played("6-4 2-1 RET") == 2
        assert count_sets_played("W/O") == 0

        model = SurfaceEloModel(EloConfig.v2_default())
        # Match 1 (day 0): Beta retires in 2 sets against Alpha
        model.update_match(
            "WTA",
            winner="Alpha",
            loser="Beta",
            surface="Clay",
            is_retirement=True,
            match_date="2024-05-01",
            score="6-4 2-1 RET",
        )
        # Match 2 (day 4): Alpha plays a 3-set marathon
        model.update_match(
            "WTA",
            winner="Alpha",
            loser="Gamma",
            surface="Clay",
            match_date="2024-05-05",
            score="7-6(2) 4-6 6-4",
        )

        # On May 6: Alpha played 2 matches (5 sets) in last 7d & never retired;
        # Beta retired in last 1 match (and last 2), played 1 match (2 sets) in last 7d
        ctx_alpha = model.get_player_context("WTA", "Alpha", match_date="2024-05-06")
        ctx_beta = model.get_player_context("WTA", "Beta", match_date="2024-05-06")

        assert ctx_alpha.retired_last_1 is False
        assert ctx_alpha.retired_last_2 is False
        assert ctx_alpha.matches_last_7d == 2
        assert ctx_alpha.sets_last_7d == 5
        assert ctx_alpha.days_since_last == 1

        assert ctx_beta.retired_last_1 is True
        assert ctx_beta.retired_last_2 is True
        assert ctx_beta.matches_last_7d == 1
        assert ctx_beta.sets_last_7d == 2
        assert ctx_beta.days_since_last == 5

        # On May 10 (9 days after Beta's match): outside 7d window, still inside 14d window
        ctx_beta_d9 = model.get_player_context("WTA", "Beta", match_date="2024-05-10")
        assert ctx_beta_d9.matches_last_7d == 0
        assert ctx_beta_d9.matches_last_14d == 1
        assert ctx_beta_d9.sets_last_14d == 2

    def test_logistic_calibrator_fixes_overconfidence_and_preserves_symmetry(self) -> None:
        # Build synthetic overconfident predictions: raw Elo says 0.85, actual win rate ~0.68
        matches: list[EvaluatedMatch] = []
        for i in range(200):
            # 136 times the +300 Elo favorite wins; 64 times the -300 Elo underdog wins
            fav_won = i < 136
            w_elo = 1800.0 if fav_won else 1500.0
            l_elo = 1500.0 if fav_won else 1800.0
            p_raw = elo_expected_score(w_elo, l_elo)
            m = _make_match(i + 1, "2021-05-01", "Fav" if fav_won else "Dog", "Dog" if fav_won else "Fav")
            matches.append(
                EvaluatedMatch(
                    match=m,
                    prob_winner=p_raw,
                    prob_winner_bo3=p_raw,
                    winner_overall_elo=w_elo,
                    loser_overall_elo=l_elo,
                    winner_effective_elo=w_elo,
                    loser_effective_elo=l_elo,
                    winner_surface_matches=20,
                    loser_surface_matches=20,
                    elo_updated=True,
                    raw_elo_prob_winner=p_raw,
                )
            )

        cal = LogisticCalibrator(feature_names=("elo_logit_diff",), l2_reg=0.1).fit(matches)
        # Raw Elo was overconfident (~84.9% vs 68% actual), so Platt slope must be < 1.0
        assert 0.3 < cal.weights["elo_logit_diff"] < 0.7

        p_fav_cal = cal.predict_prob_winner(matches[0])
        p_dog_cal = cal.predict_prob_winner(matches[-1])
        assert p_fav_cal == pytest.approx(0.68, abs=0.02)
        # Exact antisymmetry: P(A beats B) + P(B beats A) == 1.0
        assert p_fav_cal + p_dog_cal == pytest.approx(1.0, abs=1e-12)


class TestAntiLeakage:
    """Explicit proof that future match outcomes cannot leak into earlier predictions."""

    def test_flipping_future_match_outcomes_produces_bit_for_bit_identical_earlier_predictions(
        self,
    ) -> None:
        players = ["Alcaraz", "Sinner", "Djokovic", "Zverev", "Medvedev", "Fritz"]
        surfaces = ["Hard", "Clay", "Grass"]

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
                    winner=m.loser,
                    loser=m.winner,
                    score="6-0 6-0",
                    is_retirement=False,
                    is_walkover=False,
                )
            )

        eval_orig = SurfaceEloModel().evaluate_chronologically(original_matches)
        eval_mut = SurfaceEloModel().evaluate_chronologically(mutated_future)

        for idx in range(10):
            assert eval_orig[idx].prob_winner == eval_mut[idx].prob_winner
            assert eval_orig[idx].prob_winner_bo3 == eval_mut[idx].prob_winner_bo3
            assert eval_orig[idx].winner_overall_elo == eval_mut[idx].winner_overall_elo
            assert eval_orig[idx].loser_overall_elo == eval_mut[idx].loser_overall_elo
            assert eval_orig[idx].winner_effective_elo == eval_mut[idx].winner_effective_elo
            assert eval_orig[idx].loser_effective_elo == eval_mut[idx].loser_effective_elo

        later_diffs = [
            idx for idx in range(11, 20) if eval_orig[idx].winner_overall_elo != eval_mut[idx].winner_overall_elo
        ]
        assert len(later_diffs) > 0

    def test_v2_layoff_and_calibration_pipeline_is_bit_for_bit_leak_free(self) -> None:
        """Mutating future test matches changes neither train calibration weights nor earlier V2 predictions."""
        players = ["P1", "P2", "P3", "P4", "P5", "P6"]
        surfaces = ["Hard", "Clay", "Grass"]
        base_date = date(2021, 1, 1)

        # 30 pre-test training matches (2021-2022) + 20 test matches (2023)
        orig: list[NormalizedMatch] = []
        for i in range(50):
            # Include a 100-day layoff jump around match 35 to exercise layoff decay
            day_offset = i * 20 if i < 35 else i * 20 + 100
            d_str = (base_date + timedelta(days=day_offset)).isoformat()
            w = players[i % len(players)]
            l = players[(i + 1 + (i // 4)) % len(players)]
            if w == l:
                l = players[(i + 2) % len(players)]
            orig.append(
                _make_match(
                    idx=i + 1,
                    date_str=d_str,
                    winner=w,
                    loser=l,
                    surface=surfaces[i % 3],
                    best_of=5 if i % 7 == 0 else 3,
                    is_retirement=(i in (12, 33)),
                    is_walkover=(i == 42),
                )
            )

        # Flip the last 10 test matches (indices 40..49) completely!
        mutated = list(orig[:40])
        for m in orig[40:]:
            mutated.append(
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
                    surface="Clay" if m.surface != "Clay" else "Hard",
                    best_of=5 if m.best_of == 3 else 3,
                    winner=m.loser,
                    loser=m.winner,
                    score="6-1 6-1",
                    is_retirement=True,
                    is_walkover=False,
                )
            )

        def run_v2(seq: list[NormalizedMatch]) -> tuple[dict[str, float], list[EvaluatedMatch]]:
            raw = SurfaceEloModel(EloConfig.v2_default()).evaluate_chronologically(seq)
            cal = LogisticCalibrator(feature_names=DEFAULT_V2_FEATURES, l2_reg=5.0).fit(raw[:30])
            return dict(cal.weights), cal.transform(raw)

        w_orig, out_orig = run_v2(orig)
        w_mut, out_mut = run_v2(mutated)

        # Calibration weights fit on [:30] MUST be bit-for-bit identical
        assert w_orig == w_mut

        # Every prediction through index 39 (including the first 10 test matches!) MUST be bit-for-bit identical
        for idx in range(40):
            assert out_orig[idx].prob_winner == out_mut[idx].prob_winner
            assert out_orig[idx].winner_overall_elo == out_mut[idx].winner_overall_elo
            assert out_orig[idx].winner_days_since_last == out_mut[idx].winner_days_since_last
            assert out_orig[idx].winner_retired_last_2 == out_mut[idx].winner_retired_last_2
            assert out_orig[idx].winner_sets_last_7d == out_mut[idx].winner_sets_last_7d


class TestDataAndBacktestMath:
    """Verify de-vigging, surface/status parsing, scoring metrics, settlement, and anti-trap filters."""

    def test_de_vig_odds_sums_to_one(self) -> None:
        p1, p2 = de_vig_odds(1.90, 1.90)
        assert p1 == pytest.approx(0.5, abs=1e-12)
        assert p2 == pytest.approx(0.5, abs=1e-12)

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
        assert summary_wo.net_pnl == pytest.approx(10 * (0.50 - 0.51) - expected_fee, abs=1e-9)

    def test_anti_trap_filters_block_extreme_disagreement_recent_retirement_and_layoff(self) -> None:
        # 1. Extreme disagreement: model=0.75 vs market=0.50 (diff=0.25 > 0.15)
        ev_big_gap = EvaluatedMatch(
            match=_make_match(1, "2024-06-01", "Alpha", "Beta", market_winner_prob=0.50),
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
        # 2. Recent retirement on chosen side: model=0.60 vs market=0.50 (diff=0.10 <= 0.15)
        ev_ret_trap = EvaluatedMatch(
            match=_make_match(2, "2024-06-02", "Alpha", "Beta", market_winner_prob=0.50),
            prob_winner=0.60,
            prob_winner_bo3=0.60,
            winner_overall_elo=1600.0,
            loser_overall_elo=1500.0,
            winner_effective_elo=1600.0,
            loser_effective_elo=1500.0,
            winner_surface_matches=10,
            loser_surface_matches=10,
            elo_updated=True,
            winner_retired_last_2=True,
        )
        # 3. Long layoff on chosen side: days_since_last=120 > 75
        ev_layoff_trap = EvaluatedMatch(
            match=_make_match(3, "2024-06-03", "Alpha", "Beta", market_winner_prob=0.50),
            prob_winner=0.60,
            prob_winner_bo3=0.60,
            winner_overall_elo=1600.0,
            loser_overall_elo=1500.0,
            winner_effective_elo=1600.0,
            loser_effective_elo=1500.0,
            winner_surface_matches=10,
            loser_surface_matches=10,
            elo_updated=True,
            winner_days_since_last=120,
        )
        # 4. Clean qualifying trade: diff=0.10, no recent retirement, 5 days since last match
        ev_clean = EvaluatedMatch(
            match=_make_match(4, "2024-06-04", "Alpha", "Beta", market_winner_prob=0.50),
            prob_winner=0.60,
            prob_winner_bo3=0.60,
            winner_overall_elo=1600.0,
            loser_overall_elo=1500.0,
            winner_effective_elo=1600.0,
            loser_effective_elo=1500.0,
            winner_surface_matches=10,
            loser_surface_matches=10,
            elo_updated=True,
            winner_days_since_last=5,
        )

        filtered = simulate_kalshi_trades(
            [ev_big_gap, ev_ret_trap, ev_layoff_trap, ev_clean],
            name="anti_trap_test",
            order_type="taker",
            half_spread=0.01,
            edge_threshold=0.03,
            contracts=10,
            max_disagreement=0.15,
            skip_recent_retirement=True,
            skip_long_layoff_days=75,
        )
        assert filtered.num_trades == 1
        assert filtered.skipped_max_disagreement == 1
        assert filtered.skipped_recent_retirement == 1
        assert filtered.skipped_long_layoff == 1
        assert filtered.trades[0].match_id == "m_4"
