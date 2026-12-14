"""Unit tests for Kalshi fee, break-even probability, and EV math."""

from __future__ import annotations

import pytest

from src.fees import (
    CENT,
    CENTICENT,
    break_even_probability,
    expected_value,
    expected_value_per_contract,
    maker_fee,
    order_fee,
    taker_fee,
)


class TestTakerFee:
    """Tests for Kalshi's taker fee: round_up(0.07 * C * P * (1 - P))."""

    @pytest.mark.parametrize(
        ("contracts", "price", "expected"),
        [
            # Peak fee at $0.50: raw = 0.0175/contract -> $0.02 for 1, $1.75 for 100
            (1, 0.50, 0.02),
            (100, 0.50, 1.75),
            # Exact cent multiple (float traps like 0.07*100*0.2*0.8 = 1.1200000000000001)
            (100, 0.20, 1.12),
            (100, 0.80, 1.12),
            # Longshots / heavy favorites: raw = 0.07 * 1 * 0.05 * 0.95 = 0.003325 -> $0.01
            (1, 0.05, 0.01),
            (1, 0.95, 0.01),
            # 100 contracts at 5c: raw = 0.3325 -> rounds up to $0.34
            (100, 0.05, 0.34),
            # 20 contracts at 60c: raw = 0.07 * 20 * 0.60 * 0.40 = 0.336 -> $0.34
            (20, 0.60, 0.34),
            # Boundary prices: P*(1-P) == 0 -> $0.00
            (10, 0.0, 0.0),
            (10, 1.0, 0.0),
        ],
    )
    def test_standard_cent_rounding(self, contracts: int, price: float, expected: float) -> None:
        assert taker_fee(contracts, price) == pytest.approx(expected, abs=1e-9)

    def test_symmetry_around_fifty_cents(self) -> None:
        """Buying Yes at P costs the exact same fee as buying No at (1 - P)."""
        for price in (0.05, 0.17, 0.33, 0.42):
            assert taker_fee(25, price) == taker_fee(25, round(1.0 - price, 2))

    def test_direct_member_centicent_rounding(self) -> None:
        """Optional $0.0001 rounding matches Kalshi's direct-member precision."""
        # 0.07 * 1 * 0.50 * 0.50 = 0.0175 exact
        assert taker_fee(1, 0.50, round_to=CENTICENT) == pytest.approx(0.0175, abs=1e-9)
        # 0.07 * 1 * 0.05 * 0.95 = 0.003325 -> rounds up to 0.0034
        assert taker_fee(1, 0.05, round_to=CENTICENT) == pytest.approx(0.0034, abs=1e-9)

    def test_reduced_multiplier(self) -> None:
        # 0.5 * 0.07 * 100 * 0.50 * 0.50 = 0.875 -> rounds up to $0.88
        assert taker_fee(100, 0.50, multiplier=0.5) == pytest.approx(0.88, abs=1e-9)


class TestMakerFee:
    """Tests for Kalshi's maker fee: round_up(M * 0.0175 * C * P * (1 - P))."""

    def test_default_multiplier_is_zero(self) -> None:
        """Maker orders pay $0.00 unless a series specifies a non-zero multiplier M."""
        assert maker_fee(1, 0.50) == 0.0
        assert maker_fee(100, 0.50) == 0.0
        assert maker_fee(50, 0.65) == 0.0

    @pytest.mark.parametrize(
        ("contracts", "price", "multiplier", "expected"),
        [
            # M = 1 (e.g., KXATPMATCH / KXWTAMATCH): 0.0175 * 100 * 0.50 * 0.50 = 0.4375 -> $0.44
            (100, 0.50, 1.0, 0.44),
            # 1 contract at 50c with M = 1: raw = 0.004375 -> $0.01
            (1, 0.50, 1.0, 0.01),
            # 100 contracts at 20c with M = 1: 0.0175 * 100 * 0.20 * 0.80 = 0.28 exact
            (100, 0.20, 1.0, 0.28),
            # M = 0.5: 0.5 * 0.0175 * 100 * 0.50 * 0.50 = 0.21875 -> $0.22
            (100, 0.50, 0.5, 0.22),
        ],
    )
    def test_nonzero_maker_multiplier(
        self, contracts: int, price: float, multiplier: float, expected: float
    ) -> None:
        assert maker_fee(contracts, price, multiplier=multiplier) == pytest.approx(
            expected, abs=1e-9
        )

    def test_maker_centicent_rounding(self) -> None:
        # 1.0 * 0.0175 * 1 * 0.50 * 0.50 = 0.004375 -> $0.0044
        assert maker_fee(1, 0.50, multiplier=1.0, round_to=CENTICENT) == pytest.approx(
            0.0044, abs=1e-9
        )


class TestBreakEvenAndEV:
    """Tests for break-even win probability and expected value calculations."""

    def test_break_even_taker_and_maker(self) -> None:
        # Taker: 100 contracts at $0.50 -> fee = $1.75 ($0.0175/contract) -> 51.75%
        assert break_even_probability(0.50, contracts=100, order_type="taker") == pytest.approx(
            0.5175, abs=1e-9
        )
        # Single-contract taker suffers round-up penalty: fee = $0.02 -> 52.00%
        assert break_even_probability(0.50, contracts=1, order_type="taker") == pytest.approx(
            0.52, abs=1e-9
        )
        # Maker with default M=0 has zero fee -> break-even equals contract price
        assert break_even_probability(0.50, contracts=100, order_type="maker") == pytest.approx(
            0.50, abs=1e-9
        )
        # Maker with M=1 (ATP/WTA singles): fee = $0.44 for 100 contracts -> 50.44%
        assert break_even_probability(
            0.50, contracts=100, order_type="maker", multiplier=1.0
        ) == pytest.approx(0.5044, abs=1e-9)

    def test_ev_at_break_even_is_zero(self) -> None:
        """Plugging the break-even win probability into expected_value must give $0.00."""
        for order_type, mult in (("taker", 1.0), ("maker", 0.0), ("maker", 1.0)):
            for price, contracts in ((0.25, 1), (0.50, 100), (0.72, 20)):
                p_be = break_even_probability(
                    price=price,
                    contracts=contracts,
                    order_type=order_type,
                    multiplier=mult,
                )
                ev = expected_value(
                    win_prob=p_be,
                    price=price,
                    contracts=contracts,
                    order_type=order_type,
                    multiplier=mult,
                )
                assert ev == pytest.approx(0.0, abs=1e-9)

    def test_ev_matches_explicit_win_loss_payoff_formula(self) -> None:
        """Verify EV = p*(C*(1-P) - F) - (1-p)*(C*P + F) for both taker and maker."""
        win_prob = 0.65
        price = 0.58
        contracts = 50

        for order_type, mult in (("taker", 1.0), ("maker", 0.0), ("maker", 1.0)):
            fee = order_fee(contracts, price, order_type=order_type, multiplier=mult)
            win_profit = contracts * (1.0 - price) - fee
            lose_cost = contracts * price + fee
            manual_ev = win_prob * win_profit - (1.0 - win_prob) * lose_cost

            computed_ev = expected_value(
                win_prob=win_prob,
                price=price,
                contracts=contracts,
                order_type=order_type,
                multiplier=mult,
            )
            assert computed_ev == pytest.approx(manual_ev, abs=1e-9)
            assert expected_value_per_contract(
                win_prob=win_prob,
                price=price,
                contracts=contracts,
                order_type=order_type,
                multiplier=mult,
            ) == pytest.approx(manual_ev / contracts, abs=1e-9)

    def test_ev_sign_for_positive_and_negative_edge(self) -> None:
        # Fair coin bought at 50c as taker has negative EV equal to the taker fee
        assert expected_value(0.50, 0.50, contracts=100, order_type="taker") == pytest.approx(
            -1.75, abs=1e-9
        )
        # 55% true edge at 50c for 100 contracts: +$5.00 gross - $1.75 taker fee = +$3.25
        assert expected_value(0.55, 0.50, contracts=100, order_type="taker") == pytest.approx(
            3.25, abs=1e-9
        )
        # Same edge as zero-fee maker: full +$5.00
        assert expected_value(0.55, 0.50, contracts=100, order_type="maker") == pytest.approx(
            5.00, abs=1e-9
        )
        # Same edge as M=1 maker (ATP/WTA): +$5.00 - $0.44 = +$4.56
        assert expected_value(
            0.55, 0.50, contracts=100, order_type="maker", multiplier=1.0
        ) == pytest.approx(4.56, abs=1e-9)


class TestInputValidation:
    """Verify clear ValueErrors for invalid inputs."""

    @pytest.mark.parametrize("bad_contracts", [0, -5, 1.5, True])
    def test_invalid_contracts(self, bad_contracts) -> None:
        with pytest.raises(ValueError):
            taker_fee(bad_contracts, 0.50)

    @pytest.mark.parametrize("bad_price", [-0.01, 1.01, float("nan"), float("inf"), True])
    def test_invalid_price(self, bad_price) -> None:
        with pytest.raises(ValueError):
            taker_fee(10, bad_price)

    def test_invalid_multiplier(self) -> None:
        with pytest.raises(ValueError):
            maker_fee(10, 0.50, multiplier=-0.5)

    def test_invalid_order_type(self) -> None:
        with pytest.raises(ValueError):
            order_fee(10, 0.50, order_type="invalid")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_prob", [-0.1, 1.2])
    def test_invalid_win_prob(self, bad_prob: float) -> None:
        with pytest.raises(ValueError):
            expected_value(bad_prob, 0.50, contracts=10)

    def test_invalid_round_to(self) -> None:
        with pytest.raises(ValueError):
            taker_fee(10, 0.50, round_to=CENT * 0)
