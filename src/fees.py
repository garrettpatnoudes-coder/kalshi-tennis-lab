"""Kalshi fee, break-even probability, and expected value (EV) calculations.

This module implements Kalshi's published quadratic trading fee formulas using
exact ``Decimal`` arithmetic so floating-point rounding glitches never distort
cent round-ups:

- Taker fee: ``round_up(M * 0.07 * C * P * (1 - P))`` (default ``M = 1``)
- Maker fee: ``round_up(M * 0.0175 * C * P * (1 - P))`` (default ``M = 0``)

Notes on Kalshi fee details:
- ``P`` is the contract price in dollars (for example, 50 cents is ``0.50``).
- ``C`` is the integer number of contracts in the order.
- By default, fees round up to the nearest cent (``$0.01``), matching Kalshi's
  standard fee table and providing a conservative estimate for small paper
  orders. Pass ``round_to=CENTICENT`` (``$0.0001``) to model Kalshi's direct
  member balance precision.
- Some tennis series (such as ``KXATPMATCH`` and ``KXWTAMATCH``) have
  ``fee_type="quadratic_with_maker_fees"`` and therefore require ``M = 1`` on
  maker orders, whereas Challenger and ITF series currently use ``M = 0``.
- Kalshi charges no fee at contract settlement.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_CEILING
from typing import Literal

TAKER_RATE = Decimal("0.07")
MAKER_RATE = Decimal("0.0175")

CENT = Decimal("0.01")
CENTICENT = Decimal("0.0001")

OrderType = Literal["taker", "maker"]
Number = int | float | Decimal


def _to_decimal(value: Number, name: str) -> Decimal:
    """Convert a numeric input to a finite Decimal, rejecting booleans."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not a boolean.")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{name} must be a valid number, got {value!r}.") from exc
    if not dec.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return dec


def _validate_contracts(contracts: int) -> int:
    """Ensure contract count is a positive integer."""
    if isinstance(contracts, bool) or not isinstance(contracts, int) or contracts < 1:
        raise ValueError(f"contracts must be a positive integer, got {contracts!r}.")
    return contracts


def _validate_price(price: Number) -> Decimal:
    """Ensure contract price in dollars is between $0.00 and $1.00 inclusive."""
    dec = _to_decimal(price, "price")
    if dec < Decimal("0") or dec > Decimal("1"):
        raise ValueError(f"price must be between 0.0 and 1.0 dollars, got {price!r}.")
    return dec


def _validate_multiplier(multiplier: Number) -> Decimal:
    """Ensure fee multiplier M is non-negative."""
    dec = _to_decimal(multiplier, "multiplier")
    if dec < Decimal("0"):
        raise ValueError(f"multiplier must be non-negative, got {multiplier!r}.")
    return dec


def _validate_probability(win_prob: Number) -> Decimal:
    """Ensure win probability is between 0.0 and 1.0 inclusive."""
    dec = _to_decimal(win_prob, "win_prob")
    if dec < Decimal("0") or dec > Decimal("1"):
        raise ValueError(f"win_prob must be between 0.0 and 1.0, got {win_prob!r}.")
    return dec


def _validate_increment(round_to: Decimal) -> Decimal:
    """Ensure rounding increment is a positive Decimal (e.g., CENT or CENTICENT)."""
    dec = _to_decimal(round_to, "round_to")
    if dec <= Decimal("0"):
        raise ValueError(f"round_to must be positive, got {round_to!r}.")
    return dec


def round_up_fee(raw_fee: Decimal, increment: Decimal = CENT) -> Decimal:
    """Round a positive raw fee up to the next multiple of ``increment``."""
    inc = _validate_increment(increment)
    if raw_fee <= Decimal("0"):
        return Decimal("0").quantize(inc)
    return raw_fee.quantize(inc, rounding=ROUND_CEILING)


def taker_fee(
    contracts: int,
    price: Number,
    multiplier: Number = 1.0,
    round_to: Decimal = CENT,
) -> float:
    """Calculate the Kalshi taker fee in dollars.

    Formula: ``round_up(multiplier * 0.07 * C * P * (1 - P))``

    Args:
        contracts: Number of contracts (C >= 1).
        price: Contract price in dollars (0.0 <= P <= 1.0).
        multiplier: Series fee multiplier (defaults to 1.0 for standard markets).
        round_to: Rounding increment in dollars (defaults to ``CENT`` = $0.01).

    Returns:
        Total order fee in dollars as a float.
    """
    c = Decimal(_validate_contracts(contracts))
    p = _validate_price(price)
    m = _validate_multiplier(multiplier)
    raw = m * TAKER_RATE * c * p * (Decimal("1") - p)
    return float(round_up_fee(raw, increment=round_to))


def maker_fee(
    contracts: int,
    price: Number,
    multiplier: Number = 0.0,
    round_to: Decimal = CENT,
) -> float:
    """Calculate the Kalshi maker fee in dollars.

    Formula: ``round_up(multiplier * 0.0175 * C * P * (1 - P))``

    Args:
        contracts: Number of contracts (C >= 1).
        price: Contract price in dollars (0.0 <= P <= 1.0).
        multiplier: Series maker fee multiplier (defaults to 0.0; set to 1.0
            for series with ``fee_type="quadratic_with_maker_fees"``).
        round_to: Rounding increment in dollars (defaults to ``CENT`` = $0.01).

    Returns:
        Total order fee in dollars as a float.
    """
    c = Decimal(_validate_contracts(contracts))
    p = _validate_price(price)
    m = _validate_multiplier(multiplier)
    raw = m * MAKER_RATE * c * p * (Decimal("1") - p)
    return float(round_up_fee(raw, increment=round_to))


def order_fee(
    contracts: int,
    price: Number,
    order_type: OrderType = "taker",
    multiplier: Number | None = None,
    round_to: Decimal = CENT,
) -> float:
    """Calculate either a taker or maker fee in dollars.

    When ``multiplier`` is omitted (``None``), taker orders default to ``1.0``
    and maker orders default to ``0.0``.
    """
    if order_type == "taker":
        m = 1.0 if multiplier is None else multiplier
        return taker_fee(contracts=contracts, price=price, multiplier=m, round_to=round_to)
    if order_type == "maker":
        m = 0.0 if multiplier is None else multiplier
        return maker_fee(contracts=contracts, price=price, multiplier=m, round_to=round_to)
    raise ValueError(f"order_type must be 'taker' or 'maker', got {order_type!r}.")


def break_even_probability(
    price: Number,
    contracts: int = 1,
    order_type: OrderType = "taker",
    multiplier: Number | None = None,
    round_to: Decimal = CENT,
) -> float:
    """Return the minimum win probability needed to break even (EV = $0).

    Assuming the position is held to settlement ($1.00 payout on a win, $0.00
    on a loss, zero settlement fee):

        break_even_prob = P + (order_fee / C)

    Notice that for small contract counts (e.g., ``contracts=1``), rounding up
    to the nearest cent increases the per-contract fee and raises the required
    break-even win rate compared to larger orders.
    """
    c = _validate_contracts(contracts)
    p = _validate_price(price)
    fee = Decimal(
        str(
            order_fee(
                contracts=c,
                price=p,
                order_type=order_type,
                multiplier=multiplier,
                round_to=round_to,
            )
        )
    )
    return float(p + (fee / Decimal(c)))


def expected_value(
    win_prob: Number,
    price: Number,
    contracts: int = 1,
    order_type: OrderType = "taker",
    multiplier: Number | None = None,
    round_to: Decimal = CENT,
) -> float:
    """Calculate total expected profit (EV) in dollars for holding to settlement.

    When buying ``C`` contracts at price ``P`` with total fee ``F``:
    - If the contract wins (probability ``win_prob``): net profit is ``C*(1 - P) - F``.
    - If the contract loses (probability ``1 - win_prob``): net loss is ``-(C*P + F)``.

    Combining both outcomes simplifies cleanly to:

        EV = C * (win_prob - P) - F

    Returns:
        Expected profit in dollars (positive = +EV, negative = -EV).
    """
    c = _validate_contracts(contracts)
    p = _validate_price(price)
    prob = _validate_probability(win_prob)
    fee = Decimal(
        str(
            order_fee(
                contracts=c,
                price=p,
                order_type=order_type,
                multiplier=multiplier,
                round_to=round_to,
            )
        )
    )
    ev = Decimal(c) * (prob - p) - fee
    return float(ev)


def expected_value_per_contract(
    win_prob: Number,
    price: Number,
    contracts: int = 1,
    order_type: OrderType = "taker",
    multiplier: Number | None = None,
    round_to: Decimal = CENT,
) -> float:
    """Calculate expected profit (EV) per contract in dollars for an order of size ``contracts``."""
    total_ev = expected_value(
        win_prob=win_prob,
        price=price,
        contracts=contracts,
        order_type=order_type,
        multiplier=multiplier,
        round_to=round_to,
    )
    return total_ev / contracts
