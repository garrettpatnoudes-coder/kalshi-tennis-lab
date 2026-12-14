# Kalshi Tennis Paper-Trading Lab — Permanent Guardrails

These rules apply to every task, script, analysis, and pull request in this repository. Never override or bypass them.

## 1. Strictly Paper-Trading Only

- **No live order placement.** Never write code that places, amends, cancels, or simulates authenticated orders against Kalshi's trading endpoints (`POST /portfolio/orders`, `DELETE /portfolio/orders`, etc.).
- **No live trading credentials.** Never ask the user for Kalshi API keys, private RSA keys, passwords, or account tokens, and never commit secrets or `.env` files.
- **Public read-only API only.** Only call unauthenticated, read-only public market-data endpoints (e.g., `GET /series`, `GET /events`, `GET /markets`, `GET /markets/{ticker}/orderbook`) via `https://external-api.kalshi.com/trade-api/v2`.
- All positions, fills, bankroll tracking, and P&L belong exclusively in local paper-trading files under `ledger/` and `reports/`.

## 2. Strict Chronological Backtesting (Zero Future-Data Leakage)

- **Point-in-time data only.** When evaluating a historical match or paper trade, every feature (rankings, Elo, surface win rates, recent form, fatigue, head-to-head, injuries, odds, and market prices) must be computed strictly from information available *before* the decision timestamp and *before* the match starts.
- **No random train/test splits on time-series matches.** Always split chronologically (train on earlier dates, validate/test on strictly later dates) and never normalize or fit scalers across future matches.
- **Timestamp every snapshot.** Save raw market snapshots in `data/raw/` with explicit UTC timestamps so entry prices and quotes are auditable.

## 3. Realistic Trading Friction and Kalshi Settlement Rules

- **Always include real Kalshi fees.** Never evaluate an edge using raw market prices alone:
  - Taker fee: `round_up(0.07 * C * P * (1 - P))`
  - Maker fee: `round_up(M * 0.0175 * C * P * (1 - P))` (where `M = 0` on series without maker fees, and `M = 1` on `quadratic_with_maker_fees` series such as `KXATPMATCH` and `KXWTAMATCH` — always check each series' `fee_type` and `fee_multiplier`).
- **Always model realistic bid/ask spread and liquidity.**
  - Crossing the book (taker) means buying at the **Yes Ask** (or selling at the **Yes Bid**), never at the midpoint.
  - Resting an order (maker) requires modeling realistic fill probability and adverse selection—never assume free instant fills at the bid.
  - Check quoted size and market volume before assuming a paper order can fill.
- **Always verify Kalshi's retirement, walkover, and postponement settlement rules** from each market's live `rules_primary` and `rules_secondary` fields before logging or settling a paper trade:
  - **Retirement / default / disqualification after the first point is played:** Resolves Yes for the player recorded as the official winner by the governing body (not voided like some sportsbooks).
  - **Walkover / withdrawal / cancellation before the first point is played:** Rules vary by tour—ATP, WTA, and Challenger markets typically resolve to a Kalshi-determined fair price, whereas ITF markets explicitly resolve both sides to `$0.50` per contract. Always inspect the market's exact `rules_secondary` text.
  - **Postponed / suspended matches:** Markets generally remain open until the rescheduled match finishes within the tournament window.

## 4. Clean Engineering and Beginner-Friendly Explanations

- **Keep modules small and focused.** Each file in `src/` should have one clear job, readable function names, type hints, and concise docstrings.
- **Test all math.** Every financial formula, fee rule, probability calculation, and PnL computation must have deterministic `pytest` unit tests under `tests/`.
- **Explain in plain English.** Whenever adding or editing files, explain what each file does, why the math/design works, and how to run it without assuming prior programming experience.
