---
name: daily-settlement-review
description: >-
  Use this skill when settling completed Kalshi paper trades, reconciling
  ledger/paper_trades.db against official Kalshi market outcomes, and updating
  reports/live_scoreboard.md comparing Raw V2 Elo, V2 Elo + Context Scout, and
  Kalshi market prices.
---

# Daily Settlement Review

Reconcile all open paper trades and snapshots in `ledger/paper_trades.db` against official Kalshi market outcomes and update the running live scoreboard.

## Guardrails

- **Read-only public API only:** Never connect to authenticated trading endpoints.
- **Official Kalshi settlement rules govern:** Grade every market strictly from Kalshi's `status`, `result`, and `settlement_value_dollars` (post-first-point retirements settle `$1.00` to the official winner; pre-start walkovers resolve to Kalshi's fair price on ATP/WTA/Challenger and `$0.50` on ITF; postponed matches stay `open` until finalized).
- **Zero closing-price leakage:** Always benchmark Brier score against the last *pre-settlement* Kalshi snapshot midpoint recorded in `market_snapshots`, never post-match `last_price`.

## Procedure

1. Run the settlement grader and scoreboard generator from the repository root:
   ```bash
   python3 -m src.paper_trader --settle
   ```
2. Open and review `reports/live_scoreboard.md`, which compares all three forecasters head-to-head on running Brier score and simulated P&L:
   1. **Raw V2 Calibrated Elo**
   2. **V2 Elo + Context Scout** (using `scout_adjusted_prob` and excluding `skip` verdicts)
   3. **Kalshi Pre-Settlement Price**
3. Verify any settled trades involving retirements, walkovers (`scalar` / `$0.50`), or `void` statuses, and confirm postponed matches remain marked `open`.
4. Present a concise, plain-English daily summary covering:
   - Newly settled trades, win/loss count, Kalshi fees paid, and net P&L for both **Taker** and **Maker** paper books (all trades vs. Scout-active trades).
   - Whether Context Scout is improving Brier score and saving money by skipping traps.
   - Any open positions still awaiting settlement or Scout review.
