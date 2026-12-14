---
name: daily-settlement-review
description: >-
  Use this skill when settling completed Kalshi paper trades, syncing
  ledger/paper_trades.db and reports/live_scoreboard.md with ledger-data, and
  comparing Raw Model, Model + Context Scout, and Kalshi market prices.
---

# Daily Settlement Review

Pull the latest `ledger/paper_trades.db` from `ledger-data`, reconcile all open paper trades and snapshots against official Kalshi market outcomes, update `reports/live_scoreboard.md`, and push the updated ledger and scoreboard back to `ledger-data`.

## Guardrails

- **Read-only public API only:** Never connect to authenticated trading endpoints.
- **Official Kalshi settlement rules govern:** Grade every market strictly from Kalshi's `status`, `result`, and `settlement_value_dollars` (post-first-point retirements settle `$1.00` to the official winner; pre-start walkovers resolve to Kalshi's fair price on ATP/WTA/Challenger and `$0.50` on ITF; postponed matches stay `open` until finalized).
- **Zero closing-price leakage:** Always benchmark Brier score against the last *pre-settlement* Kalshi snapshot midpoint recorded in `market_snapshots`, never post-match `last_price`.
- **Never push ledger files to `main`:** Always sync via `python3 -m src.ledger_sync`.

## Procedure

1. **Pull persistent ledger state from `ledger-data`:**
   ```bash
   python3 -m src.ledger_sync --pull
   ```
2. **Run the settlement grader and scoreboard generator:**
   ```bash
   python3 -m src.paper_trader --settle
   ```
3. **Sync updated ledger and live scoreboard back to `ledger-data`:**
   ```bash
   python3 -m src.ledger_sync --push
   ```
4. Open and review `reports/live_scoreboard.md`, which compares all three forecasters head-to-head on running Brier score and simulated P&L:
   1. **Raw Calibrated Model (V3 / V2)**
   2. **Model + Context Scout** (using `scout_adjusted_prob` and excluding `skip` verdicts)
   3. **Kalshi Pre-Settlement Price**
5. Present a concise, plain-English daily summary covering:
   - Newly settled trades, win/loss count, Kalshi fees paid, and net P&L for both **Taker** and **Maker** paper books (all trades vs. Scout-active trades).
   - Whether Context Scout is improving Brier score and saving money by skipping traps.
   - Any open positions still awaiting settlement or Scout review.
