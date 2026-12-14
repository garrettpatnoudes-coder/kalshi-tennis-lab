---
name: daily-settlement-review
description: >-
  Use this skill when settling completed paper trades, reconciling paper ledger
  P&L against official Kalshi market outcomes, and writing a daily review report.
---

# Daily Settlement Review

Reconcile open paper trades against final Kalshi market resolutions and summarize performance in plain English.

## Guardrails

- Paper-trading ledger only (`ledger/` and `reports/`). Never connect to live trading endpoints.
- Settle every contract strictly according to Kalshi's official market `result` and its recorded `rules_primary` / `rules_secondary` (especially for retirements, walkovers, or postponed matches).

## Procedure

1. Load open paper positions from `ledger/` and query Kalshi's public read-only market endpoint for each contract's current `status` and `result`.
2. For each settled contract:
   - Verify whether the match finished normally, ended in a retirement after play began, or ended in a pre-start walkover/cancellation.
   - Compute realized P&L including the exact Kalshi entry fee from `src/fees.py` (note: Kalshi charges no fee at settlement; early exits incur a second trading fee).
   - Compare entry price against closing line / pre-match price to measure Closing Line Value (CLV).
3. Keep postponed or suspended matches marked **OPEN** until Kalshi officially resolves them.
4. Update the paper-trading ledger in `ledger/` and save a plain-English daily summary to `reports/` covering:
   - Settled trades, win/loss count, gross P&L, total fees paid, and net P&L.
   - Any retirement/walkover edge cases encountered.
   - Key lessons learned for future paper trades.
