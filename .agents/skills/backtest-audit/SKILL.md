---
name: backtest-audit
description: >-
  Use this skill when designing, reviewing, or auditing a tennis backtest or
  probability model to verify zero future-data leakage, realistic Kalshi fees,
  bid/ask spread modeling, and proper settlement rules.
---

# Backtest Audit

Audit any historical tennis simulation or model before trusting its backtest results.

## Audit Checklist

1. **Chronological Ordering & Leakage Check**
   - Verify all matches are sorted strictly by match start timestamp.
   - Confirm every feature (Elo, rolling win rate, fatigue, rankings, odds) uses only data strictly earlier than the match decision timestamp.
   - Confirm train/validation/test splits are strictly chronological (never random k-fold across dates).
2. **Fee & Spread Realism**
   - Confirm taker trades pay Kalshi's exact taker fee from `src/fees.py` (`round_up(0.07 * C * P * (1 - P))`).
   - Confirm maker trades use each series' true maker multiplier (`M = 1` where `quadratic_with_maker_fees`, `M = 0` otherwise) and model realistic partial/missed fills rather than assuming 100% fills at the bid.
   - Confirm entry prices reflect the realistic ask (taker) or bid (maker), never midpoint prices.
3. **Retirement & Walkover Handling**
   - Verify retired matches (after 1+ point played) settle to the official recorded winner rather than being dropped or voided.
   - Verify walkovers (0 points played) follow tour-specific Kalshi rules (fair price on ATP/WTA/Challenger; `$0.50` on ITF) and are flagged separately in sensitivity analysis.
4. **Statistical Sanity**
   - Check sample size, Brier score / log loss calibration, max drawdown, and performance split by tour (ATP, WTA, Challenger, ITF) and price bucket.
   - Verify all math helpers have passing `pytest` unit tests.
5. Output a clear **PASS / FAIL** audit report with specific fixes required for any failed check.
