---
name: kalshi-market-scan
description: >-
  Use this skill when scanning live open Kalshi tennis markets (ATP, WTA,
  Challenger, ITF), inspecting spreads and fee drag, or saving a timestamped
  read-only market snapshot to data/raw/.
---

# Kalshi Tennis Market Scan

Scan Kalshi's public read-only API for active tennis markets and inspect liquidity, spreads, fees, and settlement rules before considering any paper trade.

## Guardrails

- Read-only public endpoints only (`https://external-api.kalshi.com/trade-api/v2`). Never place live orders or request Kalshi API keys.
- Verify each series' `fee_type` (`quadratic` vs `quadratic_with_maker_fees`) and each market's `rules_primary` / `rules_secondary`.

## Procedure

1. Run the read-only market scanner from the repository root:
   ```bash
   python3 -m src.kalshi_client --save
   ```
   Optional filters (when supported): `--series KXATPMATCH KXWTAMATCH` or `--limit 30`.
2. Inspect the summary table for:
   - **Bid/Ask Spread:** Flag wide spreads (e.g., > \$0.04) where crossing the ask destroys edge.
   - **Volume & Liquidity:** Prioritize markets with active volume and non-zero bid/ask quotes on both sides.
   - **Taker vs. Maker Fees:** Note the per-contract taker fee and check whether the series charges maker fees (`quadratic_with_maker_fees` on ATP/WTA singles vs `quadratic` on Challenger/ITF).
3. Verify that the raw JSON snapshot was written to `data/raw/` with a UTC timestamp.
4. Before recording any candidate paper trade, check `rules_primary` and `rules_secondary` in the saved snapshot to confirm retirement and walkover settlement terms for that exact contract.
5. Summarize the top liquid, tight-spread matches in plain English for review.
