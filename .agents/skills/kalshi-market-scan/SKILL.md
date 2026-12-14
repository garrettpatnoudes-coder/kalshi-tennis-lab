---
name: kalshi-market-scan
description: >-
  Use this skill when scanning live open Kalshi tennis markets (ATP, WTA,
  Challenger, ITF), logging snapshots to ledger/paper_trades.db, flagging
  calibrated V2 paper-trade candidates, or identifying unmatched player names
  for data/processed/player_aliases.json.
---

# Kalshi Tennis Market Scan

Scan Kalshi's public read-only API, store every live market snapshot in `ledger/paper_trades.db`, and flag only high-confidence, anti-trap-filtered V2 paper-trade candidates.

## Guardrails

- **Strictly paper-trading and read-only:** Only call Kalshi's unauthenticated public endpoints (`https://external-api.kalshi.com/trade-api/v2`). Never place live orders or request Kalshi trading credentials.
- **Never fake a 1500 Elo for unknown players:** Unmatched, ambiguous, low-history (`<10` prior matches), or unknown-surface markets must be logged to `market_snapshots` with their explicit `coverage_status` and skipped for paper trades.
- Verify each candidate market's `rules_primary` and `rules_secondary` (retirement vs. pre-start walkover rules differ across ATP/WTA/Challenger vs. ITF).

## Procedure

1. Run the live paper-trader scanner from the repository root:
   ```bash
   python3 -m src.paper_trader --scan
   ```
   Optional flags: `--series KXATPMATCH KXWTAMATCH`, `--contracts 10`, `--edge-threshold 0.03`, `--max-spread 0.04`, `--include-doubles`.
   (To also save a raw JSON dump under `data/raw/`, run `python3 -m src.kalshi_client --save`.)
2. Inspect the console summary and report in plain English:
   - Total live snapshots saved to `ledger/paper_trades.db` and the breakdown by `coverage_status` (`matched`, `unrated_player`, `low_history`, `ambiguous_name`, `unknown_surface`).
   - Any newly logged **candidate paper trades** (`taker` and `maker` entries tracked separately), noting entry price, spread, Kalshi fee (`M=1` maker fees on `KXATPMATCH`/`KXWTAMATCH`, `M=0` on Challenger/ITF), V2 probability, and net edge per contract.
   - Any **recurring unmatched or ambiguous main-tour player names** that should be added to `data/processed/player_aliases.json` (only add an alias when you are 100% certain it refers to the same player in our historical Elo database).
3. If new candidate trades are logged with `scout_status = 'pending'`, hand them off to the `tennis-context-scout` skill before trusting any trade.
