---
name: kalshi-market-scan
description: >-
  Use this skill when scanning live open Kalshi tennis markets (ATP, WTA,
  Challenger, ITF), syncing ledger/paper_trades.db via ledger-data, flagging
  calibrated V3 paper-trade candidates, or identifying unmatched player names
  for data/processed/player_aliases.json.
---

# Kalshi Tennis Market Scan

Sync the persistent paper-trading ledger from `ledger-data`, scan Kalshi's public read-only API using our calibrated multi-tier V3 Elo model, and push updated snapshots and candidates back to `ledger-data`.

## Guardrails

- **Strictly paper-trading and read-only:** Only call Kalshi's unauthenticated public endpoints (`https://external-api.kalshi.com/trade-api/v2`). Never place live orders or request Kalshi trading credentials.
- **Never fake a 1500 Elo for unknown players:** Unmatched, ambiguous, low-history (`<10` prior matches), or unknown-surface markets must be logged to `market_snapshots` with their explicit `coverage_status` and skipped for paper trades.
- **Never push ledger files to `main`:** Always use `python3 -m src.ledger_sync` so `ledger/paper_trades.db` and `reports/live_scoreboard.md` persist ONLY on the dedicated `ledger-data` branch.

## Procedure

1. **Pull persistent ledger state** (safe no-op if `ledger-data` doesn't exist yet):
   ```bash
   python3 -m src.ledger_sync --pull
   ```
2. **Run the live paper-trader scanner** from the repository root:
   ```bash
   python3 -m src.paper_trader --scan
   ```
   Optional flags: `--series KXATPMATCH KXWTAMATCH`, `--contracts 10`, `--edge-threshold 0.03`, `--max-spread 0.04`, `--include-doubles`.
3. **Persist updated SQLite ledger back to `ledger-data`:**
   ```bash
   python3 -m src.ledger_sync --push
   ```
4. Inspect the console summary and report in plain English:
   - Total live snapshots saved to `ledger/paper_trades.db` and the breakdown by `coverage_status` (`matched`, `unrated_player`, `low_history`, `ambiguous_name`, `unknown_surface`).
   - Any newly logged **candidate paper trades** (`taker` and `maker` entries tracked separately), noting entry price, spread, Kalshi fee (`M=1` maker fees on `KXATPMATCH`/`KXWTAMATCH`, `M=0` on Challenger/ITF), V3 probability, and net edge per contract.
   - Any **recurring unmatched or ambiguous player names** that should be added to `data/processed/player_aliases.json`.
5. If new candidate trades are logged with `scout_status = 'pending'`, hand them off to the `tennis-context-scout` skill before trusting any trade.
