---
name: tennis-context-scout
description: >-
  Use this skill when gathering pre-match tennis context for pending Kalshi
  paper-trade candidates in ledger/paper_trades.db (injury news, recent
  retirements/medical timeouts, travel/surface switches, and weather), syncing
  with ledger-data, and recording a structured confirm/downgrade/skip verdict.
---

# Tennis Context Scout

Pull the latest `ledger/paper_trades.db` from `ledger-data`, research **only** the flagged pending trade candidates using strictly pre-match information, record structured verdicts back into SQLite, and push back to `ledger-data`.

## Guardrails

- **Strictly pre-match information only:** Record the UTC time of every check and never mix in live-score or post-match results.
- **Focus on traps pure math cannot see:** Because Kalshi settles post-first-point retirements to the official winner (`$1.00`) and settles pre-start walkovers differently on ATP/WTA/Challenger (fair price) vs. ITF (`$0.50`), physical readiness and sudden injury news are the #1 alpha & risk factor.
- **Never push ledger files to `main`:** Always sync via `python3 -m src.ledger_sync`.

## Procedure

1. **Pull persistent ledger state from `ledger-data`:**
   ```bash
   python3 -m src.ledger_sync --pull
   ```
2. **List pending paper-trade candidates from SQLite:**
   ```bash
   python3 -m src.paper_trader --list-pending
   ```
   If the list is empty (`[]`), stop and report that there are no pending candidates to scout.
3. For each pending candidate (`player_a` = our `Yes` side vs. `player_b` = opponent), run targeted web searches checking strictly pre-match signals:
   - **Injury / Physical Readiness:** Recent medical timeouts, taping, retirements, withdrawals, illness, or press-conference injury remarks for BOTH players.
   - **Travel & Surface Switch:** Quick continent/time-zone jumps or abrupt switches (e.g., clay → grass, outdoor → indoor hard) within the last 7 days.
   - **Workload / Fatigue:** Three-set marathons, late-night finishes, or simultaneous doubles runs.
   - **Weather & Conditions:** Rain delays (postponed matches stay open on Kalshi), extreme heat/humidity, wind, or altitude.
   - **Market Rules Check:** Inspect `rules_primary` and `rules_secondary` stored in `market_snapshots` for that ticker.
4. Choose a structured verdict for each pending `trade_id`:
   - `confirm` — No hidden injury/travel red flags; context supports or strengthens Model V3 (set `--adjusted-prob` equal to or slightly refined from the model probability).
   - `downgrade` — Minor concern (fatigue, awkward surface switch, weather) lowers confidence; supply a conservative `--adjusted-prob` closer to Kalshi's price.
   - `skip` — Material injury whisper, recent uncaptured retirement/MTO, or lineup/walkover red flag; exclude from the active Scout portfolio.
5. **Persist every verdict into `ledger/paper_trades.db`:**
   ```bash
   python3 -m src.paper_trader --update-scout \
     --trade-id <ID> \
     --status <confirm|downgrade|skip> \
     --adjusted-prob <0.00-1.00> \
     --notes "<concise 1-2 sentence pre-match rationale>"
   ```
6. **Sync updated verdicts back to `ledger-data`:**
   ```bash
   python3 -m src.ledger_sync --push
   ```
7. Summarize each scouted match and verdict in plain English for review.
