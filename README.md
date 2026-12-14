# Kalshi Tennis Paper-Trading Lab

A clean, modular, **strictly paper-trading** research lab for analyzing tennis prediction markets (ATP, WTA, Challenger, and ITF) on Kalshi.

> **Safety First:** This repository is strictly read-only against Kalshi's public market-data API. It never places live orders and never uses Kalshi trading API keys. See [AGENTS.md](AGENTS.md) for all permanent guardrails.

## Project Layout

```text
kalshi-tennis-lab/
├── AGENTS.md                        # Permanent safety, backtesting, and math guardrails
├── .agents/skills/                  # Reusable workflow runbooks for AI-assisted research
│   ├── kalshi-market-scan/SKILL.md
│   ├── tennis-context-scout/SKILL.md
│   ├── backtest-audit/SKILL.md
│   └── daily-settlement-review/SKILL.md
├── src/
│   ├── fees.py                      # Kalshi taker/maker fee, break-even, and EV math
│   └── kalshi_client.py             # Read-only public Kalshi tennis market scanner
├── tests/
│   └── test_fees.py                 # Unit tests for all fee and EV calculations
├── data/
│   ├── raw/                         # Timestamped raw JSON snapshots (gitignored)
│   └── processed/                   # Cleaned datasets for future milestones (gitignored)
├── ledger/                          # Paper-trading ledger logs (future milestones)
├── reports/                         # Plain-English scouting & settlement summaries
├── pytest.ini                       # Pytest configuration so `pytest` finds `src/`
└── requirements.txt
```

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the unit tests:**
   ```bash
   pytest
   ```

3. **Scan live open Kalshi tennis markets (read-only, no API key needed):**
   ```bash
   python3 -m src.kalshi_client
   ```
   Or save a UTC-timestamped raw JSON snapshot into `data/raw/`:
   ```bash
   python3 -m src.kalshi_client --save
   ```

   Useful optional flags:
   - `--limit 25` — show only the top 25 markets (sorted by volume, then tightest spread)
   - `--series KXATPMATCH KXWTAMATCH` — scan specific series tickers only
   - `--include-doubles` — include doubles match series in addition to singles

## Key Kalshi Rules Modeled Here

- **Taker fee:** `round_up(0.07 * C * P * (1 - P))`
- **Maker fee:** `round_up(M * 0.0175 * C * P * (1 - P))` (defaults to `M = 0`; ATP/WTA singles series such as `KXATPMATCH` and `KXWTAMATCH` use `M = 1` under `quadratic_with_maker_fees`)
- **Settlement rules:** Always inspect each contract's live `rules_primary` and `rules_secondary` fields—post-first-point retirements settle to the tour's official winner, while pre-start walkovers resolve to a fair price on ATP/WTA/Challenger and to `$0.50` on ITF.
