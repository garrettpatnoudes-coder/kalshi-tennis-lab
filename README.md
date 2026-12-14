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
│   ├── kalshi_client.py             # Read-only public Kalshi tennis market scanner
│   ├── data_loader.py               # Historical ATP/WTA match & Pinnacle odds loader
│   ├── elo_model.py                 # Leak-free overall + surface-specific Elo engine (V1/V2)
│   ├── backtest.py                  # Chronological walk-forward backtester & audit report
│   ├── player_matcher.py            # High-precision Kalshi-to-Elo player name matcher
│   └── paper_trader.py              # Live SQLite snapshot logger, paper ledger & settlement grader
├── tests/
│   ├── test_fees.py                 # Unit tests for Kalshi fee and EV math
│   ├── test_elo.py                  # Unit + anti-leakage tests for Elo V1/V2 & backtester
│   ├── test_player_matcher.py       # Unit tests for name matching & manual aliases
│   └── test_paper_trader.py         # Offline SQLite scan, anti-trap, scout & settlement tests
├── data/
│   ├── raw/                         # Cached raw snapshots & historical downloads (gitignored)
│   └── processed/                   # Normalized dataset (gitignored) + tracked player_aliases.json
├── ledger/                          # Local SQLite ledger ledger/paper_trades.db (gitignored)
├── reports/                         # Backtest reports & live_scoreboard.md
├── pytest.ini                       # Pytest configuration so `pytest` finds `src/`
└── requirements.txt
```

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run all unit & anti-leakage tests:**
   ```bash
   pytest
   ```

3. **Daily Paper-Trading Workflow (Milestone 4 — Strictly Paper Only):**
   ```bash
   # Step A: Scan live Kalshi markets, log snapshots to SQLite, and flag V2 candidates
   python3 -m src.paper_trader --scan

   # Step B: Inspect pending candidates & record Context Scout verdicts
   python3 -m src.paper_trader --list-pending
   python3 -m src.paper_trader --update-scout --trade-id 1 --status confirm --adjusted-prob 0.62 --notes "Clean pre-match check"

   # Step C: Settle finished markets & update reports/live_scoreboard.md
   python3 -m src.paper_trader --settle
   ```

4. **Historical Backtests & Ablation Reports (Milestones 2 & 3):**
   ```bash
   python3 -m src.data_loader
   python3 -m src.backtest --mode milestone3
   ```
   Saves the out-of-sample comparison and `backtest-audit` scorecard to `reports/milestone3_v2_comparison.md` (pass `--mode milestone2` for the baseline report).

## Key Kalshi Rules Modeled Here

- **Taker fee:** `round_up(0.07 * C * P * (1 - P))`
- **Maker fee:** `round_up(M * 0.0175 * C * P * (1 - P))` (defaults to `M = 0`; ATP/WTA singles series such as `KXATPMATCH` and `KXWTAMATCH` use `M = 1` under `quadratic_with_maker_fees`)
- **Settlement rules:** Always inspect each contract's live `rules_primary` and `rules_secondary` fields—post-first-point retirements settle to the tour's official winner, while pre-start walkovers resolve to a fair price on ATP/WTA/Challenger and to `$0.50` on ITF.
