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
│   ├── elo_model.py                 # Leak-free overall + surface-specific Elo engine
│   └── backtest.py                  # Chronological walk-forward backtester & audit report
├── tests/
│   ├── test_fees.py                 # Unit tests for Kalshi fee and EV math
│   └── test_elo.py                  # Unit + anti-leakage tests for Elo & backtester
├── data/
│   ├── raw/                         # Cached raw snapshots & historical downloads (gitignored)
│   └── processed/                   # Normalized chronological match dataset (gitignored)
├── ledger/                          # Paper-trading ledger logs (future milestones)
├── reports/                         # Backtest, scouting & settlement reports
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

3. **Scan live open Kalshi tennis markets (read-only, no API key needed):**
   ```bash
   python3 -m src.kalshi_client --save
   ```
   Optional flags: `--limit 25`, `--series KXATPMATCH KXWTAMATCH`, `--include-doubles`.

4. **Build historical ATP/WTA dataset & run the chronological Elo backtests (Milestones 2 & 3):**
   ```bash
   python3 -m src.data_loader
   python3 -m src.backtest --mode milestone3
   ```
   This fits V2 Platt/logistic calibration strictly on 2019–2022, evaluates untouched out-of-sample on 2023–2026 against Pinnacle closing odds, runs the component ablation & anti-trap filter study, and saves the full comparison and `backtest-audit` scorecard to `reports/milestone3_v2_comparison.md` (pass `--mode milestone2` to regenerate the baseline report).

## Key Kalshi Rules Modeled Here

- **Taker fee:** `round_up(0.07 * C * P * (1 - P))`
- **Maker fee:** `round_up(M * 0.0175 * C * P * (1 - P))` (defaults to `M = 0`; ATP/WTA singles series such as `KXATPMATCH` and `KXWTAMATCH` use `M = 1` under `quadratic_with_maker_fees`)
- **Settlement rules:** Always inspect each contract's live `rules_primary` and `rules_secondary` fields—post-first-point retirements settle to the tour's official winner, while pre-start walkovers resolve to a fair price on ATP/WTA/Challenger and to `$0.50` on ITF.
