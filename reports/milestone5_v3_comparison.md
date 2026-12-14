# Milestone 5 Comparison Report — Model V3 (Games-Margin + Serve/Return + Multi-Tier) vs. V2 vs. M2 vs. Pinnacle

*Generated UTC: 2026-12-14 07:01:42Z | Strictly out-of-sample evaluation (`2023-01-01` onward, N = 16,091 exact Tour matches with Pinnacle closing odds).*

## Executive Verdict (Brutal Honesty)

- **V3 delivered the biggest jump in probability accuracy yet, closing 62.0% of the M2→Pinnacle Brier gap (54.4% of the remaining V2→Pinnacle gap):** Out-of-sample Brier dropped from **0.2186** (M2) → **0.2159** (M3 V2) → **0.2084** (M5 V3, **-0.0075** vs V2, **-0.0102** vs M2). Log Loss improved from **0.6199** → **0.6020** (**-0.0179**), Accuracy rose from **64.87%** → **66.67%**, and ECE remained tight at **1.05%** (Pinnacle benchmark: `0.2021` Brier, `0.5873` Log Loss, `68.09%` Acc).
- **Every new V3 signal genuinely moved the needle out-of-sample:** Games-Margin alone improved Tour V2 Brier by **-0.0019**, Serve/Return Strength alone improved Tour V2 Brier by **-0.0023**, and adding Challenger/Qualifying/ITF history alone improved V2 Brier by **-0.0054**. Combining all three cleanly stacked to **-0.0075** Brier improvement!
- **Honest Kalshi P&L reality check against sharp Pinnacle closing odds:** M5 V3 + Full Anti-Trap (`<=15%` max disagreement cap + no recent ret/layoff) improved simulated Taker Net P&L from **-$3,762.44** (M2, -8.85% ROI) and **-$2,101.36** (M3 V2 Anti-Trap, -8.28% ROI) to **-$1,898.00** (-7.84% ROI across 5,391 trades). Conservative adverse-selection Maker (`M=1`, 35%W/65%L fills) finished at **-$6,210.59** (-28.68% ROI). Bottom line: V3 is dramatically stronger than M2/V2, yet **still cannot beat Pinnacle's liquid ATP/WTA closing line after Kalshi fees and spread** — which confirms why our real live paper-trading edge hypothesis belongs in **(a) softer Kalshi Challenger/ITF markets** (now covered by V3!) and **(b) Context Scout pre-match news**.

## 1. Apples-to-Apples Out-of-Sample Scoreboard (2023–2026, Exact Same 16,091 Matches)

- **Calibration training window:** `2019-01-01` – `< 2023-01-01` (**18,816** non-walkover Tour matches; total multi-tier pre-test burn-in = 241,222 matches).
- **Test window:** strictly `>= 2023-01-01` (zero parameters fit or tuned on `2023–2026`).

| Slice | Matches | M2 Acc | V2 Acc | V3 Acc | Market Acc | M2 Brier | V2 Brier | V3 Brier (Δ vs V2) | Market Brier | V3 LogLoss (Δ vs V2) | Market LogLoss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (ATP + WTA)** | 16,091 | 64.76% | 64.87% | **66.67%** | 68.09% | 0.2186 | 0.2159 | **0.2084** (-0.0075) | 0.2021 | **0.6020** (-0.0179) | 0.5873 |
| Tour: ATP | 8,317 | 64.43% | 64.15% | **66.14%** | 68.02% | 0.2205 | 0.2175 | **0.2102** (-0.0073) | 0.2024 | **0.6055** (-0.0177) | 0.5877 |
| Tour: WTA | 7,774 | 65.12% | 65.64% | **67.24%** | 68.17% | 0.2165 | 0.2141 | **0.2064** (-0.0077) | 0.2018 | **0.5983** (-0.0182) | 0.5869 |
| Surface: Hard | 9,672 | 64.74% | 64.67% | **66.61%** | 67.63% | 0.2187 | 0.2159 | **0.2087** (-0.0073) | 0.2032 | **0.6026** (-0.0173) | 0.5897 |
| Surface: Clay | 4,667 | 64.84% | 64.92% | **66.94%** | 69.18% | 0.2181 | 0.2151 | **0.2065** (-0.0087) | 0.1981 | **0.5976** (-0.0208) | 0.5781 |
| Surface: Grass | 1,752 | 64.67% | 65.81% | **66.27%** | 67.72% | 0.2193 | 0.2175 | **0.2118** (-0.0057) | 0.2068 | **0.6104** (-0.0136) | 0.5984 |

## 2. Ablation Study — Games-Margin vs. Serve/Return vs. Challenger/Qual/ITF History

Every variant below was calibrated **strictly on 2019–2022 Tour matches** and evaluated untouched on the **exact same 16,091 out-of-sample 2023–2026 matches**. Negative Δ Brier / Δ Log Loss = genuine out-of-sample gain.

| Model Variant | Accuracy | Brier Score | Δ Brier vs M2 | Δ Brier vs V2 | Log Loss | Δ Log Loss vs V2 | Calib. Error (ECE) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Milestone 2 Baseline Elo (Tour-only, raw) | 64.76% | 0.2186 | +0.0000 | +0.0027 | 0.6269 | +0.0069 | 3.72% |
| 2. Milestone 3 V2 Calibrated (Tour-only) | 64.87% | 0.2159 | -0.0027 | +0.0000 | 0.6199 | +0.0000 | 0.90% |
| 3. V2 + Games-Margin only (Tour-only) | 65.22% | 0.2140 | -0.0046 | -0.0019 | 0.6155 | -0.0044 | 0.88% |
| 4. V2 + Serve/Return Strength only (Tour-only) | 65.54% | 0.2136 | -0.0050 | -0.0023 | 0.6144 | -0.0056 | 1.67% |
| 5. V2 + Games-Margin + Serve/Return (Tour-only) | 65.58% | 0.2134 | -0.0052 | -0.0024 | 0.6140 | -0.0059 | 1.54% |
| 6. V2 + Challenger/Qual/ITF History only (Tier-scaled) | 66.09% | 0.2105 | -0.0081 | -0.0054 | 0.6069 | -0.0130 | 0.73% |
| 7. V2 + Multi-Tier History + Games-Margin (no Serve/Return) | 66.55% | 0.2093 | -0.0093 | -0.0066 | 0.6041 | -0.0158 | 0.99% |
| 8. V2 + Multi-Tier History + Serve/Return (no Games-Margin) | 66.55% | 0.2085 | -0.0101 | -0.0073 | 0.6023 | -0.0176 | 0.99% |
| 9. **Milestone 5 V3 Full Model (All Upgrades)** | 66.67% | 0.2084 | -0.0102 | -0.0075 | 0.6020 | -0.0179 | 1.05% |
| Benchmark: De-vigged Pinnacle Closing Odds | 68.09% | 0.2021 | -0.0165 | -0.0138 | 0.5873 | -0.0326 | 0.75% |

### Fitted V3 Logistic Calibration Weights (Learned Strictly on 2019–2022 Tour Matches)

| V3 Feature (`Player A − Player B`, Zero Intercept) | Fitted Weight | Plain-English Meaning |
| :--- | ---: | :--- |
| `overall_elo_diff` | `+1.7422` | Tier-scaled overall Elo gap divided by 400 (win/loss ladder across Tour/Chall/ITF) |
| `surface_adj_diff` | `+1.7492` | Surface-specific Elo premium above overall Elo divided by 400 |
| `bo5_boost` | `+0.9223` | Extra best-of-5 log-odds amplification at ATP Grand Slams |
| `layoff_diff` | `-0.3727` | Penalty for returning from >75 days off (`log1p((days-75)/30)`) |
| `recent_retirement_diff` | `-0.1664` | Carryover penalty when a player retired in their last 1–2 matches |
| `matches_14d_diff` | `+0.1803` | Recent match-sharpness / 14-day match count (`diff / 5`) |
| `sets_7d_diff` | `-0.0551` | Acute 7-day set workload (`diff / 10`) |
| `games_margin_adj_diff` | `+0.7371` | **NEW V3:** Continuous games-dominance Elo minus overall Elo (`diff / 400`, 6-1 6-2 > 7-6 6-7 7-6) |
| `hold_break_diff` | `-0.1482` | **NEW V3:** Opponent-adjusted Serve-Hold % + Return-Break % edge (shrunk to 0 when box-score missing) |
| `svpt_retpt_diff` | `+0.9643` | **NEW V3:** Opponent-adjusted Serve-Points-Won % + Return-Points-Won % edge (shrunk to 0 when missing) |

## 3. 10-Bucket Calibration Table — M2 vs. M3 V2 vs. M5 V3 vs. Pinnacle

| Bucket | V3 Count | V3 Pred | V3 Actual | V3 Err | V2 Err | M2 Err | Market Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|  0%– 10% | 280 | 6.39% | 8.57% | +2.18% | +5.87% | +4.47% | +0.58% |
| 10%– 20% | 805 | 15.74% | 18.01% | +2.28% | +1.82% | +9.23% | +0.21% |
| 20%– 30% | 1,609 | 25.38% | 24.67% | -0.71% | +0.59% | +5.45% | -0.39% |
| 30%– 40% | 2,227 | 35.30% | 37.22% | +1.93% | +0.83% | +4.02% | -0.80% |
| 40%– 50% | 2,688 | 45.02% | 45.42% | +0.40% | +0.45% | +1.03% | +0.43% |
| 50%– 60% | 2,781 | 54.95% | 55.16% | +0.21% | -1.16% | -1.44% | -0.63% |
| 60%– 70% | 2,437 | 64.98% | 64.34% | -0.64% | +0.28% | -4.13% | +0.25% |
| 70%– 80% | 1,766 | 74.71% | 73.44% | -1.26% | +0.82% | -5.40% | -0.80% |
| 80%– 90% | 1,118 | 84.60% | 87.12% | +2.52% | +2.83% | -3.53% | +2.49% |
| 90%–100% | 380 | 93.34% | 95.26% | +1.93% | +2.48% | -0.69% | +3.06% |

## 4. Hypothetical Kalshi Trade Simulation (`src/fees.py`, Exact Same 2023–2026 Trade Universe)

- **Settings:** `10` contracts/trade, `>=3%` net EV threshold after exact Kalshi fees, `+$0.01` half-spread on taker Yes Ask, `-$0.01` half-spread on maker Yes Bid (`M=1` ATP/WTA maker fee schedule; `M=0` Challenger/ITF ref shown separately).

| Scenario | Eff. Trades | Win Rate | Gross P&L | Kalshi Fees | Net P&L | ROI | Max Drawdown | Ret. Trades (Net P&L) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 Baseline — Taker @ Ask (>=3% edge, unfiltered) | 8,881.0 | 43.61% | -$2,403.48 | $1,358.96 | **-$3,762.44** | -8.85% | $3,834.38 (383.4%) | 263 (-$296.04) |
| M3 V2 — Taker + Full Anti-Trap (Cap <=15% + No Ret/Layoff) | 6,548.0 | 35.55% | -$1,141.63 | $959.73 | **-$2,101.36** | -8.28% | $2,254.09 (220.8%) | 182 (+$2.83) |
| M5 V3 — Taker @ Ask (>=3% edge, unfiltered) | 6,279.0 | 40.40% | -$1,458.47 | $958.28 | **-$2,416.75** | -8.69% | $2,454.88 (240.1%) | 170 (-$136.56) |
| M5 V3 — Taker + Full Anti-Trap (Cap <=15% + No Ret/Layoff) | 5,391.0 | 41.36% | -$1,075.76 | $822.24 | **-$1,898.00** | -7.84% | $1,940.77 (190.5%) | 142 (-$89.29) |
| M5 V3 — Maker @ Bid (M=1 ATP/WTA, adverse fill 35%W/65%L, Full Anti-Trap) | 5,288.8 | 29.09% | -$5,992.15 | $218.43 | **-$6,210.59** | -28.68% | $6,216.06 (620.4%) | 288 (-$199.87) |
| M5 V3 — Maker @ Bid (M=1 ATP/WTA, 100% fill UPPER BOUND, Full Anti-Trap) | 10,168.0 | 43.24% | +$512.38 | $424.58 | **+$87.80** | +0.20% | $496.01 (41.8%) | 288 (+$3.83) |
| M5 V3 — Maker @ Bid (M=0 Challenger/ITF ref, 50% fill, Full Anti-Trap) | 5,457.5 | 43.67% | +$281.52 | $0.00 | **+$281.52** | +1.20% | $187.29 (15.8%) | 312 (+$6.30) |

- **M5 V3 Full Anti-Trap Filter blocks (`Taker`):** skipped **688** extreme-disagreement trades (`>15%`), **162** recent-retirement traps, and **38** long-layoff (`>75d`) traps.
- **Walkover sensitivity (`M5 V3 Full Anti-Trap Taker`):** 43 walkovers (-$10.54 under ATP/WTA fair-price resolution).

## 5. Multi-Tier Historical Coverage & Data Hygiene

- **Total multi-tier normalized matches:** **514,406** (`2018-01-01` to `2026-12-13`)
- **Tier breakdown:** Tour = `48,569` | Qualifying = `134,878` | Challenger = `63,346` | ITF = `267,613`
- **Feature coverage (strictly nullable — NEVER `.fillna(0)`):** Games won/lost = `496,231` (96.5%) | Serve points = `186,368` (36.2%) | Service games/holds = `185,182` (36.0%) | Placeholder-zero rows = `0` (must be 0).

## 6. `backtest-audit` Checklist Result (Milestone 5 V3)

| Audit Check | Status | Evidence / Notes |
| :--- | :---: | :--- |
| Chronological ordering & zero date inversions (Tour & Full Multi-Tier) | **PASS** | 0 inversions across 44,657 Tour and 514,406 multi-tier matches. |
| Strict pre-test fitting (zero 2023–2026 leakage) | **PASS** | All V3 calibration weights fit strictly on `2019-01-01` – `< 2023-01-01` (18,816 Tour matches). Verified by bit-for-bit V3 anti-leakage pytest. |
| Strict null handling for missing box-score stats (zero `.fillna(0)`) | **PASS** | 0 invalid placeholder-zero serve/return rows across 514,406 matches; missing stats leave serve/return ratings untouched and shrink cleanly to 0. |
| Tier-aware rating ladder & anti-inflation anchor | **PASS** | Tier initial Elo (`Tour: 1500, Qual: 1450, Chall: 1400, ITF: 1250`) and tier K-weights (`1.0 / 0.85 / 0.80 / 0.55`); layoff decay pulls toward each player's own tier anchor. |
| Exact Kalshi taker & series-accurate `M=1` ATP/WTA maker fees | **PASS** | Uses `src/fees.py` exact cent-rounded taker and `M=1` maker formulas; `M=0` Challenger/ITF reference shown separately. |
| Realistic bid/ask spread & maker adverse-selection fills | **PASS** | Taker crosses Yes Ask (`+$0.01`); maker rests at Yes Bid (`-$0.01`) with 35%W/65%L adverse-selection test alongside 100%-fill upper bound. |
| Kalshi retirement & walkover settlement rules | **PASS** | Post-first-point retirements settle Yes to official winner (never voided); walkovers do not update ratings and settle at ATP/WTA fair price. |
| Apples-to-apples ablation & out-of-sample Brier verification | **PASS** | Exact same N=16,091; V3 lowered Brier vs V2 (0.2159 → 0.2084) and vs M2 (0.2186 → 0.2084). |
| Economic profitability gate (V3 vs. Pinnacle Closing + Kalshi Friction) | **FAIL** | Methodology PASSED every leakage, hygiene, and realism check, and V3 delivered a major accuracy jump, but **V3 still FAILED the profitability gate vs. Pinnacle main-tour closing lines** (Brier 0.2084 vs Market 0.2021; Anti-Trap Taker Net P&L -$1,898.00). Keep paper-trading focused on softer Kalshi Challenger/ITF markets and Context Scout news. |

**Overall Audit Verdict:** **PASS (Zero-Leakage, Multi-Tier Hygiene & V3 Upgrade Verified)** / **FAIL (Economic Profitability vs. Pinnacle Closing Line)**.
