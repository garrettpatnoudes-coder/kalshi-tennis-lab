# Milestone 3 Comparison Report — Calibrated Elo V2 vs. Milestone 2 Baseline vs. Pinnacle

*Generated UTC: 2026-12-14 06:13:57Z | Strictly out-of-sample evaluation (`2023-01-01` onward, N = 16,091 exact matches).*

## Executive Verdict (Brutal Honesty)

- **V2 meaningfully improved probability quality and slashed overconfidence, closing 16.5% of the Brier gap to Pinnacle:** Out-of-sample Brier improved from **0.2186** → **0.2159** (**-0.0027**), Log Loss improved from **0.6269** → **0.6199** (**-0.0069**), and Expected Calibration Error (ECE) dropped from **3.72%** → **0.90%** (Pinnacle benchmark: `0.2021` Brier, `0.5873` Log Loss, `0.75%` ECE).
- **Anti-trap trade filters dramatically cut dollar bleed and retirement losses, yet V2 STILL loses money against sharp Pinnacle closing odds after Kalshi fees and spread:** Unfiltered M2 taker lost **-$3,762.44** (-8.85% ROI, 8,881 trades). Unfiltered V2 taker improved to **-$3,581.56** (-10.43% ROI, 9,109 trades). Adding the Full Anti-Trap Filter (`<=15%` max disagreement cap + skip recent retirements & `>75d` layoffs) cut taker losses to **-$2,101.36** (-8.28% ROI across 6,548 trades) and slashed retirement-trade net losses from **-$296.04** (263 trades) down to **+$2.83** (182 trades).
- **Maker reality check:** Even with V2 + Full Anti-Trap, conservative adverse-selection maker trading (`M=1` ATP/WTA maker fee, 35%W/65%L fills) lost **-$6,310.63** (-32.06% ROI). Bottom line: match-score-only Elo (even well-calibrated) still cannot beat Pinnacle's closing line after Kalshi friction — which proves we need *new orthogonal information* (serve/return stats, live/opening market inefficiencies, or Challenger/ITF Kalshi mispricings) in Milestone 4.

## 1. Apples-to-Apples Out-of-Sample Scoreboard (2023–2026, Exact Same 16,091 Matches)

- **Calibration training window:** `2019-01-01` – `< 2023-01-01` (**18,816** non-walkover matches after `2018` warm-up; total pre-test burn-in = 24,781 matches).
- **Test window:** strictly `>= 2023-01-01` (zero parameters fit or tuned on `2023–2026`).

| Slice | Matches | M2 Acc | V2 Acc | Market Acc | M2 Brier | V2 Brier (Δ vs M2) | Market Brier | M2 LogLoss | V2 LogLoss (Δ vs M2) | Market LogLoss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (ATP + WTA)** | 16,091 | 64.76% | 64.87% | 68.09% | 0.2186 | **0.2159** (-0.0027) | 0.2021 | 0.6269 | **0.6199** (-0.0069) | 0.5873 |
| Tour: ATP | 8,317 | 64.43% | 64.15% | 68.02% | 0.2205 | **0.2175** (-0.0030) | 0.2024 | 0.6314 | **0.6232** (-0.0083) | 0.5877 |
| Tour: WTA | 7,774 | 65.12% | 65.64% | 68.17% | 0.2165 | **0.2141** (-0.0024) | 0.2018 | 0.6219 | **0.6164** (-0.0055) | 0.5869 |
| Surface: Hard | 9,672 | 64.74% | 64.67% | 67.63% | 0.2187 | **0.2159** (-0.0028) | 0.2032 | 0.6270 | **0.6199** (-0.0072) | 0.5897 |
| Surface: Clay | 4,667 | 64.84% | 64.92% | 69.18% | 0.2181 | **0.2151** (-0.0029) | 0.1981 | 0.6255 | **0.6184** (-0.0071) | 0.5781 |
| Surface: Grass | 1,752 | 64.67% | 65.81% | 67.72% | 0.2193 | **0.2175** (-0.0018) | 0.2068 | 0.6294 | **0.6240** (-0.0054) | 0.5984 |

## 2. Ablation Study — What Actually Helped vs. What Was Noise?

Every variant below was fit **strictly on 2019–2022** and scored untouched on the **exact same 16,091 out-of-sample matches (2023–2026)**. Negative Δ Brier / Δ Log Loss = genuine out-of-sample improvement.

| Model Variant | Accuracy | Brier Score | Δ Brier vs M2 | Log Loss | Δ Log Loss vs M2 | Calib. Error (ECE) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Milestone 2 Baseline Elo (raw) | 64.76% | 0.2186 | +0.0000 | 0.6269 | +0.0000 | 3.72% |
| 2. + Layoff Decay & Return K-Boost only (uncalibrated) | 64.83% | 0.2179 | -0.0007 | 0.6249 | -0.0019 | 3.23% |
| 3. + Platt Calibration only (1-param slope on M2 Elo) | 64.76% | 0.2169 | -0.0017 | 0.6220 | -0.0048 | 0.83% |
| 4. + Platt Calibration + Layoff Decay | 64.83% | 0.2166 | -0.0020 | 0.6214 | -0.0055 | 0.75% |
| 5. + Overall / Surface / Bo5 Re-weighting (+ Layoff Decay) | 64.76% | 0.2166 | -0.0019 | 0.6214 | -0.0054 | 0.76% |
| 6. + Calibration + Layoff/Ret/Fatigue features (no Elo decay) | 64.95% | 0.2161 | -0.0025 | 0.6205 | -0.0064 | 0.84% |
| 7. **Milestone 3 V2 Full Model (All Upgrades)** | 64.87% | 0.2159 | -0.0027 | 0.6199 | -0.0069 | 0.90% |
| Benchmark: De-vigged Pinnacle Closing Odds | 68.09% | 0.2021 | -0.0165 | 0.5873 | -0.0395 | 0.75% |

### Fitted V2 Logistic Calibration Weights (Learned Strictly on 2019–2022)

- Standalone Platt slope on raw M2 Elo log-odds: `0.7721` (values `< 1.0` confirm raw Elo was overconfident and needed probability shrinkage toward 50%).

| V2 Feature (`Player A − Player B`, Zero Intercept) | Fitted Weight | Plain-English Meaning |
| :--- | ---: | :--- |
| `overall_elo_diff` | `+1.7068` | Overall Elo gap divided by 400 (calibrated core skill slope) |
| `surface_adj_diff` | `+1.5338` | Surface-specific Elo premium above overall Elo divided by 400 |
| `bo5_boost` | `+0.8570` | Extra best-of-5 log-odds amplification at ATP Grand Slams |
| `layoff_diff` | `-0.2068` | Penalty for returning from >75 days off (`log1p((days-75)/30)`) |
| `recent_retirement_diff` | `-0.1948` | Carryover penalty when a player retired in their last 1–2 matches |
| `matches_14d_diff` | `+0.3400` | Recent match-sharpness / 14-day match count (`diff / 5`) |
| `sets_7d_diff` | `-0.1642` | Acute 7-day set workload (`diff / 10`; negative = fatigue, positive = hot run) |

## 3. 10-Bucket Calibration Table — M2 Baseline vs. M3 V2 vs. Pinnacle

Notice how V2 pulls overconfident probabilities back onto the diagonal (`Actual ≈ Predicted`).

| Bucket | M2 Count | M2 Pred | M2 Actual | M2 Err | V2 Count | V2 Pred | V2 Actual | V2 Err | Market Err |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|  0%– 10% | 336 | 6.54% | 11.01% | +4.47% | 117 | 6.95% | 12.82% | +5.87% | +0.58% |
| 10%– 20% | 1,007 | 15.70% | 24.93% | +9.23% | 564 | 15.91% | 17.73% | +1.82% | +0.21% |
| 20%– 30% | 1,690 | 25.38% | 30.83% | +5.45% | 1,474 | 25.60% | 26.19% | +0.59% | -0.39% |
| 30%– 40% | 2,158 | 35.09% | 39.11% | +4.02% | 2,391 | 35.34% | 36.18% | +0.83% | -0.80% |
| 40%– 50% | 2,389 | 45.10% | 46.13% | +1.03% | 3,039 | 45.06% | 45.51% | +0.45% | +0.43% |
| 50%– 60% | 2,416 | 54.99% | 53.56% | -1.44% | 3,109 | 54.97% | 53.81% | -1.16% | -0.63% |
| 60%– 70% | 2,302 | 64.86% | 60.73% | -4.13% | 2,612 | 64.84% | 65.12% | +0.28% | +0.25% |
| 70%– 80% | 1,953 | 74.88% | 69.48% | -5.40% | 1,778 | 74.55% | 75.37% | +0.82% | -0.80% |
| 80%– 90% | 1,358 | 84.54% | 81.00% | -3.53% | 849 | 83.98% | 86.81% | +2.83% | +2.49% |
| 90%–100% | 482 | 93.42% | 92.74% | -0.69% | 158 | 93.09% | 95.57% | +2.48% | +3.06% |

## 4. Hypothetical Kalshi Trade Simulation & Anti-Trap Filter Experiments (`src/fees.py`)

- **Settings:** `10` contracts/trade, `>=3%` net EV threshold after real Kalshi fees, `+$0.01` half-spread on taker Yes Ask, `-$0.01` half-spread on maker Yes Bid (`M=1` ATP/WTA maker fee schedule).
- **Anti-trap logic (strictly pre-match):** Maximum disagreement cap skips liquid-market disagreements above 15%–20% (where bookmakers almost always know injury/lineup news our ratings don't). Retirement/layoff filter skips buying a player who retired in their last 1–2 matches or sat out >75 days.

| Scenario | Eff. Trades | Win Rate | Gross P&L | Kalshi Fees | Net P&L | ROI | Max Drawdown | Ret. Trades (Net P&L) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 Baseline — Taker @ Ask (>=3% edge, unfiltered) | 8,881.0 | 43.61% | -$2,403.48 | $1,358.96 | **-$3,762.44** | -8.85% | $3,834.38 (383.4%) | 263 (-$296.04) |
| M3 V2 — Taker @ Ask (>=3% edge, unfiltered) | 9,109.0 | 33.79% | -$2,251.07 | $1,330.49 | **-$3,581.56** | -10.43% | $3,692.51 (369.3%) | 255 (-$22.73) |
| M3 V2 — Taker + Max Disagreement Cap <=20% | 8,218.0 | 34.51% | -$1,861.44 | $1,203.78 | **-$3,065.22** | -9.76% | $3,197.51 (319.4%) | 229 (-$0.09) |
| M3 V2 — Taker + Max Disagreement Cap <=15% | 6,990.0 | 35.17% | -$1,273.20 | $1,020.03 | **-$2,293.23** | -8.54% | $2,443.11 (241.2%) | 197 (+$8.40) |
| M3 V2 — Taker + Skip Recent Ret (last 2) & Long Layoff (>75d) | 8,430.0 | 34.33% | -$1,948.50 | $1,237.81 | **-$3,186.31** | -9.92% | $3,297.57 (329.8%) | 232 (-$11.40) |
| M3 V2 — Taker + Full Anti-Trap (Cap <=15% + No Ret/Layoff) | 6,548.0 | 35.55% | -$1,141.63 | $959.73 | **-$2,101.36** | -8.28% | $2,254.09 (220.8%) | 182 (+$2.83) |
| M3 V2 — Maker @ Bid (M=1 ATP/WTA, adverse fill 35%W/65%L, Full Anti-Trap) | 5,423.4 | 24.59% | -$6,092.52 | $218.11 | **-$6,310.63** | -32.06% | $6,310.85 (631.1%) | 283 (-$177.38) |
| M3 V2 — Maker @ Bid (M=1 ATP/WTA, 100% fill UPPER BOUND, Full Anti-Trap) | 10,107.0 | 37.71% | +$10.17 | $413.43 | **-$403.26** | -1.05% | $737.40 (70.8%) | 283 (+$43.86) |
| M3 V2 — Maker @ Bid (M=0 non-maker-fee ref, 50% fill, Full Anti-Trap) | 5,326.0 | 38.19% | +$16.75 | $0.00 | **+$16.75** | +0.08% | $211.10 (20.2%) | 304 (+$34.15) |

- **Full Anti-Trap Filter blocks (`M3 V2 Taker`):** skipped **2,119** extreme-disagreement trades (`>15%`), **159** recent-retirement traps, and **283** long-layoff (`>75d`) traps.
- **Walkover sensitivity (`M3 V2 Full Anti-Trap Taker`):** 50 walkovers (-$12.25 under ATP/WTA fair-price resolution).

## 5. `backtest-audit` Checklist Result (Milestone 3 V2)

| Audit Check | Status | Evidence / Notes |
| :--- | :---: | :--- |
| Chronological ordering & zero date inversions | **PASS** | 0 inversions across all 44,657 matches sorted by `(tourney_date, tourney_id, round_order, match_num)`. |
| Strict pre-test fitting (zero 2023–2026 leakage) | **PASS** | All logistic/Platt weights fit strictly on `2019-01-01` – `< 2023-01-01` (18,816 matches). Verified by bit-for-bit V2 anti-leakage pytest. |
| Point-in-time layoff, retirement & fatigue features | **PASS** | `days_since_last`, `retired_last_2`, `matches_last_14d`, and `sets_last_7d` computed strictly from prior matches before predicting. |
| Exact Kalshi taker & series-accurate `M=1` ATP/WTA maker fees | **PASS** | Uses `src/fees.py` exact cent-rounded taker and `M=1` maker formulas; `M=0` Challenger/ITF reference shown separately. |
| Realistic bid/ask spread & maker adverse-selection fills | **PASS** | Taker crosses Yes Ask (`+$0.01`); maker rests at Yes Bid (`-$0.01`) with 35%W/65%L adverse-selection fill test alongside 100%-fill ceiling. |
| Kalshi retirement & walkover settlement rules | **PASS** | Post-first-point retirements settle Yes to official winner (never voided); walkovers do not update Elo and settle at ATP/WTA fair price. |
| Apples-to-apples ablation & calibration sanity | **PASS** | Exact same N=16,091; V2 lowered Brier (0.2186 → 0.2159) and cut ECE (3.72% → 0.90%). |
| Economic profitability gate (V2 vs. Pinnacle Closing + Kalshi Friction) | **FAIL** | Methodology PASSED all leakage/realism checks, and V2 significantly improved calibration & cut losses, but **V2 still FAILED the profitability gate vs. Pinnacle closing odds** (Brier 0.2159 vs Market 0.2021; Anti-Trap Taker Net P&L -$2,101.36). Do NOT trade V2 blindly against sharp main-tour closing lines. |

**Overall Audit Verdict:** **PASS (Zero-Leakage & Calibration Upgrade Verified)** / **FAIL (Economic Profitability vs. Pinnacle Closing Line)**.
