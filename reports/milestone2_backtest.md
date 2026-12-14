# Milestone 2 Backtest Report — Surface-Specific Elo vs. Pinnacle Closing Odds

*Generated UTC: 2026-12-14 05:53:45Z | Strictly paper-trading historical research.*

## Executive Verdict (Brutal Honesty)

- **Outcome-only Elo loses to sharp bookmaker closing odds — and loses money after Kalshi fees and spread.** Across **16,091** strictly out-of-sample ATP & WTA matches (`2023-01-01` onward), our surface-blended Elo achieved **64.76%** accuracy, **0.2186** Brier score, and **0.6269** log loss, compared to de-vigged Pinnacle closing odds at **68.09%** accuracy, **0.2021** Brier score, and **0.5873** log loss.
- Under realistic Kalshi **taker** execution (`+$0.01` half-spread to cross the Yes Ask, exact `src/fees.py` taker fees, `>=3%` net edge filter, `10` contracts/trade), the strategy took **8,881 trades** and produced **-$3,762.44** net P&L (**-8.85%** ROI, **$3,834.38** max drawdown) after **$1,358.96** in Kalshi taker fees.
- Under a conservative **maker** stress test (`-$0.01` Yes Bid, `M=1` ATP/WTA maker fees, 35% fill on winners / 65% on losers for adverse selection), net P&L was **-$8,421.21** (**-29.50%** ROI).
- **Key diagnostic insights for Milestone 3:** (1) Our calibration table shows baseline Elo is *overconfident* (when it predicts 70%–80%, players win ~69.5%; when it predicts 10%–20%, underdogs win ~24.9%), largely because it lacks layoff decay and Challenger/qualifying history for rising players. (2) Trades ending in retirement lost heavily (**-$296.04** across 263 trades), because Pinnacle prices in pre-match injury whispers that outcome-only Elo cannot see—causing naive Elo to buy injured players.

## 1. Dataset & Chronological Split

| Split | Date Window | Matches | With Pinnacle Closing Odds | Retirements | Walkovers |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Burn-in (Elo warm-up only) | `2018-01-01` – `2022-11-27` | 24,781 | 3,779 | 655 | 165 |
| Out-of-Sample Test (all) | `2023-01-02` – `2026-06-06` | 19,876 | 16,204 | 568 | 141 |

- **All out-of-sample played matches (including matches without odds, N=19,735):** Elo accuracy **64.28%**, Brier **0.2197**, Log Loss **0.6293**.
- **Alphabetical neutral-side balance check:** Player A won **51.90%** of matched out-of-sample matches (expected ~50.0%, confirming zero side-ordering bias).

## 2. Out-of-Sample Accuracy, Brier Score & Log Loss (Matched Odds Universe)

Lower Brier score and lower Log Loss are better (a 50/50 coin flip scores `0.2500` Brier and `0.6931` Log Loss). Positive deltas `(Elo - Market)` mean the market was sharper.

| Slice | Matches | Elo Acc | Market Acc | Elo Brier | Market Brier (Δ) | Elo LogLoss | Market LogLoss (Δ) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (ATP + WTA)** | 16,091 | 64.76% | 68.09% | 0.2186 | 0.2021 (+0.0165) | 0.6269 | 0.5873 (+0.0395) |
| Tour: ATP | 8,317 | 64.43% | 68.02% | 0.2205 | 0.2024 (+0.0181) | 0.6314 | 0.5877 (+0.0437) |
| Tour: WTA | 7,774 | 65.12% | 68.17% | 0.2165 | 0.2018 (+0.0147) | 0.6219 | 0.5869 (+0.0351) |
| Surface: Hard | 9,672 | 64.74% | 67.63% | 0.2187 | 0.2032 (+0.0155) | 0.6270 | 0.5897 (+0.0373) |
| Surface: Clay | 4,667 | 64.84% | 69.18% | 0.2181 | 0.1981 (+0.0199) | 0.6255 | 0.5781 (+0.0474) |
| Surface: Grass | 1,752 | 64.67% | 67.72% | 0.2193 | 0.2068 (+0.0125) | 0.6294 | 0.5984 (+0.0311) |

## 3. 10-Bucket Calibration Table (Out-of-Sample)

Evaluated on neutral alphabetical player order so each match appears once across the full `0%–100%` range. A perfectly calibrated model has `Actual Win % ≈ Predicted Avg` (Error near `0.0%`).

| Predicted Prob Bucket | Elo Count | Elo Pred Avg | Elo Actual Win % | Elo Error | Market Count | Market Pred Avg | Market Actual Win % | Market Error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|  0%– 10% | 336 | 6.54% | 11.01% | +4.47% | 306 | 6.61% | 7.19% | +0.58% |
| 10%– 20% | 1,007 | 15.70% | 24.93% | +9.23% | 904 | 15.61% | 15.82% | +0.21% |
| 20%– 30% | 1,690 | 25.38% | 30.83% | +5.45% | 1,557 | 25.31% | 24.92% | -0.39% |
| 30%– 40% | 2,158 | 35.09% | 39.11% | +4.02% | 2,286 | 35.28% | 34.47% | -0.80% |
| 40%– 50% | 2,389 | 45.10% | 46.13% | +1.03% | 2,426 | 44.58% | 45.01% | +0.43% |
| 50%– 60% | 2,416 | 54.99% | 53.56% | -1.44% | 2,559 | 55.34% | 54.71% | -0.63% |
| 60%– 70% | 2,302 | 64.86% | 60.73% | -4.13% | 2,470 | 64.73% | 64.98% | +0.25% |
| 70%– 80% | 1,953 | 74.88% | 69.48% | -5.40% | 1,925 | 74.72% | 73.92% | -0.80% |
| 80%– 90% | 1,358 | 84.54% | 81.00% | -3.53% | 1,152 | 84.49% | 86.98% | +2.49% |
| 90%–100% | 482 | 93.42% | 92.74% | -0.69% | 506 | 93.39% | 96.44% | +3.06% |

## 4. Hypothetical Kalshi Paper-Trade Simulation (`src/fees.py`)

- **Order sizing:** `10` contracts per qualifying match (`$1,000` reference bankroll for drawdown %).
- **Fee schedule realism:** Live Kalshi API inspection confirmed `KXATPMATCH` and `KXWTAMATCH` use `fee_type="quadratic_with_maker_fees"` (`M = 1`), so ATP/WTA maker simulations charge real `M = 1` maker fees (an `M = 0` row is shown separately for Challenger/ITF fee comparison).
- **Spread realism:** Taker buys pay `Yes Ask = fair + $0.01`; maker bids rest at `Yes Bid = fair - $0.01` (never midpoint execution). Because resting bids experience missed fills and adverse selection, we show both a conservative adverse-selection stress test and the 100%-fill upper bound.

| Scenario | Eff. Trades | Win Rate | Gross P&L | Kalshi Fees | Net P&L | ROI | Max Drawdown |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Taker @ Ask (+$0.01 spread, >=2% net edge) | 10,062.0 | 43.99% | -$2,690.10 | $1,528.34 | **-$4,218.44** | -8.70% | $4,287.29 (428.7%) |
| Taker @ Ask (+$0.01 spread, >=3% net edge) | 8,881.0 | 43.61% | -$2,403.48 | $1,358.96 | **-$3,762.44** | -8.85% | $3,834.38 (383.4%) |
| Taker @ Ask (+$0.01 spread, >=5% net edge) | 6,928.0 | 42.34% | -$2,166.03 | $1,071.40 | **-$3,237.43** | -9.94% | $3,288.14 (328.6%) |
| Maker @ Bid (-$0.01 spread, M=1 ATP/WTA, adverse fill 35%W/65%L, >=3% edge) | 6,559.9 | 30.58% | -$8,148.15 | $273.06 | **-$8,421.21** | -29.50% | $8,423.20 (842.3%) |
| Maker @ Bid (-$0.01 spread, M=1 ATP/WTA, 100% fill UPPER BOUND, >=3% edge) | 12,740.0 | 45.00% | -$632.85 | $534.57 | **-$1,167.42** | -2.00% | $1,497.80 (149.2%) |
| Maker @ Bid (-$0.01 spread, M=0 non-maker-fee ref, 50% fill, >=3% edge) | 6,638.0 | 45.25% | -$264.25 | $0.00 | **-$264.25** | -0.87% | $510.94 (50.9%) |

### Headline Taker Breakdown (`>=3%` Net Edge, `+$0.01` Half-Spread)

| Segment | Trades | Win Rate | Gross P&L | Kalshi Fees | Net P&L | ROI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tour: ATP | 4,642 | 43.45% | -$1,683.12 | $712.84 | -$2,395.96 | -10.61% |
| Tour: WTA | 4,239 | 43.79% | -$720.36 | $646.12 | -$1,366.48 | -6.86% |
| Surface: Hard | 5,220 | 44.07% | -$1,550.15 | $798.87 | -$2,349.02 | -9.26% |
| Surface: Clay | 2,667 | 42.09% | -$772.58 | $407.42 | -$1,180.00 | -9.51% |
| Surface: Grass | 994 | 45.24% | -$80.75 | $152.67 | -$233.42 | -4.93% |
| Entry Price: $0.01–$0.19 (Longshot) | 827 | 10.81% | -$212.02 | $69.17 | -$281.19 | -23.91% |
| Entry Price: $0.20–$0.39 (Underdog) | 2,534 | 28.70% | -$475.45 | $383.89 | -$859.34 | -10.57% |
| Entry Price: $0.40–$0.59 (Coin Flip) | 3,015 | 45.57% | -$984.66 | $537.22 | -$1,521.88 | -9.97% |
| Entry Price: $0.60–$0.79 (Favorite) | 2,162 | 64.94% | -$638.51 | $335.55 | -$974.06 | -6.49% |
| Entry Price: $0.80–$0.99 (Heavy Fav) | 343 | 81.47% | -$92.83 | $33.13 | -$125.96 | -4.31% |

## 5. Kalshi Retirement & Walkover Settlement Sensitivity

- **Retirements (settled to official winner per Kalshi rules):** In the headline taker scenario, **263** traded matches ended in retirement/default, contributing **-$296.04** net P&L (included in totals above, not dropped or voided).
- **Walkovers (pre-start withdrawal, 0 points played):** In the headline taker scenario, **57** traded matches were walkovers, contributing **-$14.37** under ATP/WTA fair-price resolution (note: on ITF contracts, Kalshi settles pre-start walkovers explicitly at `$0.50`, which creates asymmetric gap risk on heavy favorites/longshots).

## 6. `backtest-audit` Checklist Result

| Audit Check | Status | Evidence / Notes |
| :--- | :---: | :--- |
| Chronological ordering & zero date inversions | **PASS** | Verified 0 inversions across 44,657 matches sorted by `(tourney_date, tourney_id, round_order, match_num)`. |
| Zero future-data leakage (predict-before-update) | **PASS** | Elo predictions use strictly prior ratings before updating; verified by deterministic anti-leakage unit test in `tests/test_elo.py`. |
| Strict chronological burn-in / test split | **PASS** | Burn-in strictly `< 2023-01-01` (24,781 matches); out-of-sample strictly `>= 2023-01-01` (19,876 matches). No test-set parameter tuning. |
| Exact Kalshi taker & series-accurate maker fees (`src/fees.py`) | **PASS** | Taker uses `taker_fee()` (`0.07*C*P*(1-P)` rounded up); ATP/WTA maker uses `maker_fee(..., multiplier=1.0)` matching live `quadratic_with_maker_fees` metadata. |
| Realistic bid/ask spread & maker fill modeling (no midpoint fills) | **PASS** | Taker crosses Yes Ask (`fair + $0.01`); maker rests at Yes Bid (`fair - $0.01`) and includes an adverse-selection partial-fill stress test. |
| Kalshi retirement & walkover settlement rules | **PASS** | Retirements settle Yes for the official advancing winner (never voided); walkovers do not update Elo and are tracked separately in settlement sensitivity. |
| Statistical sanity (sample size, calibration, drawdown, tour/surface/price slices) | **PASS** | Out-of-sample matched N=16,091; full 10-bucket calibration, max drawdown, and tour/surface/price-bucket slices reported above. |
| Strategy profitability gate (Model vs. Pinnacle Closing + Kalshi Friction) | **FAIL** | Methodology PASSED all leakage/realism checks, but **outcome-only Elo FAILED the economic edge gate** (Brier 0.2186 vs Market 0.2021; Taker Net P&L -$3,762.44). Do NOT trade this baseline model — use it as our honest benchmark for Milestone 3 feature engineering. |

**Overall Audit Verdict:** **PASS (Backtest Integrity & Realism)** / **FAIL (Economic Edge vs. Pinnacle Closing Line)** — The backtest pipeline is leak-free, fee-accurate, and safe to trust as our Milestone 2 baseline; outcome-only Elo is not yet profitable against sharp closing odds after Kalshi spread and fees.
