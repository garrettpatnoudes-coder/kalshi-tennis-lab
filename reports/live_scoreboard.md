# Live Paper-Trading Scoreboard — Kalshi Tennis Lab

*Updated UTC: 2026-12-17T00:34:17Z | Strictly paper-trading ledger (`ledger/paper_trades.db`).*

## 1. Running Probability Accuracy (Brier Score — Lower Is Better)

| Forecaster (Settled Binary Paper-Traded Markets) | Settled Markets | Brier Score |
| :--- | ---: | ---: |
| 1. Raw V3 Calibrated Elo | 19 | 0.1984 |
| 2. V3 Elo + Context Scout (excl. `skip`) | 13 | 0.2057 |
| 3. Kalshi Pre-Settlement Price | 19 | 0.2066 |

- **All settled matched snapshots (N=106):** Raw V3 Elo Brier = `0.1928` | Kalshi Market Brier = `0.2140`.
- **Snapshot database totals:** 168 snapshots logged (106 matched to Elo DB, 168 settled).

## 2. Simulated Paper-Trading P&L (Exact `src/fees.py` Fees)

| Book / Filter | Settled Trades | Win Rate | Gross P&L | Kalshi Fees | Net P&L | ROI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Taker (All Logged) | 12 | 33.33% | +$18.30 | $1.22 | **+$17.08** | +74.52% |
| Taker (Scout Active — excl. `skip`) | 8 | 37.50% | +$14.30 | $0.86 | **+$13.44** | +81.16% |
| Maker (All Logged, 100% fill ref) | 19 | 36.84% | +$19.10 | $0.00 | **+$19.10** | +37.52% |
| Maker (Scout Active — excl. `skip`) | 13 | 38.46% | +$16.00 | $0.00 | **+$16.00** | +47.06% |

## 3. Open Paper Positions & Scout Queue

- Currently open paper trades: **0** (pending Context Scout review: **0**).
