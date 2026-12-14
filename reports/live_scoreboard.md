# Live Paper-Trading Scoreboard — Kalshi Tennis Lab

*Updated UTC: 2026-12-14T07:21:43Z | Strictly paper-trading ledger (`ledger/paper_trades.db`).*

## 1. Running Probability Accuracy (Brier Score — Lower Is Better)

| Forecaster (Settled Binary Paper-Traded Markets) | Settled Markets | Brier Score |
| :--- | ---: | ---: |
| 1. Raw V3 Calibrated Elo | 0 | N/A (0 settled) |
| 2. V3 Elo + Context Scout (excl. `skip`) | 0 | N/A (0 settled) |
| 3. Kalshi Pre-Settlement Price | 0 | N/A (0 settled) |

- **All settled matched snapshots (N=0):** Raw V3 Elo Brier = `N/A (0 settled)` | Kalshi Market Brier = `N/A (0 settled)`.
- **Snapshot database totals:** 168 snapshots logged (106 matched to Elo DB, 0 settled).

## 2. Simulated Paper-Trading P&L (Exact `src/fees.py` Fees)

| Book / Filter | Settled Trades | Win Rate | Gross P&L | Kalshi Fees | Net P&L | ROI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Taker (All Logged) | 0 | 0.00% | $0.00 | $0.00 | **$0.00** | +0.00% |
| Taker (Scout Active — excl. `skip`) | 0 | 0.00% | $0.00 | $0.00 | **$0.00** | +0.00% |
| Maker (All Logged, 100% fill ref) | 0 | 0.00% | $0.00 | $0.00 | **$0.00** | +0.00% |
| Maker (Scout Active — excl. `skip`) | 0 | 0.00% | $0.00 | $0.00 | **$0.00** | +0.00% |

## 3. Open Paper Positions & Scout Queue

- Currently open paper trades: **31** (pending Context Scout review: **14**).

| Trade ID | Ticker | Match (`Yes` Side) | Order | Entry | Model V3 | Edge/c | Scout |
| ---: | :--- | :--- | :---: | ---: | ---: | ---: | :---: |
| 1 | `KXATPCHALLENGERMATCH-26DEC14BAXBOO-BAX` | Florent Bax vs Thijs Boogaard | maker | $0.54 | 58.1% | $+0.041 | `skip` |
| 2 | `KXATPCHALLENGERMATCH-26DEC14SINSTR-STR` | Robert Strombachs vs Karan (IND) Singh | maker | $0.60 | 64.2% | $+0.042 | `skip` |
| 3 | `KXATPCHALLENGERMATCH-26DEC14MARBOG-BOG` | Enrique Bogo vs Tomas Martinez | taker | $0.11 | 24.8% | $+0.131 | `downgrade` |
| 4 | `KXATPCHALLENGERMATCH-26DEC14MARBOG-BOG` | Enrique Bogo vs Tomas Martinez | maker | $0.10 | 24.8% | $+0.148 | `downgrade` |
| 5 | `KXATPCHALLENGERMATCH-26DEC14FONCOS-COS` | Vitor Costa Goncalves vs Francisco Fontes D Amorim | maker | $0.37 | 40.8% | $+0.038 | `pending` |
| 6 | `KXATPCHALLENGERMATCH-26DEC14SCHCAR-CAR` | Ignacio Carou vs Gabriel Schenekenberg | taker | $0.38 | 44.4% | $+0.047 | `pending` |
| 7 | `KXATPCHALLENGERMATCH-26DEC14SCHCAR-CAR` | Ignacio Carou vs Gabriel Schenekenberg | maker | $0.36 | 44.4% | $+0.084 | `pending` |
| 8 | `KXATPCHALLENGERMATCH-26DEC14BINMOU-MOU` | Manuel Mouilleron Salvo vs Victor Bini | taker | $0.36 | 40.8% | $+0.031 | `pending` |
| 9 | `KXATPCHALLENGERMATCH-26DEC14BINMOU-MOU` | Manuel Mouilleron Salvo vs Victor Bini | maker | $0.35 | 40.8% | $+0.058 | `pending` |
| 10 | `KXATPCHALLENGERMATCH-26DEC14ORLTEN-TEN` | Fermin Tenti vs Vladyslav Orlov | taker | $0.18 | 23.0% | $+0.039 | `pending` |
| 11 | `KXATPCHALLENGERMATCH-26DEC14ORLTEN-TEN` | Fermin Tenti vs Vladyslav Orlov | maker | $0.15 | 23.0% | $+0.080 | `pending` |
| 12 | `KXATPCHALLENGERMATCH-26DEC14REMKIC-REM` | Victor Hugo Remondy Pagotto vs Nicolas Kicker | taker | $0.12 | 16.4% | $+0.036 | `pending` |
| 13 | `KXATPCHALLENGERMATCH-26DEC14REMKIC-REM` | Victor Hugo Remondy Pagotto vs Nicolas Kicker | maker | $0.10 | 16.4% | $+0.064 | `pending` |
| 14 | `KXATPCHALLENGERMATCH-26DEC14COOLOR-COO` | Stefan Cooper vs Santiago Lora | maker | $0.35 | 40.9% | $+0.059 | `pending` |
| 15 | `KXATPCHALLENGERMATCH-26DEC14FICGOM-GOM` | Juan Sebastian Gomez vs Juan Pablo Ficovich | maker | $0.15 | 19.1% | $+0.041 | `pending` |
| 16 | `KXATPCHALLENGERMATCH-26DEC14HERBRO-BRO` | Preston Brown vs Samuel Heredia | taker | $0.14 | 21.5% | $+0.066 | `pending` |
| 17 | `KXATPCHALLENGERMATCH-26DEC14HERBRO-BRO` | Preston Brown vs Samuel Heredia | maker | $0.11 | 21.5% | $+0.105 | `pending` |
| 18 | `KXITFMATCH-26DEC14BEZTEG-TEG` | Ioan Alexandru Teglas vs Aristotelis Bezianis | maker | $0.39 | 43.2% | $+0.042 | `pending` |
| 19 | `KXITFMATCH-26DEC14OUEMON-OUE` | Mohamed Amin Oueslati vs Attila Montague | taker | $0.25 | 33.3% | $+0.069 | `skip` |
| 20 | `KXITFMATCH-26DEC14OUEMON-OUE` | Mohamed Amin Oueslati vs Attila Montague | maker | $0.24 | 33.3% | $+0.093 | `skip` |
| 21 | `KXITFWMATCH-26DEC13ONOVLA-VLA` | Teodora Vlajic vs Nana Onozawa | taker | $0.21 | 34.5% | $+0.123 | `skip` |
| 22 | `KXITFWMATCH-26DEC13ONOVLA-VLA` | Teodora Vlajic vs Nana Onozawa | maker | $0.19 | 34.5% | $+0.155 | `skip` |
| 23 | `KXITFWMATCH-26DEC14ETORUS-ETO` | Naoko Eto vs Tori Russell | taker | $0.07 | 18.2% | $+0.107 | `skip` |
| 24 | `KXITFWMATCH-26DEC14ETORUS-ETO` | Naoko Eto vs Tori Russell | maker | $0.06 | 18.2% | $+0.122 | `skip` |
| 25 | `KXWTACHALLENGERMATCH-26DEC14LENTIM-LEN` | Emma Lene vs Maria Timofeeva | taker | $0.13 | 19.8% | $+0.060 | `downgrade` |
