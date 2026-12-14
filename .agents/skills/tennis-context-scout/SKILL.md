---
name: tennis-context-scout
description: >-
  Use this skill when gathering pre-match tennis context for a Kalshi paper-trade
  candidate, including surface, tournament level, recent form, schedule fatigue,
  and injury or withdrawal risk.
---

# Tennis Context Scout

Build a structured, strictly pre-match scouting brief for a candidate tennis match without leaking any post-start information.

## Guardrails

- **Pre-match information only.** Record the UTC timestamp of every source checked. Never mix in live-score or post-match data when evaluating a pre-match thesis.
- **Highlight retirement/walkover risk.** Because Kalshi settles post-first-point retirements to the official advancing player and settles pre-start walkovers differently across ATP/WTA/Challenger vs. ITF, physical readiness is a primary risk factor.

## Procedure

1. Identify the exact match from the latest Kalshi snapshot (`event_ticker`, players, tour level: ATP / WTA / Challenger / ITF, and scheduled start time).
2. Gather pre-match context across five pillars:
   - **Surface & Conditions:** Hard (indoor/outdoor), clay, or grass; altitude or weather/rain-delay risk.
   - **Player Profiles:** Surface-specific win rate, hold/break profile, recent match results, and tour level experience.
   - **Schedule & Fatigue:** Matches played in the last 7–14 days, travel across time zones, three-set marathons, or doubles workload.
   - **Injury / Retirement Flags:** Recent medical timeouts, retirements, withdrawals, or layoff returns.
   - **Market Rules Check:** Confirm `rules_primary` and `rules_secondary` for this exact Kalshi market.
3. Combine the context with `src/fees.py` to compare your estimated win probability against the fee-adjusted break-even probability at the current **Yes Ask** (taker) and **Yes Bid** (maker).
4. Write a concise, plain-English scouting note (or save to `reports/`) stating the thesis, key risks, and whether the edge clears both spread and fees.
