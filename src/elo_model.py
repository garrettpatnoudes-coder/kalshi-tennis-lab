"""Leak-free surface-specific tennis Elo model (V1 baseline, V2 calibrated, and V3 multi-tier + games/serve).

Key modeling principles:
- Tracks overall Elo, separate surface-specific Elo ratings (Hard, Clay, Grass),
  and per-surface match counts for every player (keyed by tour + canonical name).
- Prevents the "1500 surface-debut bug": a 0-match surface debut relies 100% on
  overall Elo and initializes surface Elo from pre-match overall Elo.
- Exact best-of-3 to best-of-5 probability conversion for ATP Grand Slams.
- Walkovers never update ratings; retirements update at reduced weight.
- V2 upgrades (``EloConfig.v2_default()``):
  * Inactivity / layoff decay (>75 days) + comeback K-factor boost.
  * Point-in-time recent-retirement and 7d/14d workload features.
  * Intercept-free L2-regularized logistic/Platt calibration fit strictly on
    pre-test out-of-fold Elo predictions (guaranteed symmetric).
- V3 upgrades (``EloConfig.v3_default()``):
  * **Games-Margin / Dominance Rating (``games_elo``):** Opponent-adjusted
    continuous games-share rating so dominant 6-1, 6-2 wins convey more
    strength than 7-6, 6-7, 7-6 coin flips.
  * **Opponent-Adjusted Serve-Hold % & Return-Break % (plus Serve/Return Points
    Won %):** Updated ONLY when valid non-null box-score stats exist (NEVER
    zero-filled on lower ITF draws), with empirical Bayes shrinkage toward
    tour average when sample size is small.
  * **Tier-Aware Unified Rating Ladder:** Connects Tour, Qualifying, Challenger,
    and ITF matches with tier-anchored starting ratings and dampened lower-tier
    K-factors so ITF streaks never artificially inflate into Tour top-10 ratings.
- Strictly leak-free: ``predict_match`` is purely read-only and always runs
  strictly BEFORE ``update_match``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
import math
import re
from typing import Iterable

try:
    from src.data_loader import NormalizedMatch, VALID_SURFACES
except ImportError:  # Allows direct execution from src/
    from data_loader import NormalizedMatch, VALID_SURFACES

DEFAULT_V2_FEATURES: tuple[str, ...] = (
    "overall_elo_diff",
    "surface_adj_diff",
    "bo5_boost",
    "layoff_diff",
    "recent_retirement_diff",
    "matches_14d_diff",
    "sets_7d_diff",
)

DEFAULT_V3_FEATURES: tuple[str, ...] = (
    *DEFAULT_V2_FEATURES,
    "games_margin_adj_diff",
    "hold_break_diff",
    "svpt_retpt_diff",
)

BASE_HOLD_BY_TOUR: dict[str, float] = {"ATP": 0.79, "WTA": 0.67}
BASE_SVPT_BY_TOUR: dict[str, float] = {"ATP": 0.64, "WTA": 0.57}

DEFAULT_TIER_K_MULTIPLIERS: tuple[tuple[str, float], ...] = (
    ("Tour", 1.00),
    ("Qualifying", 0.85),
    ("Challenger", 0.80),
    ("ITF", 0.55),
)

DEFAULT_TIER_INITIAL_ELO: tuple[tuple[str, float], ...] = (
    ("Tour", 1500.0),
    ("Qualifying", 1450.0),
    ("Challenger", 1400.0),
    ("ITF", 1250.0),
)


@dataclass(frozen=True)
class EloConfig:
    """Hyperparameters for the surface-blended tennis Elo model (V1, V2, and V3).

    Default values reproduce the Milestone 2 baseline bit-for-bit.
    Use ``EloConfig.v2_default()`` for Milestone 3 and ``EloConfig.v3_default()``
    for Milestone 5.
    """

    initial_elo: float = 1500.0
    scale: float = 400.0
    k_base: float = 250.0
    k_offset: float = 5.0
    k_exponent: float = 0.4
    bo5_k_multiplier: float = 1.1
    retirement_k_multiplier: float = 0.5
    max_surface_weight: float = 0.50
    surface_weight_prior: float = 20.0
    # Milestone 3 V2 inactivity / layoff decay controls
    enable_layoff_decay: bool = False
    layoff_threshold_days: int = 75
    layoff_decay_rate: float = 0.20
    max_layoff_decay: float = 0.30
    layoff_k_boost: float = 0.25
    # Milestone 5 V3 games-margin, serve/return strength, and multi-tier controls
    enable_games_margin: bool = False
    games_scale: float = 800.0
    games_k_multiplier: float = 1.5
    enable_serve_return: bool = False
    serve_alpha_base: float = 0.22
    serve_return_prior: float = 12.0
    enable_tier_scaling: bool = False
    tier_k_multipliers: tuple[tuple[str, float], ...] = DEFAULT_TIER_K_MULTIPLIERS
    tier_initial_elo: tuple[tuple[str, float], ...] = DEFAULT_TIER_INITIAL_ELO

    @classmethod
    def v2_default(cls) -> EloConfig:
        """Return Milestone 3 V2 Elo config (layoff decay + comeback K-boost)."""
        return cls(
            enable_layoff_decay=True,
            layoff_threshold_days=75,
            layoff_decay_rate=0.20,
            max_layoff_decay=0.30,
            layoff_k_boost=0.25,
        )

    @classmethod
    def v3_default(cls) -> EloConfig:
        """Return Milestone 5 V3 Elo config (V2 + games-margin + serve/return + multi-tier)."""
        return cls(
            enable_layoff_decay=True,
            layoff_threshold_days=75,
            layoff_decay_rate=0.20,
            max_layoff_decay=0.30,
            layoff_k_boost=0.25,
            enable_games_margin=True,
            games_scale=800.0,
            games_k_multiplier=1.5,
            enable_serve_return=True,
            serve_alpha_base=0.22,
            serve_return_prior=12.0,
            enable_tier_scaling=True,
        )

    def tier_k_weight(self, match_tier: str) -> float:
        if not self.enable_tier_scaling:
            return 1.0
        mapping = dict(self.tier_k_multipliers)
        return mapping.get(match_tier, 0.55)

    def starting_elo_for_tier(self, match_tier: str) -> float:
        if not self.enable_tier_scaling:
            return self.initial_elo
        mapping = dict(self.tier_initial_elo)
        return mapping.get(match_tier, self.initial_elo)


@dataclass
class PlayerRating:
    """Point-in-time overall, surface, games-margin, serve/return, and history state."""

    overall_elo: float = 1500.0
    anchor_elo: float = 1500.0
    overall_matches: int = 0
    surface_elo: dict[str, float] = field(default_factory=dict)
    surface_matches: dict[str, int] = field(
        default_factory=lambda: {surface: 0 for surface in sorted(VALID_SURFACES)}
    )
    last_match_date: date | None = None
    recent_retirements: list[bool] = field(default_factory=list)
    recent_workload: list[tuple[date, int]] = field(default_factory=list)
    # V3 continuous games-dominance & opponent-adjusted serve/return ratings
    games_elo: float = 1500.0
    games_matches: int = 0
    serve_hold_rating: float = 0.0
    return_break_rating: float = 0.0
    hold_matches: int = 0
    svpt_rating: float = 0.0
    retpt_rating: float = 0.0
    svpt_matches: int = 0


@dataclass(frozen=True)
class PlayerPreMatchContext:
    """Strictly pre-match point-in-time layoff, retirement, fatigue, and V3 skill features."""

    days_since_last: int | None
    layoff_decay_fraction: float
    retired_last_1: bool
    retired_last_2: bool
    matches_last_7d: int
    sets_last_7d: int
    matches_last_14d: int
    sets_last_14d: int
    games_elo: float = 1500.0
    games_matches: int = 0
    shrunk_hold_rating: float = 0.0
    shrunk_break_rating: float = 0.0
    hold_matches: int = 0
    shrunk_svpt_rating: float = 0.0
    shrunk_retpt_rating: float = 0.0
    svpt_matches: int = 0


@dataclass(frozen=True)
class MatchPrediction:
    """Strictly pre-match Elo prediction and diagnostic breakdown."""

    prob_a: float
    prob_b: float
    prob_a_bo3: float
    player_a_overall_elo: float
    player_b_overall_elo: float
    player_a_effective_elo: float
    player_b_effective_elo: float
    player_a_surface_matches: int
    player_b_surface_matches: int
    player_a_surface_weight: float
    player_b_surface_weight: float
    player_a_context: PlayerPreMatchContext | None = None
    player_b_context: PlayerPreMatchContext | None = None


@dataclass(frozen=True)
class EvaluatedMatch:
    """One chronological match paired with its strictly pre-match Elo prediction."""

    match: NormalizedMatch
    prob_winner: float
    prob_winner_bo3: float
    winner_overall_elo: float
    loser_overall_elo: float
    winner_effective_elo: float
    loser_effective_elo: float
    winner_surface_matches: int
    loser_surface_matches: int
    elo_updated: bool
    # Strictly pre-match V2 context (defaulted for Milestone 2 compatibility)
    raw_elo_prob_winner: float | None = None
    winner_days_since_last: int | None = None
    loser_days_since_last: int | None = None
    winner_retired_last_1: bool = False
    loser_retired_last_1: bool = False
    winner_retired_last_2: bool = False
    loser_retired_last_2: bool = False
    winner_matches_last_7d: int = 0
    loser_matches_last_7d: int = 0
    winner_sets_last_7d: int = 0
    loser_sets_last_7d: int = 0
    winner_matches_last_14d: int = 0
    loser_matches_last_14d: int = 0
    winner_sets_last_14d: int = 0
    loser_sets_last_14d: int = 0
    # Strictly pre-match V3 games-margin and serve/return context
    winner_games_elo: float = 1500.0
    loser_games_elo: float = 1500.0
    winner_games_matches: int = 0
    loser_games_matches: int = 0
    winner_hold_rating: float = 0.0
    loser_hold_rating: float = 0.0
    winner_break_rating: float = 0.0
    loser_break_rating: float = 0.0
    winner_svpt_rating: float = 0.0
    loser_svpt_rating: float = 0.0
    winner_retpt_rating: float = 0.0
    loser_retpt_rating: float = 0.0


_ISO_DATE_CACHE: dict[str, date] = {}


def parse_match_date(raw_date: str | date | None) -> date | None:
    """Parse an ISO ``YYYY-MM-DD`` date string (or pass through a ``date``)."""
    if raw_date is None or raw_date == "":
        return None
    if isinstance(raw_date, date):
        return raw_date
    key = str(raw_date)[:10]
    cached = _ISO_DATE_CACHE.get(key)
    if cached is None:
        cached = date.fromisoformat(key)
        _ISO_DATE_CACHE[key] = cached
    return cached


def count_sets_played(score: str | None) -> int:
    """Count completed or in-progress sets in a tennis score string (e.g., ``6-4 3-6 7-5``)."""
    if not score:
        return 0
    return len(re.findall(r"\d+-\d+", score))


def sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid function."""
    z_clamped = max(-35.0, min(35.0, z))
    return 1.0 / (1.0 + math.exp(-z_clamped))


def logit(prob: float) -> float:
    """Numerically stable log-odds transform."""
    p = max(1e-9, min(1.0 - 1e-9, prob))
    return math.log(p / (1.0 - p))


def elo_expected_score(rating_a: float, rating_b: float, scale: float = 400.0) -> float:
    """Standard logistic Elo win probability for player A vs. player B."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / scale))


def bo3_to_bo5_probability(prob_bo3: float) -> float:
    """Convert a best-of-3 match win probability into a best-of-5 probability."""
    if prob_bo3 <= 0.0:
        return 0.0
    if prob_bo3 >= 1.0:
        return 1.0
    if prob_bo3 == 0.5:
        return 0.5

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        bo3_mid = mid * mid * (3.0 - 2.0 * mid)
        if bo3_mid < prob_bo3:
            lo = mid
        else:
            hi = mid
    s = 0.5 * (lo + hi)
    return (s ** 3) * (10.0 - 15.0 * s + 6.0 * s * s)


class SurfaceEloModel:
    """Chronological overall + surface + games-margin + serve/return Elo rating engine."""

    def __init__(self, config: EloConfig | None = None) -> None:
        self.config = config or EloConfig()
        self._ratings: dict[tuple[str, str], PlayerRating] = {}
        self._tier_k_map: dict[str, float] = dict(self.config.tier_k_multipliers)
        self._tier_init_map: dict[str, float] = dict(self.config.tier_initial_elo)

    def _tier_k_weight(self, match_tier: str) -> float:
        if not self.config.enable_tier_scaling:
            return 1.0
        return self._tier_k_map.get(match_tier, 0.55)

    def _starting_elo_for_tier(self, match_tier: str) -> float:
        if not self.config.enable_tier_scaling:
            return self.config.initial_elo
        return self._tier_init_map.get(match_tier, self.config.initial_elo)

    @staticmethod
    def _player_key(tour: str, player: str) -> tuple[str, str]:
        return (tour.strip().upper(), " ".join(player.strip().split()).lower())

    @staticmethod
    def _validate_surface(surface: str) -> str:
        if surface not in VALID_SURFACES:
            raise ValueError(f"surface must be one of {sorted(VALID_SURFACES)}, got {surface!r}.")
        return surface

    def _peek_state(self, tour: str, player: str, match_tier: str = "Tour") -> PlayerRating:
        """Read-only lookup returning tier-anchored default rating without mutating model state."""
        existing = self._ratings.get(self._player_key(tour, player))
        if existing is not None:
            return existing
        start_elo = self._starting_elo_for_tier(match_tier)
        return PlayerRating(overall_elo=start_elo, anchor_elo=start_elo, games_elo=start_elo)

    def _get_or_create_state(self, tour: str, player: str, match_tier: str = "Tour") -> PlayerRating:
        key = self._player_key(tour, player)
        state = self._ratings.get(key)
        if state is None:
            start_elo = self._starting_elo_for_tier(match_tier)
            state = PlayerRating(overall_elo=start_elo, anchor_elo=start_elo, games_elo=start_elo)
            self._ratings[key] = state
        return state

    def surface_blend_weight(self, surface_matches: int) -> float:
        """Return dynamic weight placed on surface-specific Elo given match count."""
        if surface_matches <= 0:
            return 0.0
        return self.config.max_surface_weight * (
            surface_matches / (surface_matches + self.config.surface_weight_prior)
        )

    def layoff_decay_fraction(self, days_since_last: int | None) -> float:
        """Return fraction of rating deviation pulled toward anchor Elo after a long layoff."""
        if not self.config.enable_layoff_decay or days_since_last is None:
            return 0.0
        if days_since_last <= self.config.layoff_threshold_days:
            return 0.0
        excess_years = (days_since_last - self.config.layoff_threshold_days) / 365.0
        raw_decay = 1.0 - math.exp(-self.config.layoff_decay_rate * excess_years)
        return min(self.config.max_layoff_decay, max(0.0, raw_decay))

    @staticmethod
    def _apply_decay(rating: float, anchor: float, decay_fraction: float) -> float:
        if decay_fraction <= 0.0:
            return rating
        return rating - decay_fraction * (rating - anchor)

    def _shrink_stat(self, rating: float, sample_size: int) -> float:
        """Empirical Bayes shrinkage toward 0.0 (tour average) when box-score count is small."""
        if sample_size <= 0:
            return 0.0
        return rating * (sample_size / (sample_size + self.config.serve_return_prior))

    def get_player_context(
        self,
        tour: str,
        player: str,
        match_date: str | date | None = None,
        match_tier: str = "Tour",
    ) -> PlayerPreMatchContext:
        """Extract strictly pre-match layoff, retirement, fatigue, games, and serve/return context."""
        state = self._peek_state(tour, player, match_tier=match_tier)
        md = parse_match_date(match_date)

        days_since_last: int | None = None
        if md is not None and state.last_match_date is not None:
            days_since_last = max(0, (md - state.last_match_date).days)

        decay_frac = self.layoff_decay_fraction(days_since_last)
        retired_last_1 = bool(state.recent_retirements and state.recent_retirements[-1])
        retired_last_2 = any(state.recent_retirements[-2:])

        m7 = s7 = m14 = s14 = 0
        if md is not None:
            for prev_d, prev_sets in state.recent_workload:
                gap = (md - prev_d).days
                if 0 <= gap <= 14:
                    m14 += 1
                    s14 += prev_sets
                    if gap <= 7:
                        m7 += 1
                        s7 += prev_sets

        decayed_games_elo = self._apply_decay(state.games_elo, state.anchor_elo, decay_frac)

        return PlayerPreMatchContext(
            days_since_last=days_since_last,
            layoff_decay_fraction=decay_frac,
            retired_last_1=retired_last_1,
            retired_last_2=retired_last_2,
            matches_last_7d=m7,
            sets_last_7d=s7,
            matches_last_14d=m14,
            sets_last_14d=s14,
            games_elo=decayed_games_elo,
            games_matches=state.games_matches,
            shrunk_hold_rating=self._shrink_stat(state.serve_hold_rating, state.hold_matches),
            shrunk_break_rating=self._shrink_stat(state.return_break_rating, state.hold_matches),
            hold_matches=state.hold_matches,
            shrunk_svpt_rating=self._shrink_stat(state.svpt_rating, state.svpt_matches),
            shrunk_retpt_rating=self._shrink_stat(state.retpt_rating, state.svpt_matches),
            svpt_matches=state.svpt_matches,
        )

    def get_player_snapshot(self, tour: str, player: str) -> PlayerRating:
        """Return a copy of a player's current overall, surface, games, and serve/return state."""
        state = self._peek_state(tour, player)
        return PlayerRating(
            overall_elo=state.overall_elo,
            anchor_elo=state.anchor_elo,
            overall_matches=state.overall_matches,
            surface_elo=dict(state.surface_elo),
            surface_matches=dict(state.surface_matches),
            last_match_date=state.last_match_date,
            recent_retirements=list(state.recent_retirements),
            recent_workload=list(state.recent_workload),
            games_elo=state.games_elo,
            games_matches=state.games_matches,
            serve_hold_rating=state.serve_hold_rating,
            return_break_rating=state.return_break_rating,
            hold_matches=state.hold_matches,
            svpt_rating=state.svpt_rating,
            retpt_rating=state.retpt_rating,
            svpt_matches=state.svpt_matches,
        )

    def _decayed_overall_and_effective(
        self,
        tour: str,
        player: str,
        surface: str,
        match_date: str | date | None = None,
        match_tier: str = "Tour",
    ) -> tuple[float, float, float, int, PlayerPreMatchContext]:
        """Compute pure read-only pre-match overall & blended effective Elo with layoff decay."""
        surf = self._validate_surface(surface)
        state = self._peek_state(tour, player, match_tier=match_tier)
        ctx = self.get_player_context(tour, player, match_date=match_date, match_tier=match_tier)

        ov = self._apply_decay(state.overall_elo, state.anchor_elo, ctx.layoff_decay_fraction)
        n_surf = state.surface_matches.get(surf, 0)
        surf_elo_raw = state.surface_elo.get(surf)

        if n_surf == 0 or surf_elo_raw is None:
            return ov, ov, 0.0, 0, ctx

        surf_elo = self._apply_decay(surf_elo_raw, state.anchor_elo, ctx.layoff_decay_fraction)
        w_surf = self.surface_blend_weight(n_surf)
        blended = (1.0 - w_surf) * ov + w_surf * surf_elo
        return ov, blended, w_surf, n_surf, ctx

    def effective_rating(
        self,
        tour: str,
        player: str,
        surface: str,
        match_date: str | date | None = None,
        match_tier: str = "Tour",
    ) -> tuple[float, float, int]:
        """Compute blended effective Elo on ``surface`` without mutating state."""
        _, blended, w_surf, n_surf, _ = self._decayed_overall_and_effective(
            tour=tour, player=player, surface=surface, match_date=match_date, match_tier=match_tier
        )
        return blended, w_surf, n_surf

    def k_factor(
        self,
        matches_played: int,
        best_of: int = 3,
        is_retirement: bool = False,
        days_since_last: int | None = None,
        match_tier: str = "Tour",
    ) -> float:
        """Compute dynamic Elo K-factor decaying with experience and scaled by match tier."""
        k = self.config.k_base / ((matches_played + self.config.k_offset) ** self.config.k_exponent)
        k *= self._tier_k_weight(match_tier)
        if best_of == 5:
            k *= self.config.bo5_k_multiplier
        if is_retirement:
            k *= self.config.retirement_k_multiplier
        if (
            self.config.enable_layoff_decay
            and days_since_last is not None
            and days_since_last > self.config.layoff_threshold_days
        ):
            k *= 1.0 + self.config.layoff_k_boost
        return k

    def _serve_alpha(self, stat_matches: int, match_tier: str) -> float:
        base = self.config.serve_alpha_base / ((stat_matches + 5.0) ** 0.35)
        return base * self._tier_k_weight(match_tier)

    def predict_match(
        self,
        tour: str,
        player_a: str,
        player_b: str,
        surface: str,
        best_of: int = 3,
        match_date: str | date | None = None,
        match_tier: str = "Tour",
    ) -> MatchPrediction:
        """Predict match win probabilities using strictly prior ratings (read-only)."""
        surf = self._validate_surface(surface)
        ov_a, eff_a, w_a, n_a, ctx_a = self._decayed_overall_and_effective(
            tour, player_a, surf, match_date=match_date, match_tier=match_tier
        )
        ov_b, eff_b, w_b, n_b, ctx_b = self._decayed_overall_and_effective(
            tour, player_b, surf, match_date=match_date, match_tier=match_tier
        )

        prob_a_bo3 = elo_expected_score(eff_a, eff_b, scale=self.config.scale)
        prob_a = bo3_to_bo5_probability(prob_a_bo3) if best_of == 5 else prob_a_bo3

        return MatchPrediction(
            prob_a=prob_a,
            prob_b=1.0 - prob_a,
            prob_a_bo3=prob_a_bo3,
            player_a_overall_elo=ov_a,
            player_b_overall_elo=ov_b,
            player_a_effective_elo=eff_a,
            player_b_effective_elo=eff_b,
            player_a_surface_matches=n_a,
            player_b_surface_matches=n_b,
            player_a_surface_weight=w_a,
            player_b_surface_weight=w_b,
            player_a_context=ctx_a,
            player_b_context=ctx_b,
        )

    def update_match(
        self,
        tour: str,
        winner: str,
        loser: str,
        surface: str,
        best_of: int = 3,
        is_retirement: bool = False,
        is_walkover: bool = False,
        match_date: str | date | None = None,
        score: str = "",
        match_tier: str = "Tour",
        winner_games: int | None = None,
        loser_games: int | None = None,
        w_svpt: int | None = None,
        w_1st_won: int | None = None,
        w_2nd_won: int | None = None,
        w_sv_gms: int | None = None,
        w_bp_saved: int | None = None,
        w_bp_faced: int | None = None,
        l_svpt: int | None = None,
        l_1st_won: int | None = None,
        l_2nd_won: int | None = None,
        l_sv_gms: int | None = None,
        l_bp_saved: int | None = None,
        l_bp_faced: int | None = None,
    ) -> bool:
        """Update overall, surface, games-margin, serve/return, and context state after a match.

        Walkovers (``is_walkover=True``) do NOT modify any ratings or counts.
        Missing box-score stats (``None``) NEVER trigger fake zero updates.
        """
        surf = self._validate_surface(surface)
        if is_walkover:
            return False

        md = parse_match_date(match_date)
        w_state = self._get_or_create_state(tour, winner, match_tier=match_tier)
        l_state = self._get_or_create_state(tour, loser, match_tier=match_tier)

        w_days = (
            max(0, (md - w_state.last_match_date).days)
            if (md is not None and w_state.last_match_date is not None)
            else None
        )
        l_days = (
            max(0, (md - l_state.last_match_date).days)
            if (md is not None and l_state.last_match_date is not None)
            else None
        )

        # Apply any pre-match layoff decay cleanly before computing updates
        for st, days in ((w_state, w_days), (l_state, l_days)):
            decay_frac = self.layoff_decay_fraction(days)
            if decay_frac > 0.0:
                st.overall_elo = self._apply_decay(st.overall_elo, st.anchor_elo, decay_frac)
                st.games_elo = self._apply_decay(st.games_elo, st.anchor_elo, decay_frac)
                for s_key in list(st.surface_elo):
                    st.surface_elo[s_key] = self._apply_decay(
                        st.surface_elo[s_key], st.anchor_elo, decay_frac
                    )

        # Anchor a player's first match on a surface to their pre-match overall Elo
        w_surf_pre = w_state.surface_elo.get(surf, w_state.overall_elo)
        l_surf_pre = l_state.surface_elo.get(surf, l_state.overall_elo)

        exp_overall_bo3 = elo_expected_score(
            w_state.overall_elo, l_state.overall_elo, scale=self.config.scale
        )
        exp_overall = bo3_to_bo5_probability(exp_overall_bo3) if best_of == 5 else exp_overall_bo3

        exp_surf_bo3 = elo_expected_score(w_surf_pre, l_surf_pre, scale=self.config.scale)
        exp_surf = bo3_to_bo5_probability(exp_surf_bo3) if best_of == 5 else exp_surf_bo3

        k_w_overall = self.k_factor(
            w_state.overall_matches,
            best_of=best_of,
            is_retirement=is_retirement,
            days_since_last=w_days,
            match_tier=match_tier,
        )
        k_l_overall = self.k_factor(
            l_state.overall_matches,
            best_of=best_of,
            is_retirement=is_retirement,
            days_since_last=l_days,
            match_tier=match_tier,
        )

        w_surf_n = w_state.surface_matches.get(surf, 0)
        l_surf_n = l_state.surface_matches.get(surf, 0)
        k_w_surf = self.k_factor(
            w_surf_n,
            best_of=best_of,
            is_retirement=is_retirement,
            days_since_last=w_days,
            match_tier=match_tier,
        )
        k_l_surf = self.k_factor(
            l_surf_n,
            best_of=best_of,
            is_retirement=is_retirement,
            days_since_last=l_days,
            match_tier=match_tier,
        )

        # 1. Standard W/L overall & surface Elo updates
        w_state.overall_elo += k_w_overall * (1.0 - exp_overall)
        l_state.overall_elo += k_l_overall * (0.0 - (1.0 - exp_overall))
        w_state.overall_matches += 1
        l_state.overall_matches += 1

        w_state.surface_elo[surf] = w_surf_pre + k_w_surf * (1.0 - exp_surf)
        l_state.surface_elo[surf] = l_surf_pre + k_l_surf * (0.0 - (1.0 - exp_surf))
        w_state.surface_matches[surf] = w_surf_n + 1
        l_state.surface_matches[surf] = l_surf_n + 1

        # 2. V3 Games-Margin / Dominance Rating (completed non-retirement matches only)
        if (
            self.config.enable_games_margin
            and not is_retirement
            and winner_games is not None
            and loser_games is not None
            and (winner_games + loser_games) >= 6
        ):
            total_games = winner_games + loser_games
            g_actual = winner_games / total_games
            g_expected = elo_expected_score(
                w_state.games_elo, l_state.games_elo, scale=self.config.games_scale
            )
            k_w_games = self.k_factor(
                w_state.games_matches,
                best_of=best_of,
                is_retirement=False,
                days_since_last=w_days,
                match_tier=match_tier,
            ) * self.config.games_k_multiplier
            k_l_games = self.k_factor(
                l_state.games_matches,
                best_of=best_of,
                is_retirement=False,
                days_since_last=l_days,
                match_tier=match_tier,
            ) * self.config.games_k_multiplier

            w_state.games_elo += k_w_games * (g_actual - g_expected)
            l_state.games_elo += k_l_games * ((1.0 - g_actual) - (1.0 - g_expected))
            w_state.games_matches += 1
            l_state.games_matches += 1

        # 3. V3 Opponent-Adjusted Serve-Hold / Return-Break & Serve-Point Strength
        # Strictly skipped whenever box-score stats are missing (None) — NEVER zero-filled!
        if self.config.enable_serve_return and not is_retirement:
            tour_up = tour.strip().upper()
            if (
                w_sv_gms is not None
                and l_sv_gms is not None
                and w_bp_saved is not None
                and w_bp_faced is not None
                and l_bp_saved is not None
                and l_bp_faced is not None
                and w_sv_gms >= 2
                and l_sv_gms >= 2
            ):
                base_h = BASE_HOLD_BY_TOUR.get(tour_up, 0.75)
                w_h_pre, w_b_pre = w_state.serve_hold_rating, w_state.return_break_rating
                l_h_pre, l_b_pre = l_state.serve_hold_rating, l_state.return_break_rating

                obs_hold_w = 1.0 - (w_bp_faced - w_bp_saved) / w_sv_gms
                obs_hold_l = 1.0 - (l_bp_faced - l_bp_saved) / l_sv_gms
                exp_hold_w = min(0.98, max(0.20, base_h + w_h_pre - l_b_pre))
                exp_hold_l = min(0.98, max(0.20, base_h + l_h_pre - w_b_pre))

                delta_w = obs_hold_w - exp_hold_w
                delta_l = obs_hold_l - exp_hold_l
                alpha_w = self._serve_alpha(w_state.hold_matches, match_tier)
                alpha_l = self._serve_alpha(l_state.hold_matches, match_tier)

                w_state.serve_hold_rating += alpha_w * delta_w
                l_state.return_break_rating -= alpha_l * delta_w
                l_state.serve_hold_rating += alpha_l * delta_l
                w_state.return_break_rating -= alpha_w * delta_l
                w_state.hold_matches += 1
                l_state.hold_matches += 1

            if (
                w_svpt is not None
                and l_svpt is not None
                and w_1st_won is not None
                and w_2nd_won is not None
                and l_1st_won is not None
                and l_2nd_won is not None
                and w_svpt >= 10
                and l_svpt >= 10
            ):
                base_s = BASE_SVPT_BY_TOUR.get(tour_up, 0.60)
                w_sp_pre, w_rp_pre = w_state.svpt_rating, w_state.retpt_rating
                l_sp_pre, l_rp_pre = l_state.svpt_rating, l_state.retpt_rating

                obs_sp_w = (w_1st_won + w_2nd_won) / w_svpt
                obs_sp_l = (l_1st_won + l_2nd_won) / l_svpt
                exp_sp_w = min(0.92, max(0.30, base_s + w_sp_pre - l_rp_pre))
                exp_sp_l = min(0.92, max(0.30, base_s + l_sp_pre - w_rp_pre))

                delta_sp_w = obs_sp_w - exp_sp_w
                delta_sp_l = obs_sp_l - exp_sp_l
                alpha_w = self._serve_alpha(w_state.svpt_matches, match_tier)
                alpha_l = self._serve_alpha(l_state.svpt_matches, match_tier)

                w_state.svpt_rating += alpha_w * delta_sp_w
                l_state.retpt_rating -= alpha_l * delta_sp_w
                l_state.svpt_rating += alpha_l * delta_sp_l
                w_state.retpt_rating -= alpha_w * delta_sp_l
                w_state.svpt_matches += 1
                l_state.svpt_matches += 1

        # 4. Update point-in-time retirement & short-term workload history AFTER the match
        sets_played = count_sets_played(score)
        w_state.recent_retirements = (w_state.recent_retirements + [False])[-2:]
        l_state.recent_retirements = (l_state.recent_retirements + [bool(is_retirement)])[-2:]

        if md is not None:
            for st in (w_state, l_state):
                st.last_match_date = max(md, st.last_match_date) if st.last_match_date else md
                if sets_played > 0:
                    st.recent_workload.append((md, sets_played))
                    st.recent_workload = [
                        (d0, s0) for d0, s0 in st.recent_workload if (md - d0).days <= 30
                    ]

        return True

    def evaluate_chronologically(
        self,
        matches: Iterable[NormalizedMatch],
        record_tiers: set[str] | tuple[str, ...] | None = None,
    ) -> list[EvaluatedMatch]:
        """Run a strict single-pass predict-then-update walk-forward sequence.

        If ``record_tiers`` is provided (e.g. ``("Tour",)``), every match still updates
        ratings strictly chronologically, while pre-match ``EvaluatedMatch`` records are
        only materialized for matches in ``record_tiers`` (saving ~90% RAM on 500k+ rows).
        """
        record_set = set(record_tiers) if record_tiers is not None else None
        evaluated: list[EvaluatedMatch] = []
        for match in matches:
            should_record = record_set is None or match.match_tier in record_set
            pred: MatchPrediction | None = None
            if should_record:
                # 1. Predict strictly BEFORE updating ratings with this match's result
                pred = self.predict_match(
                    tour=match.tour,
                    player_a=match.winner,
                    player_b=match.loser,
                    surface=match.surface,
                    best_of=match.best_of,
                    match_date=match.match_date,
                    match_tier=match.match_tier,
                )
            # 2. Update ratings (skipped automatically if match.is_walkover is True)
            updated = self.update_match(
                tour=match.tour,
                winner=match.winner,
                loser=match.loser,
                surface=match.surface,
                best_of=match.best_of,
                is_retirement=match.is_retirement,
                is_walkover=match.is_walkover,
                match_date=match.match_date,
                score=match.score,
                match_tier=match.match_tier,
                winner_games=match.winner_games,
                loser_games=match.loser_games,
                w_svpt=match.w_svpt,
                w_1st_won=match.w_1st_won,
                w_2nd_won=match.w_2nd_won,
                w_sv_gms=match.w_sv_gms,
                w_bp_saved=match.w_bp_saved,
                w_bp_faced=match.w_bp_faced,
                l_svpt=match.l_svpt,
                l_1st_won=match.l_1st_won,
                l_2nd_won=match.l_2nd_won,
                l_sv_gms=match.l_sv_gms,
                l_bp_saved=match.l_bp_saved,
                l_bp_faced=match.l_bp_faced,
            )
            if pred is not None:
                w_ctx = pred.player_a_context
                l_ctx = pred.player_b_context
                evaluated.append(
                    EvaluatedMatch(
                        match=match,
                        prob_winner=pred.prob_a,
                        prob_winner_bo3=pred.prob_a_bo3,
                        winner_overall_elo=pred.player_a_overall_elo,
                        loser_overall_elo=pred.player_b_overall_elo,
                        winner_effective_elo=pred.player_a_effective_elo,
                        loser_effective_elo=pred.player_b_effective_elo,
                        winner_surface_matches=pred.player_a_surface_matches,
                        loser_surface_matches=pred.player_b_surface_matches,
                        elo_updated=updated,
                        raw_elo_prob_winner=pred.prob_a,
                        winner_days_since_last=w_ctx.days_since_last if w_ctx else None,
                        loser_days_since_last=l_ctx.days_since_last if l_ctx else None,
                        winner_retired_last_1=w_ctx.retired_last_1 if w_ctx else False,
                        loser_retired_last_1=l_ctx.retired_last_1 if l_ctx else False,
                        winner_retired_last_2=w_ctx.retired_last_2 if w_ctx else False,
                        loser_retired_last_2=l_ctx.retired_last_2 if l_ctx else False,
                        winner_matches_last_7d=w_ctx.matches_last_7d if w_ctx else 0,
                        loser_matches_last_7d=l_ctx.matches_last_7d if l_ctx else 0,
                        winner_sets_last_7d=w_ctx.sets_last_7d if w_ctx else 0,
                        loser_sets_last_7d=l_ctx.sets_last_7d if l_ctx else 0,
                        winner_matches_last_14d=w_ctx.matches_last_14d if w_ctx else 0,
                        loser_matches_last_14d=l_ctx.matches_last_14d if l_ctx else 0,
                        winner_sets_last_14d=w_ctx.sets_last_14d if w_ctx else 0,
                        loser_sets_last_14d=l_ctx.sets_last_14d if l_ctx else 0,
                        winner_games_elo=w_ctx.games_elo if w_ctx else pred.player_a_overall_elo,
                        loser_games_elo=l_ctx.games_elo if w_ctx else pred.player_b_overall_elo,
                        winner_games_matches=w_ctx.games_matches if w_ctx else 0,
                        loser_games_matches=l_ctx.games_matches if l_ctx else 0,
                        winner_hold_rating=w_ctx.shrunk_hold_rating if w_ctx else 0.0,
                        loser_hold_rating=l_ctx.shrunk_hold_rating if l_ctx else 0.0,
                        winner_break_rating=w_ctx.shrunk_break_rating if w_ctx else 0.0,
                        loser_break_rating=l_ctx.shrunk_break_rating if l_ctx else 0.0,
                        winner_svpt_rating=w_ctx.shrunk_svpt_rating if w_ctx else 0.0,
                        loser_svpt_rating=l_ctx.shrunk_svpt_rating if l_ctx else 0.0,
                        winner_retpt_rating=w_ctx.shrunk_retpt_rating if w_ctx else 0.0,
                        loser_retpt_rating=l_ctx.shrunk_retpt_rating if l_ctx else 0.0,
                    )
                )
        return evaluated


def _layoff_excess_score(days_since_last: int | None, threshold_days: int = 75) -> float:
    """Smooth non-negative inactivity score (0 during normal play, positive after long layoffs)."""
    if days_since_last is None or days_since_last <= threshold_days:
        return 0.0
    return math.log1p((days_since_last - threshold_days) / 30.0)


def extract_calibration_features(
    ev: EvaluatedMatch,
    layoff_threshold_days: int = 75,
) -> dict[str, float]:
    """Build strictly antisymmetric pre-match feature differences (winner minus loser)."""
    raw_p = ev.raw_elo_prob_winner if ev.raw_elo_prob_winner is not None else ev.prob_winner
    overall_diff = (ev.winner_overall_elo - ev.loser_overall_elo) / 400.0
    surface_adj_w = ev.winner_effective_elo - ev.winner_overall_elo
    surface_adj_l = ev.loser_effective_elo - ev.loser_overall_elo
    surface_adj_diff = (surface_adj_w - surface_adj_l) / 400.0
    bo5_boost = logit(raw_p) - logit(ev.prob_winner_bo3)

    layoff_w = _layoff_excess_score(ev.winner_days_since_last, threshold_days=layoff_threshold_days)
    layoff_l = _layoff_excess_score(ev.loser_days_since_last, threshold_days=layoff_threshold_days)

    # V3 games-dominance premium above raw W/L Elo (zero when player has 0 games-history)
    games_adj_w = (ev.winner_games_elo - ev.winner_overall_elo) if ev.winner_games_matches > 0 else 0.0
    games_adj_l = (ev.loser_games_elo - ev.loser_overall_elo) if ev.loser_games_matches > 0 else 0.0
    games_margin_adj_diff = (games_adj_w - games_adj_l) / 400.0

    # V3 serve-hold + return-break edge (scaled by 10 so +10% advantage = +1.0)
    hold_break_w = ev.winner_hold_rating + ev.winner_break_rating
    hold_break_l = ev.loser_hold_rating + ev.loser_break_rating
    hold_break_diff = (hold_break_w - hold_break_l) * 10.0

    svpt_retpt_w = ev.winner_svpt_rating + ev.winner_retpt_rating
    svpt_retpt_l = ev.loser_svpt_rating + ev.loser_retpt_rating
    svpt_retpt_diff = (svpt_retpt_w - svpt_retpt_l) * 10.0

    return {
        "elo_logit_diff": logit(raw_p),
        "overall_elo_diff": overall_diff,
        "surface_adj_diff": surface_adj_diff,
        "bo5_boost": bo5_boost,
        "layoff_diff": layoff_w - layoff_l,
        "recent_retirement_diff": float(ev.winner_retired_last_2) - float(ev.loser_retired_last_2),
        "matches_14d_diff": (ev.winner_matches_last_14d - ev.loser_matches_last_14d) / 5.0,
        "sets_7d_diff": (ev.winner_sets_last_7d - ev.loser_sets_last_7d) / 10.0,
        "games_margin_adj_diff": games_margin_adj_diff,
        "hold_break_diff": hold_break_diff,
        "svpt_retpt_diff": svpt_retpt_diff,
    }


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve ``matrix * x = rhs`` via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    aug = [matrix[i][:] + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            continue
        for row in range(n):
            if row != col:
                factor = aug[row][col] / diag
                for k in range(col, n + 1):
                    aug[row][k] -= factor * aug[col][k]
    return [aug[i][n] / aug[i][i] if abs(aug[i][i]) > 1e-12 else 0.0 for i in range(n)]


class LogisticCalibrator:
    """Intercept-free L2-regularized Platt / logistic probability calibrator."""

    def __init__(
        self,
        feature_names: tuple[str, ...] = DEFAULT_V2_FEATURES,
        l2_reg: float = 5.0,
        layoff_threshold_days: int = 75,
    ) -> None:
        if not feature_names:
            raise ValueError("feature_names must contain at least one feature.")
        self.feature_names = tuple(feature_names)
        self.l2_reg = l2_reg
        self.layoff_threshold_days = layoff_threshold_days
        self.weights: dict[str, float] = {name: 0.0 for name in self.feature_names}
        self.fitted: bool = False

    def _feature_vector(self, ev: EvaluatedMatch) -> list[float]:
        feats = extract_calibration_features(ev, layoff_threshold_days=self.layoff_threshold_days)
        return [feats[name] for name in self.feature_names]

    def fit(self, train_matches: Iterable[EvaluatedMatch], max_iter: int = 30) -> LogisticCalibrator:
        """Fit logistic weights via deterministic Newton-Raphson (IRLS) on training matches."""
        rows = [ev for ev in train_matches if not ev.match.is_walkover]
        if not rows:
            raise ValueError("Cannot fit LogisticCalibrator on an empty training set.")

        x_mat = [self._feature_vector(ev) for ev in rows]
        d = len(self.feature_names)
        w = [0.0] * d

        for _ in range(max_iter):
            grad = [self.l2_reg * wi for wi in w]
            hess = [[self.l2_reg if i == j else 0.0 for j in range(d)] for i in range(d)]

            for xi in x_mat:
                z = sum(wj * xij for wj, xij in zip(w, xi))
                p = sigmoid(z)
                err = p - 1.0
                weight_p = p * (1.0 - p)
                for j in range(d):
                    xj = xi[j]
                    grad[j] += err * xj
                    for k in range(d):
                        hess[j][k] += weight_p * xj * xi[k]

            step = _solve_linear_system(hess, grad)
            w = [wi - si for wi, si in zip(w, step)]
            if max(abs(si) for si in step) < 1e-10:
                break

        self.weights = {name: val for name, val in zip(self.feature_names, w)}
        self.fitted = True
        return self

    def predict_prob_winner(self, ev: EvaluatedMatch) -> float:
        """Predict calibrated win probability for ``ev.match.winner``."""
        if not self.fitted:
            raise RuntimeError("LogisticCalibrator must be fit() before predicting.")
        vec = self._feature_vector(ev)
        z = sum(self.weights[name] * val for name, val in zip(self.feature_names, vec))
        return sigmoid(z)

    def transform(self, evaluated_matches: Iterable[EvaluatedMatch]) -> list[EvaluatedMatch]:
        """Return copies of ``evaluated_matches`` with calibrated ``prob_winner`` values."""
        if not self.fitted:
            raise RuntimeError("LogisticCalibrator must be fit() before transform().")
        return [
            replace(
                ev,
                prob_winner=self.predict_prob_winner(ev),
                raw_elo_prob_winner=(
                    ev.raw_elo_prob_winner if ev.raw_elo_prob_winner is not None else ev.prob_winner
                ),
            )
            for ev in evaluated_matches
        ]
