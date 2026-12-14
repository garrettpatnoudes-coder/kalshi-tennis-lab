"""Leak-free surface-specific tennis Elo model.

Key modeling principles:
- Tracks BOTH an overall Elo rating and separate surface-specific Elo ratings
  (Hard, Clay, Grass) plus per-surface match counts for every player (keyed by
  tour + canonical player name so ATP and WTA pools never collide).
- Prevents the "1500 surface-debut bug": a player with 0 matches on a surface
  uses 100% of their overall Elo (never pulled toward 1500), and when they play
  their first real match on that surface, their surface rating initializes from
  their pre-match overall Elo rather than 1500.
- Blends overall and surface Elo smoothly as surface experience grows:
      w_surface = max_surface_weight * (n_surface / (n_surface + prior))
      effective_elo = (1 - w_surface) * overall_elo + w_surface * surface_elo
- Adjusts best-of-3 match probabilities to best-of-5 (ATP Grand Slams) using
  exact independent-set binomial math (no extra fitted parameters).
- Skips Elo updates entirely on walkovers (no ball played) and flags
  retirements cleanly (updating at reduced weight because injury interrupted
  play).
- Strictly leak-free: ``predict_match`` is purely read-only and is always
  called strictly BEFORE ``update_match``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

try:
    from src.data_loader import NormalizedMatch, VALID_SURFACES
except ImportError:  # Allows direct execution from src/
    from data_loader import NormalizedMatch, VALID_SURFACES


@dataclass(frozen=True)
class EloConfig:
    """Hyperparameters for the surface-blended tennis Elo model.

    Defaults follow standard tennis analytics conventions (FiveThirtyEight /
    Tennis Abstract style dynamic K-factor and 50/50 max surface blend) rather
    than being fitted on out-of-sample test years.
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


@dataclass
class PlayerRating:
    """Point-in-time overall and per-surface Elo state for a single player."""

    overall_elo: float = 1500.0
    overall_matches: int = 0
    surface_elo: dict[str, float] = field(default_factory=dict)
    surface_matches: dict[str, int] = field(
        default_factory=lambda: {surface: 0 for surface in sorted(VALID_SURFACES)}
    )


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


def elo_expected_score(rating_a: float, rating_b: float, scale: float = 400.0) -> float:
    """Standard logistic Elo win probability for player A vs. player B."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / scale))


def bo3_to_bo5_probability(prob_bo3: float) -> float:
    """Convert a best-of-3 match win probability into a best-of-5 probability.

    Assuming sets are independent with single-set win probability ``s``:
        P(win Bo3) = s^2 * (3 - 2s)
        P(win Bo5) = s^3 * (10 - 15s + 6s^2)

    Because ``s^2 * (3 - 2s)`` is strictly increasing on ``[0, 1]``, bisection
    recovers ``s`` to machine precision and maps favorites to higher Bo5 win
    probabilities while preserving symmetry (0.5 -> 0.5).
    """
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
    """Chronological overall + surface-specific Elo rating engine."""

    def __init__(self, config: EloConfig | None = None) -> None:
        self.config = config or EloConfig()
        self._ratings: dict[tuple[str, str], PlayerRating] = {}

    @staticmethod
    def _player_key(tour: str, player: str) -> tuple[str, str]:
        return (tour.strip().upper(), " ".join(player.strip().split()).lower())

    @staticmethod
    def _validate_surface(surface: str) -> str:
        if surface not in VALID_SURFACES:
            raise ValueError(f"surface must be one of {sorted(VALID_SURFACES)}, got {surface!r}.")
        return surface

    def _peek_state(self, tour: str, player: str) -> PlayerRating:
        """Read-only lookup returning default rating without mutating model state."""
        existing = self._ratings.get(self._player_key(tour, player))
        if existing is not None:
            return existing
        return PlayerRating(overall_elo=self.config.initial_elo)

    def _get_or_create_state(self, tour: str, player: str) -> PlayerRating:
        key = self._player_key(tour, player)
        state = self._ratings.get(key)
        if state is None:
            state = PlayerRating(overall_elo=self.config.initial_elo)
            self._ratings[key] = state
        return state

    def surface_blend_weight(self, surface_matches: int) -> float:
        """Return dynamic weight placed on surface-specific Elo given match count."""
        if surface_matches <= 0:
            return 0.0
        return self.config.max_surface_weight * (
            surface_matches / (surface_matches + self.config.surface_weight_prior)
        )

    def get_player_snapshot(self, tour: str, player: str) -> PlayerRating:
        """Return a copy of a player's current overall & surface Elo state."""
        state = self._peek_state(tour, player)
        return PlayerRating(
            overall_elo=state.overall_elo,
            overall_matches=state.overall_matches,
            surface_elo=dict(state.surface_elo),
            surface_matches=dict(state.surface_matches),
        )

    def effective_rating(self, tour: str, player: str, surface: str) -> tuple[float, float, int]:
        """Compute blended effective Elo on ``surface`` without mutating state.

        Returns:
            ``(effective_elo, surface_weight, surface_matches)``
        """
        surf = self._validate_surface(surface)
        state = self._peek_state(tour, player)
        n_surf = state.surface_matches.get(surf, 0)
        surf_elo = state.surface_elo.get(surf)

        if n_surf == 0 or surf_elo is None:
            # Never pull a surface debut toward 1500; rely 100% on overall Elo.
            return state.overall_elo, 0.0, 0

        w_surf = self.surface_blend_weight(n_surf)
        blended = (1.0 - w_surf) * state.overall_elo + w_surf * surf_elo
        return blended, w_surf, n_surf

    def k_factor(
        self,
        matches_played: int,
        best_of: int = 3,
        is_retirement: bool = False,
    ) -> float:
        """Compute dynamic Elo K-factor decaying smoothly with match experience."""
        k = self.config.k_base / ((matches_played + self.config.k_offset) ** self.config.k_exponent)
        if best_of == 5:
            k *= self.config.bo5_k_multiplier
        if is_retirement:
            k *= self.config.retirement_k_multiplier
        return k

    def predict_match(
        self,
        tour: str,
        player_a: str,
        player_b: str,
        surface: str,
        best_of: int = 3,
    ) -> MatchPrediction:
        """Predict match win probabilities using strictly prior ratings (read-only)."""
        surf = self._validate_surface(surface)
        state_a = self._peek_state(tour, player_a)
        state_b = self._peek_state(tour, player_b)

        eff_a, w_a, n_a = self.effective_rating(tour, player_a, surf)
        eff_b, w_b, n_b = self.effective_rating(tour, player_b, surf)

        prob_a_bo3 = elo_expected_score(eff_a, eff_b, scale=self.config.scale)
        prob_a = bo3_to_bo5_probability(prob_a_bo3) if best_of == 5 else prob_a_bo3

        return MatchPrediction(
            prob_a=prob_a,
            prob_b=1.0 - prob_a,
            prob_a_bo3=prob_a_bo3,
            player_a_overall_elo=state_a.overall_elo,
            player_b_overall_elo=state_b.overall_elo,
            player_a_effective_elo=eff_a,
            player_b_effective_elo=eff_b,
            player_a_surface_matches=n_a,
            player_b_surface_matches=n_b,
            player_a_surface_weight=w_a,
            player_b_surface_weight=w_b,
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
    ) -> bool:
        """Update overall and surface Elo after a match completes.

        Walkovers (``is_walkover=True``) do NOT modify any ratings or match
        counts and return ``False``.
        """
        surf = self._validate_surface(surface)
        if is_walkover:
            return False

        w_state = self._get_or_create_state(tour, winner)
        l_state = self._get_or_create_state(tour, loser)

        # Anchor a player's first match on a surface to their pre-match overall Elo
        # (never to 1500) so an established top player isn't penalized on debut.
        w_surf_pre = w_state.surface_elo.get(surf, w_state.overall_elo)
        l_surf_pre = l_state.surface_elo.get(surf, l_state.overall_elo)

        # Pre-match expected scores (computed strictly before any mutation)
        exp_overall_bo3 = elo_expected_score(
            w_state.overall_elo, l_state.overall_elo, scale=self.config.scale
        )
        exp_overall = bo3_to_bo5_probability(exp_overall_bo3) if best_of == 5 else exp_overall_bo3

        exp_surf_bo3 = elo_expected_score(w_surf_pre, l_surf_pre, scale=self.config.scale)
        exp_surf = bo3_to_bo5_probability(exp_surf_bo3) if best_of == 5 else exp_surf_bo3

        k_w_overall = self.k_factor(w_state.overall_matches, best_of=best_of, is_retirement=is_retirement)
        k_l_overall = self.k_factor(l_state.overall_matches, best_of=best_of, is_retirement=is_retirement)

        w_surf_n = w_state.surface_matches.get(surf, 0)
        l_surf_n = l_state.surface_matches.get(surf, 0)
        k_w_surf = self.k_factor(w_surf_n, best_of=best_of, is_retirement=is_retirement)
        k_l_surf = self.k_factor(l_surf_n, best_of=best_of, is_retirement=is_retirement)

        # Apply updates symmetrically for winner (score=1) and loser (score=0)
        w_state.overall_elo += k_w_overall * (1.0 - exp_overall)
        l_state.overall_elo += k_l_overall * (0.0 - (1.0 - exp_overall))
        w_state.overall_matches += 1
        l_state.overall_matches += 1

        w_state.surface_elo[surf] = w_surf_pre + k_w_surf * (1.0 - exp_surf)
        l_state.surface_elo[surf] = l_surf_pre + k_l_surf * (0.0 - (1.0 - exp_surf))
        w_state.surface_matches[surf] = w_surf_n + 1
        l_state.surface_matches[surf] = l_surf_n + 1

        return True

    def evaluate_chronologically(
        self,
        matches: Iterable[NormalizedMatch],
    ) -> list[EvaluatedMatch]:
        """Run a strict single-pass predict-then-update walk-forward sequence."""
        evaluated: list[EvaluatedMatch] = []
        for match in matches:
            # 1. Predict strictly BEFORE updating ratings with this match's result
            pred = self.predict_match(
                tour=match.tour,
                player_a=match.winner,
                player_b=match.loser,
                surface=match.surface,
                best_of=match.best_of,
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
            )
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
                )
            )
        return evaluated
