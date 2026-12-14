"""High-precision tennis player name matcher for connecting Kalshi to our Elo database.

Handles the real-world naming mismatch between:
- Kalshi full player names (e.g., ``"Félix Auger-Aliassime"``, ``"Iga Świątek"``,
  ``"Alex de Minaur"``, ``"J.J. Wolf"``),
- Abbreviated ``tennis-data.co.uk`` names (e.g., ``"Sinner J."``, ``"Swiatek I."``,
  ``"Auger-Aliassime F."``, ``"De Minaur A."``, ``"Pliskova Ka."``, ``"Wolf J.J."``),
- Full Sackmann/TML archive names (e.g., ``"Jannik Sinner"``, ``"Felix Auger Aliassime"``).

Safety principle (per AGENTS.md):
- **Never guess blindly.** Every heuristic tier requires a *unique* candidate
  within the same tour (``ATP`` vs. ``WTA``) and guards against conflicting full
  first names (e.g., ``"Mirra Andreeva"`` will NEVER match ``"Maria Andreeva"``).
- Ambiguous matches return ``status="ambiguous"`` with candidate names so they
  can be resolved explicitly in ``data/processed/player_aliases.json``.
- Unknown players return ``status="unmatched"`` and must NEVER be silently
  assigned a fake 1500 Elo for trading.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterable, Literal
import unicodedata

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ALIASES_PATH = REPO_ROOT / "data" / "processed" / "player_aliases.json"

MatchStatus = Literal["matched", "unmatched", "ambiguous"]

SURNAME_PARTICLES = frozenset({"de", "del", "della", "da", "di", "van", "von", "la", "le", "el", "al", "st", "mc", "mac", "o"})


@dataclass(frozen=True)
class MatchResult:
    """Result of matching a Kalshi player name against one tour's Elo roster."""

    query: str
    tour: str
    status: MatchStatus
    confidence: float
    matched_name: str | None = None
    elo_key: tuple[str, str] | None = None
    method: str = ""
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ParsedName:
    """Internal normalized representation of a full or abbreviated player name."""

    raw: str
    norm_full: str
    tokens: tuple[str, ...]
    collapsed_tokens: tuple[str, ...]
    is_abbreviated: bool
    given_tokens: tuple[str, ...]
    surname_tokens: tuple[str, ...]
    first_initial: str
    first_prefix2: str


def strip_accents(text: str) -> str:
    """Convert accented Unicode characters to plain ASCII equivalents."""
    return unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii")


def normalize_text(name: str) -> str:
    """Lowercase ASCII normalization preserving word boundaries cleanly."""
    ascii_str = strip_accents(name).lower()
    ascii_str = ascii_str.replace("'", "").replace("’", "").replace("`", "")
    ascii_str = re.sub(r"[^a-z\s]", " ", ascii_str)
    return " ".join(ascii_str.split())


def _is_initial_token(raw_token: str) -> bool:
    """Return True if ``raw_token`` looks like an abbreviated tennis-data initial.

    Examples: ``"J."``, ``"J.J."``, ``"T.M."``, ``"Ka."``, ``"Kr."``, ``"Zh."``, ``"A"``.
    """
    tok = raw_token.strip()
    if not tok:
        return False
    if "." in tok:
        letters = re.sub(r"[^a-zA-Z]", "", tok)
        return 1 <= len(letters) <= 3
    return len(tok) == 1 and tok.isalpha()


def parse_player_name(raw_name: str) -> _ParsedName:
    """Parse either ``First [Middle] Last`` or abbreviated ``Last [Compound] F.[M.]``."""
    ascii_raw = strip_accents(raw_name or "").strip()
    raw_parts = [p for p in re.split(r"\s+", ascii_raw) if p]

    # Tokens with hyphens split into separate words ("Auger-Aliassime" -> ("auger", "aliassime"))
    norm_full = normalize_text(ascii_raw)
    tokens = tuple(norm_full.split())

    # Collapsed tokens join hyphenated chunks ("Auger-Aliassime" -> "augeraliassime")
    collapsed_str = re.sub(r"[^a-z\s-]", " ", ascii_raw.replace("'", "").replace("’", "").lower())
    collapsed_tokens = tuple(t.replace("-", "") for t in collapsed_str.split() if t.replace("-", ""))

    if not tokens:
        return _ParsedName(
            raw=raw_name,
            norm_full="",
            tokens=(),
            collapsed_tokens=(),
            is_abbreviated=False,
            given_tokens=(),
            surname_tokens=(),
            first_initial="",
            first_prefix2="",
        )

    # Detect tennis-data.co.uk abbreviated trailing initials: e.g. "Sinner J.", "Wolf J.J.", "Pliskova Ka."
    trailing_initial_count = 0
    for part in reversed(raw_parts):
        if _is_initial_token(part):
            trailing_initial_count += 1
        else:
            break

    is_abbreviated = trailing_initial_count > 0 and trailing_initial_count < len(raw_parts)

    if is_abbreviated:
        surname_raw = " ".join(raw_parts[:-trailing_initial_count])
        given_raw = " ".join(raw_parts[-trailing_initial_count:])
        surname_tokens = tuple(normalize_text(surname_raw).split())
        # Keep letter chunks from initials ("Ka." -> ("ka",), "J.J." -> ("j", "j"))
        given_tokens = tuple(normalize_text(given_raw).split())
        first_chunk = given_tokens[0] if given_tokens else ""
        first_initial = first_chunk[0] if first_chunk else ""
        first_prefix2 = first_chunk[:2] if len(first_chunk) >= 2 else ""
    else:
        # Standard "First [Middle...] Last" order (e.g. "Alex de Minaur", "Roberto Bautista Agut")
        if len(tokens) == 1:
            given_tokens = ()
            surname_tokens = tokens
        else:
            # Handle leading initials like "J.J. Wolf" -> given=("j", "j"), surname=("wolf",)
            lead_initials = 0
            for part in raw_parts[:-1]:
                if _is_initial_token(part):
                    lead_initials += 1
                else:
                    break
            if lead_initials > 0:
                given_tokens = tuple(normalize_text(" ".join(raw_parts[:lead_initials])).split())
                surname_tokens = tuple(normalize_text(" ".join(raw_parts[lead_initials:])).split())
            else:
                # Attach surname particles like "de", "van de" to the surname
                split_idx = 1
                if len(tokens) >= 3 and tokens[1] in SURNAME_PARTICLES:
                    split_idx = 1
                elif len(tokens) == 2:
                    split_idx = 1
                else:
                    # Keep first token as given name; remaining tokens are middle+surname candidates
                    split_idx = 1
                given_tokens = tokens[:split_idx]
                surname_tokens = tokens[split_idx:]
        first_chunk = given_tokens[0] if given_tokens else ""
        first_initial = first_chunk[0] if first_chunk else ""
        first_prefix2 = first_chunk[:2] if len(first_chunk) >= 2 else ""

    return _ParsedName(
        raw=raw_name,
        norm_full=norm_full,
        tokens=tokens,
        collapsed_tokens=collapsed_tokens,
        is_abbreviated=is_abbreviated,
        given_tokens=given_tokens,
        surname_tokens=surname_tokens,
        first_initial=first_initial,
        first_prefix2=first_prefix2,
    )


def _surname_variants(parsed: _ParsedName) -> set[tuple[str, ...]]:
    """Generate clean surname token variants (full compound, collapsed, and last token)."""
    variants: set[tuple[str, ...]] = set()
    if not parsed.surname_tokens:
        return variants
    variants.add(parsed.surname_tokens)
    # Joined form for hyphenated surnames ("auger", "aliassime") -> ("augeraliassime",)
    if len(parsed.surname_tokens) >= 2:
        variants.add(("".join(parsed.surname_tokens),))
    # Final surname token (e.g. "Carlos Alcaraz Garfia" -> ("garfia",), "Tomas Martin Etcheverry" -> ("etcheverry",))
    variants.add((parsed.surname_tokens[-1],))
    # Penultimate token when Spanish/Portuguese double surname appears ("Roberto Bautista Agut" -> ("bautista", "agut"))
    if len(parsed.surname_tokens) >= 2:
        variants.add(parsed.surname_tokens[-2:])
    return variants


def _first_names_compatible(query: _ParsedName, candidate: _ParsedName) -> bool:
    """Ensure two full first names never falsely match on first initial alone.

    For example:
    - ``"Mirra Andreeva"`` vs ``"Andreeva M."`` -> compatible (candidate is abbreviated)
    - ``"Mirra Andreeva"`` vs ``"Maria Andreeva"`` -> INCOMPATIBLE (both full first names differ!)
    - ``"Karolina Pliskova"`` vs ``"Pliskova Ka."`` -> compatible (``"karolina".startswith("ka")``)
    - ``"Kristyna Pliskova"`` vs ``"Pliskova Ka."`` -> INCOMPATIBLE (``"kristyna"`` does not start with ``"ka"``)
    """
    if not query.first_initial or not candidate.first_initial:
        return False
    if query.first_initial != candidate.first_initial:
        return False

    q_first = query.given_tokens[0] if query.given_tokens else ""
    c_first = candidate.given_tokens[0] if candidate.given_tokens else ""

    # If one side is abbreviated (e.g., "J.", "Ka.", "Zh."): enforce prefix compatibility
    if query.is_abbreviated or len(q_first) <= 2:
        if len(q_first) == 2 and len(c_first) >= 2:
            return c_first.startswith(q_first)
        return c_first.startswith(q_first[:1])
    if candidate.is_abbreviated or len(c_first) <= 2:
        if len(c_first) == 2 and len(q_first) >= 2:
            return q_first.startswith(c_first)
        return q_first.startswith(c_first[:1])

    # Both sides have full first names (length >= 3): require exact first-name match
    return q_first == c_first


def load_player_aliases(aliases_path: Path = DEFAULT_ALIASES_PATH) -> dict[str, dict[str, str]]:
    """Load tour-scoped manual player-name overrides from JSON."""
    if not aliases_path.exists():
        return {"ATP": {}, "WTA": {}}
    raw = json.loads(aliases_path.read_text(encoding="utf-8"))
    result: dict[str, dict[str, str]] = {"ATP": {}, "WTA": {}}
    for tour in ("ATP", "WTA"):
        section = raw.get(tour) or {}
        if isinstance(section, dict):
            result[tour] = {normalize_text(k): str(v).strip() for k, v in section.items() if k and v}
    return result


class PlayerNameMatcher:
    """High-confidence, tour-scoped player name matcher with manual alias overrides."""

    def __init__(
        self,
        roster_by_tour: dict[str, Iterable[str]],
        aliases_path: Path | None = DEFAULT_ALIASES_PATH,
        aliases: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self._aliases: dict[str, dict[str, str]] = {"ATP": {}, "WTA": {}}
        if aliases_path is not None:
            loaded = load_player_aliases(aliases_path)
            for tour, mapping in loaded.items():
                self._aliases[tour].update(mapping)
        if aliases is not None:
            for tour, mapping in aliases.items():
                t_up = tour.strip().upper()
                self._aliases.setdefault(t_up, {}).update(
                    {normalize_text(k): str(v).strip() for k, v in mapping.items() if k and v}
                )

        # Build fast lookup indices per tour
        self._roster_parsed: dict[str, dict[str, _ParsedName]] = {}
        self._exact_index: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        self._collapsed_index: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        self._token_set_index: dict[str, dict[tuple[str, ...], list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self._surname_prefix2_index: dict[str, dict[tuple[tuple[str, ...], str], list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self._compound_surname_init_index: dict[str, dict[tuple[tuple[str, ...], str], list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self._last_initial_index: dict[str, dict[tuple[str, str], list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )

        for tour, names in roster_by_tour.items():
            t_up = tour.strip().upper()
            self._roster_parsed[t_up] = {}
            seen_norm: set[str] = set()
            for raw_name in sorted(set(names)):
                cleaned = raw_name.strip()
                if not cleaned:
                    continue
                parsed = parse_player_name(cleaned)
                if not parsed.norm_full or parsed.norm_full in seen_norm:
                    continue
                seen_norm.add(parsed.norm_full)
                self._roster_parsed[t_up][cleaned] = parsed

                self._exact_index[t_up][parsed.norm_full].append(cleaned)
                collapsed_key = " ".join(parsed.collapsed_tokens)
                self._collapsed_index[t_up][collapsed_key].append(cleaned)
                if len(parsed.tokens) >= 2 and not parsed.is_abbreviated:
                    self._token_set_index[t_up][tuple(sorted(parsed.tokens))].append(cleaned)

                for s_var in _surname_variants(parsed):
                    if parsed.first_prefix2:
                        self._surname_prefix2_index[t_up][(s_var, parsed.first_prefix2)].append(cleaned)
                    if parsed.first_initial and len(s_var) >= 2:
                        self._compound_surname_init_index[t_up][(s_var, parsed.first_initial)].append(cleaned)

                if parsed.surname_tokens and parsed.first_initial:
                    for last_tok in {parsed.surname_tokens[-1], "".join(parsed.surname_tokens)}:
                        self._last_initial_index[t_up][(last_tok, parsed.first_initial)].append(cleaned)

    @staticmethod
    def _make_elo_key(tour: str, matched_name: str) -> tuple[str, str]:
        return (tour.strip().upper(), " ".join(matched_name.strip().split()).lower())

    def _resolve_candidates(
        self,
        query_raw: str,
        query_parsed: _ParsedName,
        tour: str,
        raw_candidates: list[str],
        confidence: float,
        method: str,
        require_first_compat: bool = True,
    ) -> MatchResult | None:
        unique_cands = sorted(set(raw_candidates))
        if require_first_compat:
            unique_cands = [
                c
                for c in unique_cands
                if _first_names_compatible(query_parsed, self._roster_parsed[tour][c])
            ]
        if len(unique_cands) == 1:
            hit = unique_cands[0]
            return MatchResult(
                query=query_raw,
                tour=tour,
                status="matched",
                confidence=confidence,
                matched_name=hit,
                elo_key=self._make_elo_key(tour, hit),
                method=method,
                candidates=(hit,),
            )
        if len(unique_cands) > 1:
            return MatchResult(
                query=query_raw,
                tour=tour,
                status="ambiguous",
                confidence=0.0,
                matched_name=None,
                elo_key=None,
                method=f"ambiguous_{method}",
                candidates=tuple(unique_cands),
            )
        return None

    def match(self, raw_name: str, tour: str) -> MatchResult:
        """Match a player name against the specified tour's Elo roster without blind guessing."""
        t_up = tour.strip().upper()
        if t_up not in self._roster_parsed:
            return MatchResult(
                query=raw_name,
                tour=t_up,
                status="unmatched",
                confidence=0.0,
                method="unknown_tour",
            )

        parsed = parse_player_name(raw_name)
        if not parsed.norm_full:
            return MatchResult(
                query=raw_name,
                tour=t_up,
                status="unmatched",
                confidence=0.0,
                method="empty_name",
            )

        # Tier 0: Explicit manual alias override from data/processed/player_aliases.json
        alias_target = self._aliases.get(t_up, {}).get(parsed.norm_full)
        if alias_target:
            target_parsed = parse_player_name(alias_target)
            exact_hits = self._exact_index[t_up].get(target_parsed.norm_full, [])
            if len(exact_hits) == 1:
                hit = exact_hits[0]
                return MatchResult(
                    query=raw_name,
                    tour=t_up,
                    status="matched",
                    confidence=1.0,
                    matched_name=hit,
                    elo_key=self._make_elo_key(t_up, hit),
                    method="alias",
                    candidates=(hit,),
                )

        # Tier 1: Exact normalized full-name or collapsed hyphen/apostrophe match
        res = self._resolve_candidates(
            raw_name,
            parsed,
            t_up,
            self._exact_index[t_up].get(parsed.norm_full, []),
            confidence=1.0,
            method="exact",
            require_first_compat=False,
        )
        if res is not None:
            return res

        collapsed_key = " ".join(parsed.collapsed_tokens)
        res = self._resolve_candidates(
            raw_name,
            parsed,
            t_up,
            self._collapsed_index[t_up].get(collapsed_key, []),
            confidence=0.99,
            method="exact_collapsed",
            require_first_compat=False,
        )
        if res is not None:
            return res

        # Tier 2: Reordered full-name tokens ("Zheng Qinwen" <-> "Qinwen Zheng")
        if len(parsed.tokens) >= 2 and not parsed.is_abbreviated:
            res = self._resolve_candidates(
                raw_name,
                parsed,
                t_up,
                self._token_set_index[t_up].get(tuple(sorted(parsed.tokens)), []),
                confidence=0.98,
                method="reordered_tokens",
                require_first_compat=False,
            )
            if res is not None:
                return res

        # Tier 3: Surname + 2-char first-name prefix (e.g. "Karolina Pliskova" <-> "Pliskova Ka.")
        if parsed.first_prefix2:
            p2_cands: list[str] = []
            for s_var in _surname_variants(parsed):
                p2_cands.extend(self._surname_prefix2_index[t_up].get((s_var, parsed.first_prefix2), []))
            res = self._resolve_candidates(
                raw_name, parsed, t_up, p2_cands, confidence=0.96, method="surname_prefix2"
            )
            if res is not None:
                return res

        # Tier 4: Compound multi-word surname + first initial ("Alex de Minaur" <-> "De Minaur A.")
        if parsed.first_initial:
            comp_cands: list[str] = []
            for s_var in _surname_variants(parsed):
                if len(s_var) >= 2:
                    comp_cands.extend(
                        self._compound_surname_init_index[t_up].get((s_var, parsed.first_initial), [])
                    )
            res = self._resolve_candidates(
                raw_name, parsed, t_up, comp_cands, confidence=0.93, method="compound_surname_initial"
            )
            if res is not None:
                return res

        # Tier 5: Exact surname + first initial ("Jannik Sinner" <-> "Sinner J.")
        if parsed.surname_tokens and parsed.first_initial:
            li_cands: list[str] = []
            for last_tok in {parsed.surname_tokens[-1], "".join(parsed.surname_tokens)}:
                li_cands.extend(self._last_initial_index[t_up].get((last_tok, parsed.first_initial), []))
            res = self._resolve_candidates(
                raw_name, parsed, t_up, li_cands, confidence=0.90, method="last_name_first_initial"
            )
            if res is not None:
                return res

        return MatchResult(
            query=raw_name,
            tour=t_up,
            status="unmatched",
            confidence=0.0,
            method="no_match",
        )
