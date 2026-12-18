"""Download, cache, and normalize historical ATP & WTA tennis match data (Tour + Challenger + Qualifying + ITF).

Data source strategy (strictly read-only public research data):
1. Primary (Tour benchmark): ``http://www.tennis-data.co.uk`` annual ATP & WTA
   ``.xlsx`` files (supports local cached files under ``data/raw/tennis_data/``
   or direct download when reachable, including W1..W5/L1..L5 game scores and
   Pinnacle/Bet365 closing odds).
2. Open GitHub research archives (automatic fallback & multi-tier coverage):
   - ``Aneeshers/tennis-sackmann-archive`` (2018–2026):
     * Main Tour: ``atp_matches_{year}.csv``, ``wta_matches_{year}.csv``
     * Qualifying & Challenger: ``atp_matches_qual_chall_{year}.csv``,
       ``wta_matches_qual_itf_{year}.csv``
     * ATP Futures/ITF: ``atp_matches_futures_{year}.csv``
   - ``Tennismylife/TML-Database``: optional live 2026 ATP supplement.
   - ``sumeetamin/tennis-history-data`` (``atp_wta_match_odds.csv``):
     * Real Pinnacle closing odds joined to main-tour matches for the 2023–2026
       benchmark.
     * Recent post-archive ATP/WTA/Challenger/ITF match results strictly after
       the Sackmann cutoff so live Kalshi ratings stay current.

Critical data hygiene enforced here:
- Clean cross-source deduplication so no match is ever double-counted.
- Missing serve/return box-score columns stay ``None`` (blank in CSV) — NEVER
  zero-filled (blank on lower ITF draws means missing telemetry, NOT zero aces
  or zero service points!).
- Every match carries an explicit ``match_tier`` (``Tour``, ``Qualifying``,
  ``Challenger``, or ``ITF``) and strict chronological sort order where
  qualifying rounds (``Q1..Q4``) always precede main-draw rounds.

Usage:
    python3 -m src.data_loader --tiers tour   # Tour-only benchmark (data/processed/matches_normalized.csv)
    python3 -m src.data_loader --tiers all    # Full Tour + Qual + Challenger + ITF (data/processed/matches_full_normalized.csv)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
import re
from typing import Any
import unicodedata

import openpyxl
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
DEFAULT_PROCESSED_PATH = REPO_ROOT / "data" / "processed" / "matches_normalized.csv"
DEFAULT_FULL_PROCESSED_PATH = REPO_ROOT / "data" / "processed" / "matches_full_normalized.csv"

TENNIS_DATA_ATP_URL = "http://www.tennis-data.co.uk/{year}/{year}.xlsx"
TENNIS_DATA_WTA_URL = "http://www.tennis-data.co.uk/{year}w/{year}.xlsx"

SACKMANN_BASE_URL = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main"
SACKMANN_ARCHIVE_URL = f"{SACKMANN_BASE_URL}/{{tour}}/{{tour}}_matches_{{year}}.csv"
SACKMANN_ATP_QUAL_CHALL_URL = f"{SACKMANN_BASE_URL}/atp/atp_matches_qual_chall_{{year}}.csv"
SACKMANN_ATP_FUTURES_URL = f"{SACKMANN_BASE_URL}/atp/atp_matches_futures_{{year}}.csv"
SACKMANN_WTA_QUAL_ITF_URL = f"{SACKMANN_BASE_URL}/wta/wta_matches_qual_itf_{{year}}.csv"

TML_ATP_URL = "https://raw.githubusercontent.com/Tennismylife/TML-Database/master/{year}.csv"
TML_ONGOING_URL = "https://raw.githubusercontent.com/Tennismylife/TML-Database/master/ongoing_tourneys.csv"

PINNACLE_ODDS_URL = (
    "https://raw.githubusercontent.com/sumeetamin/tennis-history-data/main/"
    "data/odds/atp_wta_match_odds.csv"
)

VALID_SURFACES = {"Hard", "Clay", "Grass"}
VALID_TIERS = ("Tour", "Qualifying", "Challenger", "ITF")

SURFACE_MAP = {
    "hard": "Hard",
    "dur": "Hard",
    "dur interieur": "Hard",
    "clay": "Clay",
    "terre battue": "Clay",
    "grass": "Grass",
    "gazon": "Grass",
}

ROUND_ORDER_MAP = {
    # Qualifying rounds strictly BEFORE main draw
    "Q1": -3,
    "Q2": -2,
    "Q3": -1,
    "Q4": 0,
    # Sackmann / TML main-draw round codes
    "ER": 0,
    "RR": 1,
    "R128": 2,
    "R64": 3,
    "R32": 4,
    "R16": 5,
    "QF": 6,
    "SF": 7,
    "BR": 8,
    "F": 9,
    # tennis-data.co.uk round labels
    "ROUND ROBIN": 1,
    "1ST ROUND": 2,
    "2ND ROUND": 3,
    "3RD ROUND": 4,
    "4TH ROUND": 5,
    "QUARTERFINALS": 6,
    "SEMIFINALS": 7,
    "THE FINAL": 9,
}

NORMALIZED_COLUMNS = [
    "match_id",
    "tour",
    "match_tier",
    "tourney_date",
    "match_date",
    "tourney_id",
    "tourney_name",
    "round",
    "round_order",
    "match_num",
    "surface",
    "best_of",
    "winner",
    "loser",
    "score",
    "winner_games",
    "loser_games",
    "is_retirement",
    "is_walkover",
    "winner_odds",
    "loser_odds",
    "market_winner_prob",
    "odds_source",
    "w_svpt",
    "w_1st_won",
    "w_2nd_won",
    "w_sv_gms",
    "w_bp_saved",
    "w_bp_faced",
    "l_svpt",
    "l_1st_won",
    "l_2nd_won",
    "l_sv_gms",
    "l_bp_saved",
    "l_bp_faced",
]


@dataclass(frozen=True)
class NormalizedMatch:
    """One cleaned, chronologically ordered ATP or WTA singles match."""

    match_id: str
    tour: str
    tourney_date: str
    match_date: str
    tourney_id: str
    tourney_name: str
    round: str
    round_order: int
    match_num: int
    surface: str
    best_of: int
    winner: str
    loser: str
    score: str
    is_retirement: bool
    is_walkover: bool
    winner_odds: float | None = None
    loser_odds: float | None = None
    market_winner_prob: float | None = None
    odds_source: str = ""
    # Milestone 5 multi-tier, games-margin, and strict nullable serve/return columns
    match_tier: str = "Tour"
    winner_games: int | None = None
    loser_games: int | None = None
    w_svpt: int | None = None
    w_1st_won: int | None = None
    w_2nd_won: int | None = None
    w_sv_gms: int | None = None
    w_bp_saved: int | None = None
    w_bp_faced: int | None = None
    l_svpt: int | None = None
    l_1st_won: int | None = None
    l_2nd_won: int | None = None
    l_sv_gms: int | None = None
    l_bp_saved: int | None = None
    l_bp_faced: int | None = None

    def to_csv_row(self) -> dict[str, Any]:
        def _opt_int(v: int | None) -> str:
            return str(v) if v is not None else ""

        return {
            "match_id": self.match_id,
            "tour": self.tour,
            "match_tier": self.match_tier,
            "tourney_date": self.tourney_date,
            "match_date": self.match_date,
            "tourney_id": self.tourney_id,
            "tourney_name": self.tourney_name,
            "round": self.round,
            "round_order": self.round_order,
            "match_num": self.match_num,
            "surface": self.surface,
            "best_of": self.best_of,
            "winner": self.winner,
            "loser": self.loser,
            "score": self.score,
            "winner_games": _opt_int(self.winner_games),
            "loser_games": _opt_int(self.loser_games),
            "is_retirement": "true" if self.is_retirement else "false",
            "is_walkover": "true" if self.is_walkover else "false",
            "winner_odds": f"{self.winner_odds:.4f}" if self.winner_odds is not None else "",
            "loser_odds": f"{self.loser_odds:.4f}" if self.loser_odds is not None else "",
            "market_winner_prob": (
                f"{self.market_winner_prob:.6f}" if self.market_winner_prob is not None else ""
            ),
            "odds_source": self.odds_source,
            "w_svpt": _opt_int(self.w_svpt),
            "w_1st_won": _opt_int(self.w_1st_won),
            "w_2nd_won": _opt_int(self.w_2nd_won),
            "w_sv_gms": _opt_int(self.w_sv_gms),
            "w_bp_saved": _opt_int(self.w_bp_saved),
            "w_bp_faced": _opt_int(self.w_bp_faced),
            "l_svpt": _opt_int(self.l_svpt),
            "l_1st_won": _opt_int(self.l_1st_won),
            "l_2nd_won": _opt_int(self.l_2nd_won),
            "l_sv_gms": _opt_int(self.l_sv_gms),
            "l_bp_saved": _opt_int(self.l_bp_saved),
            "l_bp_faced": _opt_int(self.l_bp_faced),
        }


def build_http_session() -> requests.Session:
    """Create a read-only requests session with safe retries for GET downloads."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "kalshi-tennis-lab/0.5 (personal research data loader)",
            "Accept": "*/*",
        }
    )
    retry = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def de_vig_odds(odds_a: float, odds_b: float) -> tuple[float, float]:
    """Convert two decimal bookmaker odds into vig-free implied probabilities."""
    if odds_a <= 1.0 or odds_b <= 1.0:
        raise ValueError(f"Decimal odds must be > 1.0, got ({odds_a}, {odds_b}).")
    raw_a = 1.0 / odds_a
    raw_b = 1.0 / odds_b
    overround = raw_a + raw_b
    return raw_a / overround, raw_b / overround


def normalize_surface(raw_surface: str | None) -> str | None:
    """Map raw surface strings (English or French) to Hard, Clay, or Grass."""
    if not raw_surface:
        return None
    cleaned = unicodedata.normalize("NFKD", str(raw_surface)).encode("ascii", "ignore").decode("ascii")
    cleaned = " ".join(cleaned.strip().lower().split())
    return SURFACE_MAP.get(cleaned)


def normalize_player_name(raw_name: str | None) -> str:
    """Normalize a player name to lowercase ASCII tokens for cross-source joins."""
    if not raw_name:
        return ""
    ascii_name = unicodedata.normalize("NFKD", str(raw_name)).encode("ascii", "ignore").decode("ascii")
    ascii_name = re.sub(r"[^a-zA-Z\s]", " ", ascii_name).lower()
    return " ".join(ascii_name.split())


def player_short_key(normalized_name: str) -> str:
    """Return a fallback key ``(last_token, first_initial)`` for joining name variants."""
    parts = normalized_name.split()
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return f"{parts[-1]}:{parts[0][0]}"


def detect_retirement_and_walkover(
    score: str | None = "",
    comment: str | None = "",
) -> tuple[bool, bool]:
    """Identify whether a match ended by retirement/default or pre-start walkover."""
    score_up = (score or "").upper()
    comment_up = (comment or "").upper()
    tokens = set(re.findall(r"[A-Z/]+", score_up))

    is_walkover = (
        "WALKOVER" in comment_up
        or "W/O" in score_up
        or "WO" in tokens
        or "WALKOVER" in tokens
    )
    if is_walkover:
        return False, True

    is_retirement = (
        "RETIRED" in comment_up
        or "RET" in tokens
        or "DEF" in tokens
        or "DEFAULT" in comment_up
        or "DISQUALIF" in comment_up
    )
    return is_retirement, False


def parse_games_from_score(
    score: str | None,
    is_walkover: bool = False,
) -> tuple[int | None, int | None]:
    """Extract ``(winner_games, loser_games)`` from a score string without counting tiebreak points.

    Examples:
    - ``"6-4 7-6(4)"`` -> ``(13, 10)``
    - ``"6-1 3-6 [10-7]"`` -> ``(10, 7)`` (super-tiebreak counts as 1 game to winner)
    - ``"W/O"`` -> ``(None, None)``
    """
    if is_walkover or not score:
        return None, None

    # Strip tiebreak parentheticals like "(4)" before parsing set scores
    cleaned = re.sub(r"\([^)]*\)", "", score)
    w_total = 0
    l_total = 0
    found_any = False

    # Bracketed match tiebreak e.g. [10-8] counts as 1 deciding game for the winner of the bracket
    for m_tb in re.finditer(r"\[(\d+)\s*-\s*(\d+)\]", cleaned):
        a, b = int(m_tb.group(1)), int(m_tb.group(2))
        if a > b:
            w_total += 1
        elif b > a:
            l_total += 1
        found_any = True
    cleaned = re.sub(r"\[[^\]]*\]", "", cleaned)

    for m_set in re.finditer(r"\b(\d{1,2})-(\d{1,2})\b", cleaned):
        wg, lg = int(m_set.group(1)), int(m_set.group(2))
        # Guard against unbracketed super-tiebreak scores like 10-7
        if max(wg, lg) >= 10 and abs(wg - lg) >= 2 and min(wg, lg) < 10:
            if wg > lg:
                w_total += 1
            else:
                l_total += 1
        else:
            w_total += wg
            l_total += lg
        found_any = True

    if not found_any or (w_total == 0 and l_total == 0):
        return None, None
    return w_total, l_total


def _parse_optional_nonneg_int(value: Any) -> int | None:
    """Parse a non-negative integer field strictly — blank/missing returns None (NEVER 0!)."""
    if value in (None, "", "N/A", "nan", "NaN", "None"):
        return None
    try:
        fval = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if fval < 0 or fval != int(fval):
        return None
    return int(fval)


def parse_serve_box_score(row: dict[str, Any]) -> dict[str, int | None]:
    """Parse winner & loser serve/return box-score columns strictly without zero-imputation.

    Blank or zero-placeholder telemetry (such as ``svpt == 0`` or ``SvGms == 0``
    in partial feeds) is kept as ``None`` so downstream models never mistake
    missing lower-tier coverage for zero service points or zero holds.
    """
    out: dict[str, int | None] = {
        "w_svpt": None,
        "w_1st_won": None,
        "w_2nd_won": None,
        "w_sv_gms": None,
        "w_bp_saved": None,
        "w_bp_faced": None,
        "l_svpt": None,
        "l_1st_won": None,
        "l_2nd_won": None,
        "l_sv_gms": None,
        "l_bp_saved": None,
        "l_bp_faced": None,
    }

    for side in ("w", "l"):
        svpt = _parse_optional_nonneg_int(row.get(f"{side}_svpt"))
        won1 = _parse_optional_nonneg_int(row.get(f"{side}_1stWon"))
        won2 = _parse_optional_nonneg_int(row.get(f"{side}_2ndWon"))
        if svpt is not None and svpt >= 10 and won1 is not None and won2 is not None and (won1 + won2) <= svpt:
            out[f"{side}_svpt"] = svpt
            out[f"{side}_1st_won"] = won1
            out[f"{side}_2nd_won"] = won2

        sv_gms = _parse_optional_nonneg_int(row.get(f"{side}_SvGms"))
        bp_saved = _parse_optional_nonneg_int(row.get(f"{side}_bpSaved"))
        bp_faced = _parse_optional_nonneg_int(row.get(f"{side}_bpFaced"))
        if (
            sv_gms is not None
            and sv_gms >= 2
            and bp_saved is not None
            and bp_faced is not None
            and bp_saved <= bp_faced
            and (bp_faced - bp_saved) <= sv_gms
        ):
            out[f"{side}_sv_gms"] = sv_gms
            out[f"{side}_bp_saved"] = bp_saved
            out[f"{side}_bp_faced"] = bp_faced

    return out


def classify_sackmann_tier(
    source_kind: str,
    tourney_level: str | None,
    round_str: str | None,
) -> str:
    """Classify a Sackmann/TML match into ``Tour``, ``Qualifying``, ``Challenger``, or ``ITF``."""
    lvl = (tourney_level or "").strip().upper()
    rd = (round_str or "").strip().upper()

    if source_kind == "main":
        return "Tour"
    if source_kind == "futures":
        return "ITF"
    if rd.startswith("Q"):
        return "Qualifying"
    if lvl == "C":
        return "Challenger"
    if lvl in ("G", "M", "A", "P", "PM", "I", "F", "D", "O"):
        return "Qualifying" if source_kind in ("qual_chall", "qual_itf") else "Tour"
    return "ITF"


def classify_odds_feed_tier(categorie: str | None) -> str:
    """Classify a ``sumeetamin/tennis-history-data`` category into our 4-tier taxonomy."""
    cat = (categorie or "").strip().lower()
    if cat == "itf":
        return "ITF"
    if cat == "challenger":
        return "Challenger"
    if cat in ("main tour", "masters", "grand chelem", "coupe davis / bjk cup"):
        return "Tour"
    return "ITF"


def _parse_float(value: Any) -> float | None:
    if value in (None, "", "N/A", "nan", "NaN"):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if num > 1.0 else None


def _parse_best_of(value: Any, tour: str, tourney_name: str = "") -> int:
    try:
        parsed = int(float(value))
        if parsed in (3, 5):
            return parsed
    except (TypeError, ValueError):
        pass
    if tour == "ATP" and any(
        slam in tourney_name.lower()
        for slam in ("australian open", "french open", "roland garros", "wimbledon", "us open")
    ):
        return 5
    return 3


def _download_file(
    session: requests.Session,
    url: str,
    dest: Path,
    refresh: bool = False,
    timeout: int = 30,
) -> tuple[bool, int]:
    """Download a remote file to ``dest`` unless already cached (never bypasses 403)."""
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        return True, 200
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = session.get(url, timeout=timeout)
        if resp.status_code != 200:
            return False, resp.status_code
        dest.write_bytes(resp.content)
        return True, 200
    except requests.RequestException:
        return False, 0


def _try_download_tennis_data(
    session: requests.Session,
    raw_dir: Path,
    start_year: int,
    end_year: int,
    refresh: bool = False,
) -> list[tuple[str, int, Path]]:
    """Attempt to locate or download ATP & WTA annual files from tennis-data.co.uk."""
    td_dir = raw_dir / "tennis_data"
    found: list[tuple[str, int, Path]] = []

    for tour, template in (("ATP", TENNIS_DATA_ATP_URL), ("WTA", TENNIS_DATA_WTA_URL)):
        for year in range(start_year, end_year + 1):
            local_xlsx = td_dir / f"{tour.lower()}_{year}.xlsx"
            if local_xlsx.exists() and local_xlsx.stat().st_size > 0 and not refresh:
                found.append((tour, year, local_xlsx))
                continue

            url = template.format(year=year)
            ok, status = _download_file(session, url, local_xlsx, refresh=refresh)
            if ok:
                found.append((tour, year, local_xlsx))
            elif status == 403:
                return []

    return found


def _parse_tennis_data_xlsx(
    files: list[tuple[str, int, Path]],
) -> list[NormalizedMatch]:
    """Parse tennis-data.co.uk Excel workbooks (including W1..W5/L1..L5 games)."""
    matches: list[NormalizedMatch] = []

    for tour, year, path in files:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows_iter = ws.iter_rows(values_only=True)
        headers = [str(h).strip() if h is not None else "" for h in next(rows_iter, ())]
        idx = {name: i for i, name in enumerate(headers)}

        for row_num, values in enumerate(rows_iter, start=1):
            def get(col: str) -> Any:
                pos = idx.get(col)
                return values[pos] if pos is not None and pos < len(values) else None

            surface = normalize_surface(get("Surface"))
            if surface not in VALID_SURFACES:
                continue

            raw_date = get("Date")
            if isinstance(raw_date, datetime):
                m_date = raw_date.date().isoformat()
            elif isinstance(raw_date, date):
                m_date = raw_date.isoformat()
            elif raw_date:
                m_date = str(raw_date)[:10]
            else:
                continue

            winner = str(get("Winner") or "").strip()
            loser = str(get("Loser") or "").strip()
            if not winner or not loser:
                continue

            round_str = str(get("Round") or "").strip()
            round_order = ROUND_ORDER_MAP.get(round_str.upper(), 5)
            tourney_name = str(get("Tournament") or "").strip()
            comment = str(get("Comment") or "").strip()
            is_ret, is_wo = detect_retirement_and_walkover(score="", comment=comment)
            best_of = _parse_best_of(get("Best of"), tour=tour, tourney_name=tourney_name)

            # Parse W1..W5 and L1..L5 set games when available
            w_games = 0
            l_games = 0
            set_chunks: list[str] = []
            for set_i in range(1, 6):
                wg = _parse_optional_nonneg_int(get(f"W{set_i}"))
                lg = _parse_optional_nonneg_int(get(f"L{set_i}"))
                if wg is not None and lg is not None:
                    w_games += wg
                    l_games += lg
                    set_chunks.append(f"{wg}-{lg}")
            score_str = " ".join(set_chunks) if set_chunks else comment
            wg_opt = w_games if (set_chunks and not is_wo) else None
            lg_opt = l_games if (set_chunks and not is_wo) else None

            w_odds = l_odds = None
            odds_src = ""
            for w_col, l_col, label in (
                ("PSW", "PSL", "tennis_data_pinnacle"),
                ("B365W", "B365L", "tennis_data_bet365"),
                ("AvgW", "AvgL", "tennis_data_avg"),
            ):
                cand_w = _parse_float(get(w_col))
                cand_l = _parse_float(get(l_col))
                if cand_w and cand_l:
                    w_odds, l_odds, odds_src = cand_w, cand_l, label
                    break

            market_prob = de_vig_odds(w_odds, l_odds)[0] if (w_odds and l_odds) else None

            matches.append(
                NormalizedMatch(
                    match_id=f"td_{tour.lower()}_{year}_{row_num}",
                    tour=tour,
                    match_tier="Tour",
                    tourney_date=m_date,
                    match_date=m_date,
                    tourney_id=f"{year}-{tourney_name.lower().replace(' ', '_')}",
                    tourney_name=tourney_name,
                    round=round_str,
                    round_order=round_order,
                    match_num=row_num,
                    surface=surface,
                    best_of=best_of,
                    winner=winner,
                    loser=loser,
                    score=score_str,
                    winner_games=wg_opt,
                    loser_games=lg_opt,
                    is_retirement=is_ret,
                    is_walkover=is_wo,
                    winner_odds=w_odds,
                    loser_odds=l_odds,
                    market_winner_prob=market_prob,
                    odds_source=odds_src,
                )
            )
        wb.close()

    matches.sort(key=lambda m: (m.match_date, m.tourney_id, m.round_order, m.match_num))
    return matches


def _load_pinnacle_odds_index(
    odds_csv_path: Path,
    min_year: int = 2021,
) -> tuple[
    dict[tuple[str, tuple[str, str]], list[dict[str, Any]]],
    dict[tuple[str, tuple[str, str]], list[dict[str, Any]]],
]:
    """Index main-tour Pinnacle closing odds by exact normalized player pair and short key."""
    exact_index: dict[tuple[str, tuple[str, str]], list[dict[str, Any]]] = defaultdict(list)
    short_index: dict[tuple[str, tuple[str, str]], list[dict[str, Any]]] = defaultdict(list)

    with odds_csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("categorie") in ("ITF", "Challenger"):
                continue
            raw_date = (row.get("date") or "")[:10]
            if len(raw_date) != 10 or int(raw_date[:4]) < min_year:
                continue

            o1 = _parse_float(row.get("cote1_cloture"))
            o2 = _parse_float(row.get("cote2_cloture"))
            if not (o1 and o2):
                continue

            tour = (row.get("genre") or "").strip().upper()
            if tour not in ("ATP", "WTA"):
                continue

            p1 = normalize_player_name(row.get("joueur1"))
            p2 = normalize_player_name(row.get("joueur2"))
            if not p1 or not p2:
                continue

            winner_is_p1 = row.get("vainqueur_id") == row.get("joueur1_id")
            entry = {
                "date": date.fromisoformat(raw_date),
                "date_str": raw_date,
                "winner_norm": p1 if winner_is_p1 else p2,
                "loser_norm": p2 if winner_is_p1 else p1,
                "winner_short": player_short_key(p1 if winner_is_p1 else p2),
                "loser_short": player_short_key(p2 if winner_is_p1 else p1),
                "winner_odds": o1 if winner_is_p1 else o2,
                "loser_odds": o2 if winner_is_p1 else o1,
            }
            exact_key = (tour, tuple(sorted((p1, p2))))
            exact_index[exact_key].append(entry)

            s1, s2 = player_short_key(p1), player_short_key(p2)
            if s1 and s2:
                short_key = (tour, tuple(sorted((s1, s2))))
                short_index[short_key].append(entry)

    return exact_index, short_index


def _match_pinnacle_odds(
    tour: str,
    winner: str,
    loser: str,
    tourney_date_obj: date,
    exact_index: dict[tuple[str, tuple[str, str]], list[dict[str, Any]]],
    short_index: dict[tuple[str, tuple[str, str]], list[dict[str, Any]]],
) -> dict[str, Any] | None:
    """Match a main-draw row to its Pinnacle closing odds within the tournament window."""
    w_norm = normalize_player_name(winner)
    l_norm = normalize_player_name(loser)

    exact_hits = [
        cand
        for cand in exact_index.get((tour, tuple(sorted((w_norm, l_norm)))), [])
        if -2 <= (cand["date"] - tourney_date_obj).days <= 16 and cand["winner_norm"] == w_norm
    ]
    if len(exact_hits) == 1:
        return exact_hits[0]
    if len(exact_hits) > 1:
        return min(exact_hits, key=lambda c: abs((c["date"] - tourney_date_obj).days))

    w_short = player_short_key(w_norm)
    l_short = player_short_key(l_norm)
    if not w_short or not l_short or w_short == l_short:
        return None
    short_hits = [
        cand
        for cand in short_index.get((tour, tuple(sorted((w_short, l_short)))), [])
        if -2 <= (cand["date"] - tourney_date_obj).days <= 16 and cand["winner_short"] == w_short
    ]
    if len(short_hits) == 1:
        return short_hits[0]
    return None


def _match_richness_score(m: NormalizedMatch) -> tuple[int, int, int, int]:
    """Rank duplicate records so we always retain the highest-fidelity version."""
    tier_prio = {"Tour": 4, "Qualifying": 3, "Challenger": 2, "ITF": 1}.get(m.match_tier, 0)
    has_odds = 1 if m.market_winner_prob is not None else 0
    has_box = 1 if (m.w_svpt is not None or m.w_sv_gms is not None) else 0
    has_games = 1 if (m.winner_games is not None and m.loser_games is not None) else 0
    return (tier_prio, has_odds, has_box, has_games)


def _source_family(match_id: str) -> str:
    """Identify which upstream feed produced a match_id so distinct rounds within Sackmann never collide."""
    if match_id.startswith("recent_"):
        return "recent_odds"
    if "_tml_ongoing_" in match_id:
        return "tml"
    if match_id.startswith("td_"):
        return "tennis_data"
    return "sackmann"


def deduplicate_matches(matches: list[NormalizedMatch]) -> tuple[list[NormalizedMatch], int]:
    """Remove duplicate match records across overlapping feeds without dropping genuine rematches.

    Rules:
    - Within the same archive (e.g., Sackmann), two matches between the same
      winner/loser are duplicates ONLY if they share the same ``tourney_date``
      AND the same ``round`` (preserving legitimate Lucky-Loser Q3→R32 or
      ATP/WTA Finals RR→F rematches 2–3 days apart!).
    - Across different upstream feeds (e.g., TML ongoing or post-archive odds
      feed vs. Sackmann), two records sharing ``(tour, winner, loser)`` within
      3 calendar days are deduplicated in favor of the richer record.
    """
    buckets: dict[tuple[str, str, str], list[tuple[date, NormalizedMatch]]] = defaultdict(list)
    removed = 0

    for m in matches:
        key = (m.tour, normalize_player_name(m.winner), normalize_player_name(m.loser))
        m_date = date.fromisoformat(m.match_date)
        m_src = _source_family(m.match_id)
        existing_list = buckets[key]

        dup_idx: int | None = None
        for i, (prev_d, prev_m) in enumerate(existing_list):
            same_tourney_round = (
                m.tourney_date == prev_m.tourney_date and m.round == prev_m.round
            )
            rounds_compatible = (
                not m.round
                or not prev_m.round
                or m.round == "UNK"
                or prev_m.round == "UNK"
                or m.round == prev_m.round
            )
            cross_source_dup = (
                m_src != _source_family(prev_m.match_id)
                and rounds_compatible
                and abs((m_date - prev_d).days) <= 3
            )
            if same_tourney_round or cross_source_dup:
                dup_idx = i
                break

        if dup_idx is None:
            existing_list.append((m_date, m))
        else:
            removed += 1
            prev_d, prev_m = existing_list[dup_idx]
            if _match_richness_score(m) > _match_richness_score(prev_m):
                existing_list[dup_idx] = (m_date, m)

    deduped = [m for items in buckets.values() for _, m in items]
    deduped.sort(key=lambda m: (m.tourney_date, m.tourney_id, m.round_order, m.match_num))
    return deduped, removed


def _parse_sackmann_csv(
    csv_path: Path,
    tour: str,
    year: int,
    source_kind: str,
    exact_idx: dict[tuple[str, tuple[str, str]], list[dict[str, Any]]],
    short_idx: dict[tuple[str, tuple[str, str]], list[dict[str, Any]]],
) -> tuple[list[NormalizedMatch], int]:
    """Parse one Sackmann/TML CSV file into NormalizedMatch rows with strict nullable stats."""
    rows_out: list[NormalizedMatch] = []
    skipped_surface = 0

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_idx, row in enumerate(reader, start=1):
            surface = normalize_surface(row.get("surface"))
            if surface not in VALID_SURFACES:
                skipped_surface += 1
                continue

            raw_td = (row.get("tourney_date") or "").strip()
            if len(raw_td) != 8 or not raw_td.isdigit():
                continue
            tdate_obj = date(int(raw_td[:4]), int(raw_td[4:6]), int(raw_td[6:8]))
            tdate_str = tdate_obj.isoformat()

            winner = (row.get("winner_name") or "").strip()
            loser = (row.get("loser_name") or "").strip()
            if not winner or not loser:
                continue

            round_str = (row.get("round") or "").strip().upper()
            round_order = ROUND_ORDER_MAP.get(round_str, 5)
            try:
                match_num = int(row.get("match_num") or row_idx)
            except ValueError:
                match_num = row_idx

            tourney_id = (row.get("tourney_id") or f"{year}-{source_kind}").strip()
            tourney_name = (row.get("tourney_name") or "").strip()
            score = (row.get("score") or "").strip()
            is_ret, is_wo = detect_retirement_and_walkover(score=score)
            w_games, l_games = parse_games_from_score(score=score, is_walkover=is_wo)
            best_of = _parse_best_of(row.get("best_of"), tour=tour, tourney_name=tourney_name)
            match_tier = classify_sackmann_tier(source_kind, row.get("tourney_level"), round_str)
            box = parse_serve_box_score(row)

            # Join main-tour Pinnacle closing odds strictly on Tour matches
            if source_kind == "main":
                odds_hit = _match_pinnacle_odds(
                    tour=tour,
                    winner=winner,
                    loser=loser,
                    tourney_date_obj=tdate_obj,
                    exact_index=exact_idx,
                    short_index=short_idx,
                )
            else:
                odds_hit = None

            if odds_hit:
                w_odds = float(odds_hit["winner_odds"])
                l_odds = float(odds_hit["loser_odds"])
                m_prob = de_vig_odds(w_odds, l_odds)[0]
                m_date = odds_hit["date_str"]
                odds_src = "pinnacle_close"
            else:
                w_odds = l_odds = m_prob = None
                m_date = tdate_str
                odds_src = ""

            id_prefix = f"{tour.lower()}" if source_kind == "main" else f"{tour.lower()}_{source_kind}"
            rows_out.append(
                NormalizedMatch(
                    match_id=f"{id_prefix}_{tourney_id}_{match_num}_{row_idx}",
                    tour=tour,
                    match_tier=match_tier,
                    tourney_date=tdate_str,
                    match_date=m_date,
                    tourney_id=tourney_id,
                    tourney_name=tourney_name,
                    round=round_str,
                    round_order=round_order,
                    match_num=match_num,
                    surface=surface,
                    best_of=best_of,
                    winner=winner,
                    loser=loser,
                    score=score,
                    winner_games=w_games,
                    loser_games=l_games,
                    is_retirement=is_ret,
                    is_walkover=is_wo,
                    winner_odds=w_odds,
                    loser_odds=l_odds,
                    market_winner_prob=m_prob,
                    odds_source=odds_src,
                    **box,
                )
            )

    return rows_out, skipped_surface


def _load_recent_odds_feed_matches(
    odds_csv_path: Path,
    after_date: str,
) -> list[NormalizedMatch]:
    """Load recent ATP/WTA/Challenger/ITF matches strictly after the Sackmann archive cutoff.

    Keeps live Challenger/ITF/Tour ratings up to date through the latest settled
    matches in ``atp_wta_match_odds.csv`` without altering the 2018–2026 Sackmann
    benchmark period.
    """
    if not odds_csv_path.exists():
        return []

    recent: list[NormalizedMatch] = []
    with odds_csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_idx, row in enumerate(reader, start=1):
            raw_date = (row.get("date") or "")[:10]
            if len(raw_date) != 10 or raw_date <= after_date:
                continue

            tour = (row.get("genre") or "").strip().upper()
            if tour not in ("ATP", "WTA"):
                continue

            surface = normalize_surface(row.get("surface"))
            if surface not in VALID_SURFACES:
                continue

            p1 = (row.get("joueur1") or "").strip()
            p2 = (row.get("joueur2") or "").strip()
            v_id = (row.get("vainqueur_id") or "").strip()
            if not p1 or not p2 or not v_id:
                continue

            if v_id == (row.get("joueur1_id") or "").strip():
                winner, loser = p1, p2
                w_odds = _parse_float(row.get("cote1_cloture"))
                l_odds = _parse_float(row.get("cote2_cloture"))
            elif v_id == (row.get("joueur2_id") or "").strip():
                winner, loser = p2, p1
                w_odds = _parse_float(row.get("cote2_cloture"))
                l_odds = _parse_float(row.get("cote1_cloture"))
            else:
                continue

            score = (row.get("score") or "").strip()
            is_ret, is_wo = detect_retirement_and_walkover(score=score)
            w_games, l_games = parse_games_from_score(score=score, is_walkover=is_wo)
            tourney_name = (row.get("tournoi") or "").strip()
            match_tier = classify_odds_feed_tier(row.get("categorie"))
            best_of = _parse_best_of(None, tour=tour, tourney_name=tourney_name) if match_tier == "Tour" else 3
            m_prob = de_vig_odds(w_odds, l_odds)[0] if (w_odds and l_odds) else None

            try:
                round_code = int(row.get("tour") or 5)
            except ValueError:
                round_code = 5

            recent.append(
                NormalizedMatch(
                    match_id=f"recent_{tour.lower()}_{row.get('match_id') or row_idx}",
                    tour=tour,
                    match_tier=match_tier,
                    tourney_date=raw_date,
                    match_date=raw_date,
                    tourney_id=f"{raw_date[:4]}-vb-{row.get('tournoi_id') or row_idx}",
                    tourney_name=tourney_name,
                    round=f"R{round_code}",
                    round_order=round_code,
                    match_num=row_idx,
                    surface=surface,
                    best_of=best_of,
                    winner=winner,
                    loser=loser,
                    score=score,
                    winner_games=w_games,
                    loser_games=l_games,
                    is_retirement=is_ret,
                    is_walkover=is_wo,
                    winner_odds=w_odds,
                    loser_odds=l_odds,
                    market_winner_prob=m_prob,
                    odds_source="pinnacle_close" if m_prob is not None else "",
                )
            )
    return recent


def _load_github_fallback_dataset(
    session: requests.Session,
    raw_dir: Path,
    start_year: int,
    end_year: int,
    tiers: str = "tour",
    include_recent_supplement: bool = True,
    refresh: bool = False,
) -> list[NormalizedMatch]:
    """Download/cache Sackmann archive matches (Tour + optional Qual/Chall/ITF) and join Pinnacle odds."""
    sackmann_dir = raw_dir / "sackmann"
    odds_path = raw_dir / "odds" / "atp_wta_match_odds.csv"

    print("Downloading/loading Pinnacle historical odds cache (sumeetamin/tennis-history-data)...")
    odds_ok, odds_status = _download_file(session, PINNACLE_ODDS_URL, odds_path, refresh=refresh, timeout=60)
    if odds_ok:
        exact_idx, short_idx = _load_pinnacle_odds_index(odds_path, min_year=max(2021, start_year))
    else:
        print(f"  Warning: Could not download Pinnacle odds CSV (HTTP {odds_status}); proceeding without odds.")
        exact_idx, short_idx = {}, {}

    matches: list[NormalizedMatch] = []
    skipped_surface = 0
    max_sackmann_date = ""

    # 1. Main Tour ATP & WTA (always loaded)
    for tour in ("ATP", "WTA"):
        for year in range(start_year, end_year + 1):
            dest = sackmann_dir / f"{tour.lower()}_matches_{year}.csv"
            url = SACKMANN_ARCHIVE_URL.format(tour=tour.lower(), year=year)
            ok, status = _download_file(session, url, dest, refresh=refresh, timeout=30)
            if not ok:
                if tour == "ATP":
                    tml_dest = raw_dir / "tml" / f"{year}.csv"
                    tml_ok, _ = _download_file(
                        session, TML_ATP_URL.format(year=year), tml_dest, refresh=refresh, timeout=30
                    )
                    if tml_ok:
                        dest = tml_dest
                    else:
                        print(f"  Skipping {tour} main {year} (HTTP {status}).")
                        continue
                else:
                    print(f"  Skipping {tour} main {year} (HTTP {status}).")
                    continue

            parsed, sk = _parse_sackmann_csv(dest, tour, year, "main", exact_idx, short_idx)
            matches.extend(parsed)
            skipped_surface += sk

    # 2. Optional Lower Tiers: ATP Qualifying/Challenger, ATP Futures/ITF, WTA Qualifying/Challenger/ITF
    if tiers == "all":
        lower_jobs: list[tuple[str, str, str, str]] = [
            ("ATP", "qual_chall", SACKMANN_ATP_QUAL_CHALL_URL, "atp_matches_qual_chall_{year}.csv"),
            ("ATP", "futures", SACKMANN_ATP_FUTURES_URL, "atp_matches_futures_{year}.csv"),
            ("WTA", "qual_itf", SACKMANN_WTA_QUAL_ITF_URL, "wta_matches_qual_itf_{year}.csv"),
        ]
        for tour, source_kind, url_tpl, fname_tpl in lower_jobs:
            for year in range(start_year, end_year + 1):
                dest = sackmann_dir / fname_tpl.format(year=year)
                url = url_tpl.format(year=year)
                ok, status = _download_file(session, url, dest, refresh=refresh, timeout=45)
                if not ok:
                    print(f"  Skipping {tour} {source_kind} {year} (HTTP {status}).")
                    continue
                parsed, sk = _parse_sackmann_csv(dest, tour, year, source_kind, exact_idx, short_idx)
                matches.extend(parsed)
                skipped_surface += sk

        # Optional TML 2026 ongoing supplement (deduplicated below)
        tml_ongoing = raw_dir / "tml" / "ongoing_tourneys.csv"
        tml_ok, _ = _download_file(session, TML_ONGOING_URL, tml_ongoing, refresh=refresh, timeout=20)
        if tml_ok:
            parsed, sk = _parse_sackmann_csv(tml_ongoing, "ATP", end_year, "tml_ongoing", exact_idx, short_idx)
            matches.extend(parsed)
            skipped_surface += sk

        if matches:
            max_sackmann_date = max(m.tourney_date for m in matches)

        # Supplement strictly post-Sackmann matches (e.g., June–Dec 2026) for fresh live Kalshi ratings
        if include_recent_supplement and odds_ok and max_sackmann_date:
            recent_matches = _load_recent_odds_feed_matches(odds_path, after_date=max_sackmann_date)
            if recent_matches:
                print(
                    f"  Appended {len(recent_matches):,} recent post-{max_sackmann_date} "
                    "Tour/Challenger/ITF matches for live rating freshness."
                )
                matches.extend(recent_matches)

    if tiers == "all":
        matches, dupes_removed = deduplicate_matches(matches)
        if dupes_removed:
            print(f"  Deduplicated {dupes_removed:,} overlapping cross-source matches.")
    else:
        matches.sort(key=lambda m: (m.tourney_date, m.tourney_id, m.round_order, m.match_num))

    if skipped_surface:
        print(f"  Excluded {skipped_surface:,} matches with missing/non-standard surface.")
    return matches


def save_normalized_matches(matches: list[NormalizedMatch], output_path: Path = DEFAULT_PROCESSED_PATH) -> Path:
    """Write normalized matches to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=NORMALIZED_COLUMNS)
        writer.writeheader()
        for match in matches:
            writer.writerow(match.to_csv_row())
    return output_path


def load_normalized_matches(csv_path: Path = DEFAULT_PROCESSED_PATH) -> list[NormalizedMatch]:
    """Read previously normalized matches from CSV (fast indexed reader, M2-compatible)."""
    matches: list[NormalizedMatch] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        headers = next(reader, None)
        if not headers:
            return matches
        idx = {name: i for i, name in enumerate(headers)}

        i_id = idx["match_id"]
        i_tour = idx["tour"]
        i_tier = idx.get("match_tier")
        i_td = idx["tourney_date"]
        i_md = idx["match_date"]
        i_tid = idx["tourney_id"]
        i_tname = idx["tourney_name"]
        i_rd = idx["round"]
        i_rdo = idx["round_order"]
        i_mnum = idx["match_num"]
        i_surf = idx["surface"]
        i_bo = idx["best_of"]
        i_w = idx["winner"]
        i_l = idx["loser"]
        i_sc = idx["score"]
        i_wg = idx.get("winner_games")
        i_lg = idx.get("loser_games")
        i_ret = idx["is_retirement"]
        i_wo = idx["is_walkover"]
        i_wod = idx.get("winner_odds")
        i_lod = idx.get("loser_odds")
        i_mp = idx.get("market_winner_prob")
        i_osrc = idx.get("odds_source")
        i_wsv = idx.get("w_svpt")
        i_w1 = idx.get("w_1st_won")
        i_w2 = idx.get("w_2nd_won")
        i_wsg = idx.get("w_sv_gms")
        i_wbps = idx.get("w_bp_saved")
        i_wbpf = idx.get("w_bp_faced")
        i_lsv = idx.get("l_svpt")
        i_l1 = idx.get("l_1st_won")
        i_l2 = idx.get("l_2nd_won")
        i_lsg = idx.get("l_sv_gms")
        i_lbps = idx.get("l_bp_saved")
        i_lbpf = idx.get("l_bp_faced")

        for row in reader:
            matches.append(
                NormalizedMatch(
                    match_id=row[i_id],
                    tour=row[i_tour],
                    match_tier=(row[i_tier] or "Tour") if i_tier is not None else "Tour",
                    tourney_date=row[i_td],
                    match_date=row[i_md],
                    tourney_id=row[i_tid],
                    tourney_name=row[i_tname],
                    round=row[i_rd],
                    round_order=int(row[i_rdo]),
                    match_num=int(row[i_mnum]),
                    surface=row[i_surf],
                    best_of=int(row[i_bo]),
                    winner=row[i_w],
                    loser=row[i_l],
                    score=row[i_sc],
                    winner_games=int(row[i_wg]) if (i_wg is not None and row[i_wg]) else None,
                    loser_games=int(row[i_lg]) if (i_lg is not None and row[i_lg]) else None,
                    is_retirement=row[i_ret] == "true",
                    is_walkover=row[i_wo] == "true",
                    winner_odds=float(row[i_wod]) if (i_wod is not None and row[i_wod]) else None,
                    loser_odds=float(row[i_lod]) if (i_lod is not None and row[i_lod]) else None,
                    market_winner_prob=float(row[i_mp]) if (i_mp is not None and row[i_mp]) else None,
                    odds_source=row[i_osrc] if i_osrc is not None else "",
                    w_svpt=int(row[i_wsv]) if (i_wsv is not None and row[i_wsv]) else None,
                    w_1st_won=int(row[i_w1]) if (i_w1 is not None and row[i_w1]) else None,
                    w_2nd_won=int(row[i_w2]) if (i_w2 is not None and row[i_w2]) else None,
                    w_sv_gms=int(row[i_wsg]) if (i_wsg is not None and row[i_wsg]) else None,
                    w_bp_saved=int(row[i_wbps]) if (i_wbps is not None and row[i_wbps]) else None,
                    w_bp_faced=int(row[i_wbpf]) if (i_wbpf is not None and row[i_wbpf]) else None,
                    l_svpt=int(row[i_lsv]) if (i_lsv is not None and row[i_lsv]) else None,
                    l_1st_won=int(row[i_l1]) if (i_l1 is not None and row[i_l1]) else None,
                    l_2nd_won=int(row[i_l2]) if (i_l2 is not None and row[i_l2]) else None,
                    l_sv_gms=int(row[i_lsg]) if (i_lsg is not None and row[i_lsg]) else None,
                    l_bp_saved=int(row[i_lbps]) if (i_lbps is not None and row[i_lbps]) else None,
                    l_bp_faced=int(row[i_lbpf]) if (i_lbpf is not None and row[i_lbpf]) else None,
                )
            )
    return matches


def build_dataset(
    start_year: int = 2018,
    end_year: int = 2026,
    source: str = "auto",
    tiers: str = "tour",
    include_recent_supplement: bool = True,
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path | None = None,
    refresh: bool = False,
) -> tuple[list[NormalizedMatch], str]:
    """Download/cache historical ATP & WTA data and write the normalized CSV."""
    if output_path is None:
        output_path = DEFAULT_FULL_PROCESSED_PATH if tiers == "all" else DEFAULT_PROCESSED_PATH

    session = build_http_session()
    used_source = ""

    if source in ("auto", "tennis-data") and tiers == "tour":
        td_files = _try_download_tennis_data(
            session=session,
            raw_dir=raw_dir,
            start_year=start_year,
            end_year=end_year,
            refresh=refresh,
        )
        if td_files:
            matches = _parse_tennis_data_xlsx(td_files)
            used_source = "tennis-data.co.uk"
        elif source == "tennis-data":
            raise RuntimeError(
                "Could not fetch tennis-data.co.uk (likely HTTP 403 Cloudflare protection on this IP). "
                "Place downloaded .xlsx files in data/raw/tennis_data/ or run with --source auto."
            )
        else:
            print(
                "Note: tennis-data.co.uk returned HTTP 403 from this IP (Cloudflare). "
                "Falling back to open GitHub archives (Aneeshers/tennis-sackmann-archive + "
                "sumeetamin/tennis-history-data Pinnacle closing odds)."
            )
            matches = _load_github_fallback_dataset(
                session=session,
                raw_dir=raw_dir,
                start_year=start_year,
                end_year=end_year,
                tiers=tiers,
                include_recent_supplement=include_recent_supplement,
                refresh=refresh,
            )
            used_source = "github_archive_plus_pinnacle_odds"
    elif source in ("auto", "github"):
        matches = _load_github_fallback_dataset(
            session=session,
            raw_dir=raw_dir,
            start_year=start_year,
            end_year=end_year,
            tiers=tiers,
            include_recent_supplement=include_recent_supplement,
            refresh=refresh,
        )
        used_source = f"github_archive_{tiers}_plus_pinnacle_odds"
    else:
        raise ValueError(f"Unknown source {source!r}; expected 'auto', 'tennis-data', or 'github'.")

    save_normalized_matches(matches, output_path=output_path)
    return matches, used_source


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, cache, and normalize historical ATP & WTA match data."
    )
    parser.add_argument("--start-year", type=int, default=2018, help="First season to load (default: 2018).")
    parser.add_argument("--end-year", type=int, default=2026, help="Last season to load (default: 2026).")
    parser.add_argument(
        "--source",
        choices=("auto", "tennis-data", "github"),
        default="auto",
        help="Data source mode (default: auto).",
    )
    parser.add_argument(
        "--tiers",
        choices=("tour", "all"),
        default="all",
        help="Match tiers to load: 'tour' (main-draw only) or 'all' (Tour + Qual + Challenger + ITF, default).",
    )
    parser.add_argument(
        "--no-recent-supplement",
        action="store_true",
        help="Disable appending post-archive 2026 Challenger/ITF/Tour matches from the odds feed.",
    )
    parser.add_argument("--refresh", action="store_true", help="Re-download files even if cached in data/raw/.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_path = DEFAULT_FULL_PROCESSED_PATH if args.tiers == "all" else DEFAULT_PROCESSED_PATH
    matches, used_source = build_dataset(
        start_year=args.start_year,
        end_year=args.end_year,
        source=args.source,
        tiers=args.tiers,
        include_recent_supplement=not args.no_recent_supplement,
        output_path=out_path,
        refresh=args.refresh,
    )
    with_odds = sum(1 for m in matches if m.market_winner_prob is not None)
    with_box = sum(1 for m in matches if m.w_svpt is not None and m.l_svpt is not None)
    with_hold = sum(1 for m in matches if m.w_sv_gms is not None and m.l_sv_gms is not None)
    with_games = sum(1 for m in matches if m.winner_games is not None and m.loser_games is not None)
    tier_counts: dict[str, int] = defaultdict(int)
    for m in matches:
        tier_counts[m.match_tier] += 1

    print(f"\nData source used: {used_source}")
    print(f"Saved {len(matches):,} normalized matches to {out_path}")
    print(f"  Tiers: {dict(sorted(tier_counts.items()))}")
    print(f"  Date range: {matches[0].tourney_date} to {matches[-1].match_date}")
    print(
        f"  Coverage -> Games: {with_games:,} ({with_games / max(len(matches), 1):.1%}) | "
        f"Serve pts: {with_box:,} ({with_box / max(len(matches), 1):.1%}) | "
        f"Hold gms: {with_hold:,} ({with_hold / max(len(matches), 1):.1%}) | "
        f"Pinnacle odds: {with_odds:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
