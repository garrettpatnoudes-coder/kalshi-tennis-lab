"""Download, cache, and normalize historical ATP & WTA tennis match data.

Data source strategy (strictly read-only public research data):
1. Primary: ``http://www.tennis-data.co.uk`` annual ATP & WTA ``.xlsx`` files
   (supports local cached files under ``data/raw/tennis_data/`` or direct
   download when reachable).
2. Automatic fallback when ``tennis-data.co.uk`` blocks cloud datacenter IPs
   (HTTP 403) or is unavailable:
   - Historical ATP & WTA main-draw matches (2018–present) from
     ``Aneeshers/tennis-sackmann-archive`` (with optional ATP supplement from
     ``Tennismylife/TML-Database``).
   - Historical Pinnacle closing bookmaker odds (ATP & WTA) from
     ``sumeetamin/tennis-history-data`` joined strictly by tour, players, and
     tournament date window.

Every normalized dataset written to ``data/processed/matches_normalized.csv``
is sorted strictly chronologically so later rounds never precede earlier rounds.

Usage:
    python3 -m src.data_loader
    python3 -m src.data_loader --start-year 2018 --end-year 2026 --source auto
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

TENNIS_DATA_ATP_URL = "http://www.tennis-data.co.uk/{year}/{year}.xlsx"
TENNIS_DATA_WTA_URL = "http://www.tennis-data.co.uk/{year}w/{year}.xlsx"

SACKMANN_ARCHIVE_URL = (
    "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/"
    "{tour}/{tour}_matches_{year}.csv"
)
TML_ATP_URL = (
    "https://raw.githubusercontent.com/Tennismylife/TML-Database/master/{year}.csv"
)
PINNACLE_ODDS_URL = (
    "https://raw.githubusercontent.com/sumeetamin/tennis-history-data/main/"
    "data/odds/atp_wta_match_odds.csv"
)

VALID_SURFACES = {"Hard", "Clay", "Grass"}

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
    # Sackmann / TML round codes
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
    "is_retirement",
    "is_walkover",
    "winner_odds",
    "loser_odds",
    "market_winner_prob",
    "odds_source",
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

    def to_csv_row(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "tour": self.tour,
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
            "is_retirement": "true" if self.is_retirement else "false",
            "is_walkover": "true" if self.is_walkover else "false",
            "winner_odds": f"{self.winner_odds:.4f}" if self.winner_odds is not None else "",
            "loser_odds": f"{self.loser_odds:.4f}" if self.loser_odds is not None else "",
            "market_winner_prob": (
                f"{self.market_winner_prob:.6f}" if self.market_winner_prob is not None else ""
            ),
            "odds_source": self.odds_source,
        }


def build_http_session() -> requests.Session:
    """Create a read-only requests session with safe retries for GET downloads."""
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "kalshi-tennis-lab/0.2 (personal research data loader)",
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
    """Convert two decimal bookmaker odds into vig-free implied probabilities.

    Uses proportional (multiplicative) normalization:
        p_a = (1 / odds_a) / (1 / odds_a + 1 / odds_b)
        p_b = (1 / odds_b) / (1 / odds_a + 1 / odds_b)

    Args:
        odds_a: Decimal odds for player A (must be > 1.0).
        odds_b: Decimal odds for player B (must be > 1.0).

    Returns:
        Tuple ``(prob_a, prob_b)`` summing to 1.0.
    """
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
    """Identify whether a match ended by retirement/default or pre-start walkover.

    Returns:
        ``(is_retirement, is_walkover)``. If a match is a walkover (no ball
        played), ``is_retirement`` is always ``False``.
    """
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
    """Download a remote file to ``dest`` unless already cached.

    Returns ``(ok, status_code)`` without attempting to bypass HTTP 403 blocks.
    """
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        return True, 200
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = session.get(url, timeout=timeout)
    if resp.status_code != 200:
        return False, resp.status_code
    dest.write_bytes(resp.content)
    return True, 200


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
                # Blocked by Cloudflare / WAF; do not hammer or bypass.
                return []

    return found


def _parse_tennis_data_xlsx(
    files: list[tuple[str, int, Path]],
) -> list[NormalizedMatch]:
    """Parse tennis-data.co.uk Excel workbooks into NormalizedMatch records."""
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

            # Prefer Pinnacle closing odds, then Bet365, then market average.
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
                    score=comment,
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
) -> tuple[dict[tuple[str, tuple[str, str]], list[dict[str, Any]]], dict[tuple[str, tuple[str, str]], list[dict[str, Any]]]]:
    """Index Pinnacle closing odds by exact normalized player pair and short fallback key."""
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
    """Match a Sackmann main-draw row to its Pinnacle closing odds within the tournament window."""
    w_norm = normalize_player_name(winner)
    l_norm = normalize_player_name(loser)

    # 1. Exact normalized full-name match within [-2, +16] days of tourney start
    exact_hits = [
        cand
        for cand in exact_index.get((tour, tuple(sorted((w_norm, l_norm)))), [])
        if -2 <= (cand["date"] - tourney_date_obj).days <= 16 and cand["winner_norm"] == w_norm
    ]
    if len(exact_hits) == 1:
        return exact_hits[0]
    if len(exact_hits) > 1:
        return min(exact_hits, key=lambda c: abs((c["date"] - tourney_date_obj).days))

    # 2. Unambiguous fallback by (last_name, first_initial) for hyphen/middle-name differences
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


def _load_github_fallback_dataset(
    session: requests.Session,
    raw_dir: Path,
    start_year: int,
    end_year: int,
    refresh: bool = False,
) -> list[NormalizedMatch]:
    """Download/cache Sackmann archive ATP+WTA matches and join Pinnacle closing odds."""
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

    for tour in ("ATP", "WTA"):
        for year in range(start_year, end_year + 1):
            dest = sackmann_dir / f"{tour.lower()}_matches_{year}.csv"
            url = SACKMANN_ARCHIVE_URL.format(tour=tour.lower(), year=year)
            ok, status = _download_file(session, url, dest, refresh=refresh, timeout=30)
            if not ok:
                # Optional fallback to Tennismylife/TML-Database for ATP seasons
                if tour == "ATP":
                    tml_dest = raw_dir / "tml" / f"{year}.csv"
                    tml_ok, _ = _download_file(
                        session, TML_ATP_URL.format(year=year), tml_dest, refresh=refresh, timeout=30
                    )
                    if tml_ok:
                        dest = tml_dest
                    else:
                        print(f"  Skipping {tour} {year} (HTTP {status}).")
                        continue
                else:
                    print(f"  Skipping {tour} {year} (HTTP {status}).")
                    continue

            with dest.open("r", encoding="utf-8", newline="") as handle:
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

                    tourney_id = (row.get("tourney_id") or f"{year}-unknown").strip()
                    tourney_name = (row.get("tourney_name") or "").strip()
                    score = (row.get("score") or "").strip()
                    is_ret, is_wo = detect_retirement_and_walkover(score=score)
                    best_of = _parse_best_of(row.get("best_of"), tour=tour, tourney_name=tourney_name)

                    odds_hit = _match_pinnacle_odds(
                        tour=tour,
                        winner=winner,
                        loser=loser,
                        tourney_date_obj=tdate_obj,
                        exact_index=exact_idx,
                        short_index=short_idx,
                    )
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

                    matches.append(
                        NormalizedMatch(
                            match_id=f"{tour.lower()}_{tourney_id}_{match_num}_{row_idx}",
                            tour=tour,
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
                            is_retirement=is_ret,
                            is_walkover=is_wo,
                            winner_odds=w_odds,
                            loser_odds=l_odds,
                            market_winner_prob=m_prob,
                            odds_source=odds_src,
                        )
                    )

    # Strict chronological sort: tournament week -> tournament -> round -> match_num.
    # Sorting by (tourney_date, tourney_id, round_order, match_num) prevents an
    # unmatched later-round match (using tourney_date Monday) from ever sorting
    # ahead of an earlier-round match that received a mid-week exact match_date.
    matches.sort(key=lambda m: (m.tourney_date, m.tourney_id, m.round_order, m.match_num))
    if skipped_surface:
        print(f"  Excluded {skipped_surface} matches with missing/non-standard surface.")
    return matches


def save_normalized_matches(matches: list[NormalizedMatch], output_path: Path = DEFAULT_PROCESSED_PATH) -> Path:
    """Write normalized matches to ``data/processed/matches_normalized.csv``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=NORMALIZED_COLUMNS)
        writer.writeheader()
        for match in matches:
            writer.writerow(match.to_csv_row())
    return output_path


def load_normalized_matches(csv_path: Path = DEFAULT_PROCESSED_PATH) -> list[NormalizedMatch]:
    """Read previously normalized matches from ``data/processed/matches_normalized.csv``."""
    matches: list[NormalizedMatch] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            matches.append(
                NormalizedMatch(
                    match_id=row["match_id"],
                    tour=row["tour"],
                    tourney_date=row["tourney_date"],
                    match_date=row["match_date"],
                    tourney_id=row["tourney_id"],
                    tourney_name=row["tourney_name"],
                    round=row["round"],
                    round_order=int(row["round_order"]),
                    match_num=int(row["match_num"]),
                    surface=row["surface"],
                    best_of=int(row["best_of"]),
                    winner=row["winner"],
                    loser=row["loser"],
                    score=row["score"],
                    is_retirement=row["is_retirement"].lower() == "true",
                    is_walkover=row["is_walkover"].lower() == "true",
                    winner_odds=float(row["winner_odds"]) if row["winner_odds"] else None,
                    loser_odds=float(row["loser_odds"]) if row["loser_odds"] else None,
                    market_winner_prob=(
                        float(row["market_winner_prob"]) if row["market_winner_prob"] else None
                    ),
                    odds_source=row["odds_source"],
                )
            )
    return matches


def build_dataset(
    start_year: int = 2018,
    end_year: int = 2026,
    source: str = "auto",
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path = DEFAULT_PROCESSED_PATH,
    refresh: bool = False,
) -> tuple[list[NormalizedMatch], str]:
    """Download/cache historical ATP & WTA data and write the normalized CSV."""
    session = build_http_session()
    used_source = ""

    if source in ("auto", "tennis-data"):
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
                refresh=refresh,
            )
            used_source = "github_archive_plus_pinnacle_odds"
    elif source == "github":
        matches = _load_github_fallback_dataset(
            session=session,
            raw_dir=raw_dir,
            start_year=start_year,
            end_year=end_year,
            refresh=refresh,
        )
        used_source = "github_archive_plus_pinnacle_odds"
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
        help="Data source mode (default: auto = try tennis-data.co.uk then open GitHub fallback).",
    )
    parser.add_argument("--refresh", action="store_true", help="Re-download files even if cached in data/raw/.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    matches, used_source = build_dataset(
        start_year=args.start_year,
        end_year=args.end_year,
        source=args.source,
        refresh=args.refresh,
    )
    with_odds = sum(1 for m in matches if m.market_winner_prob is not None)
    atp_n = sum(1 for m in matches if m.tour == "ATP")
    wta_n = sum(1 for m in matches if m.tour == "WTA")
    rets = sum(1 for m in matches if m.is_retirement)
    wos = sum(1 for m in matches if m.is_walkover)
    print(f"\nData source used: {used_source}")
    print(f"Saved {len(matches):,} normalized matches to {DEFAULT_PROCESSED_PATH}")
    print(f"  Tours: ATP={atp_n:,}, WTA={wta_n:,}")
    print(f"  Date range: {matches[0].tourney_date} to {matches[-1].match_date}")
    print(f"  With de-vigged bookmaker odds: {with_odds:,} ({with_odds / max(len(matches), 1):.1%})")
    print(f"  Retirements: {rets:,} | Walkovers: {wos:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
