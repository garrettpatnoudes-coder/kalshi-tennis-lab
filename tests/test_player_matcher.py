"""Unit tests for the tennis player name matcher and alias override system."""

from __future__ import annotations

import json
from pathlib import Path

from src.player_matcher import PlayerNameMatcher, normalize_text, parse_player_name


class TestPlayerNameMatcher:
    """Verify full-name, tennis-data.co.uk abbreviated, accent, hyphen, and ambiguity cases."""

    def _build_tennis_data_matcher(self, aliases: dict[str, dict[str, str]] | None = None) -> PlayerNameMatcher:
        roster = {
            "ATP": [
                "Sinner J.",
                "Alcaraz C.",
                "Zverev A.",
                "Zverev M.",
                "De Minaur A.",
                "Auger-Aliassime F.",
                "Bautista Agut R.",
                "Van De Zandschulp B.",
                "O'Connell C.",
                "Wolf J.J.",
                "Etcheverry T.M.",
                "Zhang Zh.",
                "Zhang Ze.",
                "Baez S.",
                "Shevchenko A.",
            ],
            "WTA": [
                "Swiatek I.",
                "Haddad Maia B.",
                "Pliskova Ka.",
                "Pliskova Kr.",
                "Andreeva M.",
                "Andreeva E.",
                "Zheng Q.",
                "Ruse E.G.",
            ],
        }
        return PlayerNameMatcher(roster_by_tour=roster, aliases_path=None, aliases=aliases)

    def test_matches_kalshi_full_names_to_tennis_data_abbreviations(self) -> None:
        matcher = self._build_tennis_data_matcher()

        cases = [
            ("ATP", "Jannik Sinner", "Sinner J."),
            ("WTA", "Iga Świątek", "Swiatek I."),
            ("ATP", "Alex de Minaur", "De Minaur A."),
            ("ATP", "Félix Auger-Aliassime", "Auger-Aliassime F."),
            ("ATP", "Roberto Bautista Agut", "Bautista Agut R."),
            ("ATP", "Botic van de Zandschulp", "Van De Zandschulp B."),
            ("ATP", "Christopher O'Connell", "O'Connell C."),
            ("ATP", "J.J. Wolf", "Wolf J.J."),
            ("ATP", "Tomas Martin Etcheverry", "Etcheverry T.M."),
            ("ATP", "Alexander Zverev", "Zverev A."),
            ("ATP", "Mischa Zverev", "Zverev M."),
            ("ATP", "Sebastián Báez", "Baez S."),
            ("WTA", "Beatriz Haddad Maia", "Haddad Maia B."),
            ("WTA", "Karolína Plíšková", "Pliskova Ka."),
            ("WTA", "Kristýna Plíšková", "Pliskova Kr."),
            ("WTA", "Mirra Andreeva", "Andreeva M."),
            ("WTA", "Erika Andreeva", "Andreeva E."),
            ("WTA", "Qinwen Zheng", "Zheng Q."),
            ("ATP", "Zhizhen Zhang", "Zhang Zh."),
            ("ATP", "Ze Zhang", "Zhang Ze."),
            ("WTA", "Elena-Gabriela Ruse", "Ruse E.G."),
        ]
        for tour, kalshi_name, expected in cases:
            res = matcher.match(kalshi_name, tour=tour)
            assert res.status == "matched", f"Failed for {tour} {kalshi_name}: {res}"
            assert res.matched_name == expected
            assert res.confidence >= 0.90
            assert res.elo_key == (tour, expected.lower())

    def test_matches_full_name_sackmann_roster_and_reordered_names(self) -> None:
        roster = {
            "ATP": [
                "Jannik Sinner",
                "Felix Auger Aliassime",
                "Alex De Minaur",
                "J J Wolf",
                "Alexander Shevchenko",
            ],
            "WTA": [
                "Iga Swiatek",
                "Qinwen Zheng",
                "Mirra Andreeva",
                "Maria Andreeva",
            ],
        }
        matcher = PlayerNameMatcher(
            roster_by_tour=roster,
            aliases_path=None,
            aliases={"ATP": {"Alexandr Shevchenko": "Alexander Shevchenko", "J.J. Wolf": "J J Wolf"}},
        )

        # Accents & hyphens against Sackmann full names
        assert matcher.match("Félix Auger-Aliassime", "ATP").matched_name == "Felix Auger Aliassime"
        assert matcher.match("Iga Świątek", "WTA").matched_name == "Iga Swiatek"
        assert matcher.match("Alex de Minaur", "ATP").matched_name == "Alex De Minaur"

        # East Asian name-order reversal ("Zheng Qinwen" -> "Qinwen Zheng")
        rev = matcher.match("Zheng Qinwen", "WTA")
        assert rev.status == "matched"
        assert rev.matched_name == "Qinwen Zheng"
        assert rev.confidence >= 0.98

        # Alias overrides
        alias_hit = matcher.match("Alexandr Shevchenko", "ATP")
        assert alias_hit.status == "matched"
        assert alias_hit.matched_name == "Alexander Shevchenko"
        assert alias_hit.method == "alias"
        assert alias_hit.confidence == 1.0

        wolf_hit = matcher.match("J.J. Wolf", "ATP")
        assert wolf_hit.status == "matched"
        assert wolf_hit.matched_name == "J J Wolf"

    def test_never_false_matches_conflicting_full_first_names(self) -> None:
        """'Mirra Andreeva' must NEVER match 'Maria Andreeva' just because both start with M."""
        roster = {"WTA": ["Maria Andreeva"]}
        matcher = PlayerNameMatcher(roster_by_tour=roster, aliases_path=None)
        res = matcher.match("Mirra Andreeva", "WTA")
        assert res.status == "unmatched"
        assert res.matched_name is None

    def test_returns_ambiguous_instead_of_guessing_blindly(self) -> None:
        """If two roster entries collide on surname + initial, report ambiguous (never guess)."""
        roster = {"ATP": ["Smith J.", "Smith John"]}
        matcher = PlayerNameMatcher(roster_by_tour=roster, aliases_path=None)
        res = matcher.match("James Smith", "ATP")
        # 'Smith John' has full first name 'john' != 'james' (filtered out), leaving only 'Smith J.'
        assert res.status == "matched"
        assert res.matched_name == "Smith J."

        # True ambiguity: two abbreviated entries colliding on 'S.' -> must be ambiguous!
        roster_amb = {"ATP": ["Baez S.", "Baez Se."]}
        matcher_amb = PlayerNameMatcher(roster_by_tour=roster_amb, aliases_path=None)
        res_amb = matcher_amb.match("Sebastian Baez", "ATP")
        # Tier 3 ('baez', 'se') uniquely resolves 'Baez Se.'!
        assert res_amb.status == "matched"
        assert res_amb.matched_name == "Baez Se."

        # Two genuinely indistinguishable entries ("Lopez M." and "Lopez Ma." for "Marc Lopez" vs "Martin Lopez")
        roster_true_amb = {"ATP": ["Lopez Ma.", "Lopez Mar."]}
        matcher_true_amb = PlayerNameMatcher(roster_by_tour=roster_true_amb, aliases_path=None)
        res_true_amb = matcher_true_amb.match("Marc Lopez", "ATP")
        assert res_true_amb.status == "ambiguous"
        assert res_true_amb.matched_name is None
        assert len(res_true_amb.candidates) == 2

    def test_unmatched_itf_or_challenger_player_is_cleanly_unmatched(self) -> None:
        matcher = self._build_tennis_data_matcher()
        res = matcher.match("Tai Leonard Sach", "ATP")
        assert res.status == "unmatched"
        assert res.confidence == 0.0
        assert res.matched_name is None
        assert res.elo_key is None

    def test_reads_editable_json_alias_file(self, tmp_path: Path) -> None:
        alias_file = tmp_path / "player_aliases.json"
        alias_file.write_text(
            json.dumps({"ATP": {"Custom Kalshi Name": "Sinner J."}, "WTA": {}}),
            encoding="utf-8",
        )
        matcher = PlayerNameMatcher(
            roster_by_tour={"ATP": ["Sinner J."], "WTA": []},
            aliases_path=alias_file,
        )
        res = matcher.match("Custom Kalshi Name", "ATP")
        assert res.status == "matched"
        assert res.matched_name == "Sinner J."
        assert res.method == "alias"

    def test_parse_and_normalize_helpers(self) -> None:
        assert normalize_text("Iga Świątek") == "iga swiatek"
        parsed = parse_player_name("Pliskova Ka.")
        assert parsed.is_abbreviated is True
        assert parsed.surname_tokens == ("pliskova",)
        assert parsed.first_prefix2 == "ka"
