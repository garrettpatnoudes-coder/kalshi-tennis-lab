"""End-to-end offline tests for persistent SQLite ledger sync via a dedicated git branch."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import subprocess

import pytest

from src.ledger_sync import pull_ledger, push_ledger


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo_with_bare_origin(tmp_path: Path) -> tuple[Path, Path]:
    bare = tmp_path / "origin.git"
    bare.mkdir()
    _git(["init", "--bare", "-b", "main"], cwd=bare)

    repo = tmp_path / "work"
    repo.mkdir()
    _git(["init", "-b", "main"], cwd=repo)
    _git(["config", "user.name", "Test User"], cwd=repo)
    _git(["config", "user.email", "test@example.com"], cwd=repo)
    (repo / ".gitignore").write_text("ledger/*.db\n", encoding="utf-8")
    (repo / "README.md").write_text("# Main Code Repo\n", encoding="utf-8")
    _git(["add", ".gitignore", "README.md"], cwd=repo)
    _git(["commit", "-m", "Initial main commit"], cwd=repo)
    _git(["remote", "add", "origin", str(bare)], cwd=repo)
    _git(["push", "-u", "origin", "main"], cwd=repo)
    return repo, bare


def test_ledger_sync_refuses_protected_branches(tmp_path: Path) -> None:
    repo, _ = _init_repo_with_bare_origin(tmp_path)
    for bad in ("main", "master", "", "   "):
        with pytest.raises(ValueError, match="protected branch"):
            push_ledger(repo_root=repo, branch=bad)
        with pytest.raises(ValueError, match="protected branch"):
            pull_ledger(repo_root=repo, branch=bad)


def test_ledger_sync_pull_when_branch_missing_is_clean_noop(tmp_path: Path) -> None:
    repo, _ = _init_repo_with_bare_origin(tmp_path)
    res = pull_ledger(repo_root=repo, branch="ledger-data")
    assert res["remote_exists"] is False
    assert res["restored"] == []
    assert _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo) == "main"


def test_ledger_sync_full_round_trip_preserves_sqlite_and_leaves_main_untouched(tmp_path: Path) -> None:
    repo_a, bare = _init_repo_with_bare_origin(tmp_path)
    main_head_before = _git(["rev-parse", "HEAD"], cwd=repo_a)

    # Create a real gitignored SQLite ledger + live scoreboard in container A
    db_a = repo_a / "ledger" / "paper_trades.db"
    db_a.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_a))
    conn.execute("CREATE TABLE market_snapshots (id INTEGER PRIMARY KEY, ticker TEXT, price REAL)")
    conn.execute("INSERT INTO market_snapshots (ticker, price) VALUES ('KXATPMATCH-TEST-1', 0.62)")
    conn.commit()
    conn.close()

    sb_a = repo_a / "reports" / "live_scoreboard.md"
    sb_a.parent.mkdir(parents=True, exist_ok=True)
    sb_a.write_text("# Live Scoreboard\nSettled: 1\n", encoding="utf-8")

    # 1. Push ledger ONLY to ledger-data branch
    push_res = push_ledger(repo_root=repo_a, branch="ledger-data")
    assert push_res["pushed"] is True
    assert set(push_res["files"]) == {"ledger/paper_trades.db", "reports/live_scoreboard.md"}

    # Confirm code branch `main` was NEVER switched or modified
    assert _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_a) == "main"
    assert _git(["rev-parse", "HEAD"], cwd=repo_a) == main_head_before
    assert _git(["rev-parse", "refs/heads/main"], cwd=bare) == main_head_before

    # Confirm pushing again with identical files is a clean no-op
    push_again = push_ledger(repo_root=repo_a, branch="ledger-data")
    assert push_again["pushed"] is False

    # 2. Simulate a brand-new cloud /schedule container cloning `main`
    repo_b = tmp_path / "fresh_container"
    _git(["clone", str(bare), str(repo_b)], cwd=tmp_path)
    assert not (repo_b / "ledger" / "paper_trades.db").exists()

    # Pull from ledger-data into fresh container B
    pull_res = pull_ledger(repo_root=repo_b, branch="ledger-data")
    assert pull_res["remote_exists"] is True
    assert set(pull_res["restored"]) == {"ledger/paper_trades.db", "reports/live_scoreboard.md"}
    assert _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_b) == "main"

    # Verify restored SQLite database integrity and exact rows + scoreboard content
    conn_b = sqlite3.connect(str(repo_b / "ledger" / "paper_trades.db"))
    rows = conn_b.execute("SELECT ticker, price FROM market_snapshots").fetchall()
    conn_b.close()
    assert rows == [("KXATPMATCH-TEST-1", 0.62)]
    assert (repo_b / "reports" / "live_scoreboard.md").read_text(encoding="utf-8") == "# Live Scoreboard\nSettled: 1\n"

    # 3. Append a second row in container B, push back to ledger-data, and pull back into container A!
    conn_b2 = sqlite3.connect(str(repo_b / "ledger" / "paper_trades.db"))
    conn_b2.execute("INSERT INTO market_snapshots (ticker, price) VALUES ('KXWTAMATCH-TEST-2', 0.48)")
    conn_b2.commit()
    conn_b2.close()

    push_b = push_ledger(repo_root=repo_b, branch="ledger-data")
    assert push_b["pushed"] is True

    pull_a2 = pull_ledger(repo_root=repo_a, branch="ledger-data")
    assert pull_a2["remote_exists"] is True
    conn_a2 = sqlite3.connect(str(db_a))
    rows_a2 = conn_a2.execute("SELECT ticker, price FROM market_snapshots ORDER BY id").fetchall()
    conn_a2.close()
    assert rows_a2 == [("KXATPMATCH-TEST-1", 0.62), ("KXWTAMATCH-TEST-2", 0.48)]


def test_ledger_sync_single_branch_clone_round_trip(tmp_path: Path) -> None:
    """Fresh cloud containers clone with --single-branch; pull & push must still update remote tracking ref."""
    repo_a, bare = _init_repo_with_bare_origin(tmp_path)

    db_a = repo_a / "ledger" / "paper_trades.db"
    db_a.parent.mkdir(parents=True, exist_ok=True)
    conn_a = sqlite3.connect(str(db_a))
    conn_a.execute("CREATE TABLE market_snapshots (id INTEGER PRIMARY KEY, ticker TEXT, price REAL)")
    conn_a.execute("INSERT INTO market_snapshots (ticker, price) VALUES ('KXATPMATCH-SB-1', 0.55)")
    conn_a.commit()
    conn_a.close()

    sb_a = repo_a / "reports" / "live_scoreboard.md"
    sb_a.parent.mkdir(parents=True, exist_ok=True)
    sb_a.write_text("# Scoreboard SB\n", encoding="utf-8")

    assert push_ledger(repo_root=repo_a, branch="ledger-data")["pushed"] is True

    # Clone strictly with --single-branch --branch main (matches remote cloud container behavior)
    repo_sb = tmp_path / "single_branch_container"
    _git(["clone", "--single-branch", "--branch", "main", str(bare), str(repo_sb)], cwd=tmp_path)
    fetch_spec = _git(["config", "--get-all", "remote.origin.fetch"], cwd=repo_sb)
    assert fetch_spec == "+refs/heads/main:refs/remotes/origin/main"

    # Pull must restore both files cleanly despite single-branch refspec
    pull_res = pull_ledger(repo_root=repo_sb, branch="ledger-data")
    assert pull_res["remote_exists"] is True
    assert set(pull_res["restored"]) == {"ledger/paper_trades.db", "reports/live_scoreboard.md"}

    # Mutate SQLite in single-branch container and push back to ledger-data
    conn_sb = sqlite3.connect(str(repo_sb / "ledger" / "paper_trades.db"))
    conn_sb.execute("INSERT INTO market_snapshots (ticker, price) VALUES ('KXWTAMATCH-SB-2', 0.71)")
    conn_sb.commit()
    conn_sb.close()

    push_res = push_ledger(repo_root=repo_sb, branch="ledger-data")
    assert push_res["pushed"] is True
    assert _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_sb) == "main"

    # Verify repo_a pulls the new row cleanly
    pull_a = pull_ledger(repo_root=repo_a, branch="ledger-data")
    assert pull_a["remote_exists"] is True
    conn_check = sqlite3.connect(str(db_a))
    rows = conn_check.execute("SELECT ticker, price FROM market_snapshots ORDER BY id").fetchall()
    conn_check.close()
    assert rows == [("KXATPMATCH-SB-1", 0.55), ("KXWTAMATCH-SB-2", 0.71)]

