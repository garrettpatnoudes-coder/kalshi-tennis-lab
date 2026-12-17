"""Persistent SQLite ledger & scoreboard sync via a dedicated ``ledger-data`` branch.

Why this exists:
- Remote cloud ``/schedule`` runs always start in a fresh container cloned from
  ``main``, where ``ledger/paper_trades.db`` is intentionally gitignored so
  binary database diffs never pollute code Pull Requests.
- This helper safely pulls ``ledger/paper_trades.db`` and
  ``reports/live_scoreboard.md`` from a dedicated ``ledger-data`` branch before
  ``--scan`` or ``--settle``, and commits + pushes updated ledger state ONLY to
  ``ledger-data`` afterward.

Safety guardrails:
- NEVER switches or modifies your current code branch (uses an isolated
  temporary git worktree for pushing and ``git show`` for pulling).
- Explicitly refuses to push to ``main`` or ``master``.
- Uses SQLite's online ``backup()`` API so a locked or in-use database file is
  always copied cleanly and atomically.

Usage:
    python3 -m src.ledger_sync --pull
    python3 -m src.ledger_sync --push
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BRANCH = "ledger-data"
PROTECTED_BRANCHES = frozenset({"main", "master"})
DEFAULT_SYNC_FILES = (
    "ledger/paper_trades.db",
    "reports/live_scoreboard.md",
)


def _validate_branch(branch: str) -> str:
    clean = branch.strip()
    if not clean or clean in PROTECTED_BRANCHES:
        raise ValueError(
            f"Refusing to sync ledger data to protected branch {branch!r}. "
            f"Use a dedicated branch such as {DEFAULT_BRANCH!r}."
        )
    return clean


def _run_git(
    args: list[str],
    cwd: Path,
    check: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        check=check,
    )


def _remote_branch_exists(repo_root: Path, remote: str, branch: str) -> bool:
    proc = _run_git(["ls-remote", "--heads", remote, branch], cwd=repo_root, check=False)
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _safe_copy_file(src: Path, dst: Path) -> None:
    """Copy a file safely, using SQLite's transactional backup API for ``.db`` files."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".db":
        # Remove existing target so SQLite backup writes clean, deterministic bytes
        # (overwriting an existing .db increments SQLite's internal change counter).
        dst.unlink(missing_ok=True)
        src_conn = sqlite3.connect(str(src))
        dst_conn = sqlite3.connect(str(dst))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
    else:
        shutil.copy2(src, dst)


def pull_ledger(
    repo_root: Path = REPO_ROOT,
    remote: str = "origin",
    branch: str = DEFAULT_BRANCH,
    files: tuple[str, ...] = DEFAULT_SYNC_FILES,
) -> dict[str, object]:
    """Pull persisted ledger/scoreboard files from ``remote/branch`` without switching branches."""
    target_branch = _validate_branch(branch)

    if not _remote_branch_exists(repo_root, remote, target_branch):
        return {
            "branch": target_branch,
            "remote_exists": False,
            "restored": [],
            "message": f"Remote branch '{remote}/{target_branch}' does not exist yet — starting fresh.",
        }

    _run_git(
        ["fetch", remote, f"+refs/heads/{target_branch}:refs/remotes/{remote}/{target_branch}"],
        cwd=repo_root,
        check=True,
    )
    ref = f"{remote}/{target_branch}"
    restored: list[str] = []

    for rel_path in files:
        blob = _run_git(["show", f"{ref}:{rel_path}"], cwd=repo_root, check=False)
        if blob.returncode != 0:
            continue
        dest = repo_root / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Write atomically via sibling temp file so partial writes never corrupt SQLite
        tmp_dest = dest.with_suffix(dest.suffix + ".sync_tmp")
        tmp_dest.write_bytes(blob.stdout)
        tmp_dest.replace(dest)
        restored.append(rel_path)

    return {
        "branch": target_branch,
        "remote_exists": True,
        "restored": restored,
        "message": f"Restored {len(restored)} file(s) from '{ref}'.",
    }


def push_ledger(
    repo_root: Path = REPO_ROOT,
    remote: str = "origin",
    branch: str = DEFAULT_BRANCH,
    files: tuple[str, ...] = DEFAULT_SYNC_FILES,
    commit_message: str | None = None,
) -> dict[str, object]:
    """Commit and push local ledger/scoreboard files ONLY to ``remote/branch`` via an isolated worktree."""
    target_branch = _validate_branch(branch)

    existing_local = [rel for rel in files if (repo_root / rel).exists()]
    if not existing_local:
        return {
            "branch": target_branch,
            "pushed": False,
            "files": [],
            "message": "No local ledger or scoreboard files exist to sync.",
        }

    remote_has_branch = _remote_branch_exists(repo_root, remote, target_branch)
    if remote_has_branch:
        _run_git(
            ["fetch", remote, f"+refs/heads/{target_branch}:refs/remotes/{remote}/{target_branch}"],
            cwd=repo_root,
            check=True,
        )

    with tempfile.TemporaryDirectory(prefix="kalshi_ledger_sync_") as tmp_dir_str:
        wt_path = Path(tmp_dir_str) / "wt"
        try:
            if remote_has_branch:
                _run_git(
                    ["worktree", "add", "--detach", str(wt_path), f"{remote}/{target_branch}"],
                    cwd=repo_root,
                    check=True,
                )
            else:
                # Create an isolated orphan branch (with unique temp name to avoid local ref clashes)
                tmp_orphan = f"_ledger_sync_tmp_{target_branch}"
                _run_git(["branch", "-D", tmp_orphan], cwd=repo_root, check=False)
                _run_git(["worktree", "add", "--orphan", "-b", tmp_orphan, str(wt_path)], cwd=repo_root, check=False)
                if not wt_path.exists():
                    # Fallback for older git versions without `worktree add --orphan`
                    _run_git(["worktree", "add", "--detach", str(wt_path)], cwd=repo_root, check=True)
                    _run_git(["checkout", "--orphan", tmp_orphan], cwd=wt_path, check=True)
                    _run_git(["rm", "-rf", "."], cwd=wt_path, check=False)

                # Write minimal ledger-branch README so branch purpose is self-documenting
                (wt_path / "README.md").write_text(
                    "# Kalshi Tennis Lab — Persistent Paper-Trading Ledger Data\n\n"
                    "This branch stores strictly paper-trading SQLite snapshots (`ledger/paper_trades.db`) "
                    "and `reports/live_scoreboard.md` across cloud `/schedule` runs.\n",
                    encoding="utf-8",
                )

            copied: list[str] = []
            for rel in existing_local:
                _safe_copy_file(repo_root / rel, wt_path / rel)
                copied.append(rel)

            # Force-add synced files (even though main's .gitignore ignores ledger/*.db)
            add_targets = list(copied)
            if (wt_path / "README.md").exists():
                add_targets.append("README.md")
            _run_git(["add", "-f", *add_targets], cwd=wt_path, check=True)

            # Check if there are actual staged changes to commit
            diff_check = _run_git(["diff", "--cached", "--quiet"], cwd=wt_path, check=False)
            if diff_check.returncode == 0:
                return {
                    "branch": target_branch,
                    "pushed": False,
                    "files": copied,
                    "message": f"Ledger files already up to date on '{remote}/{target_branch}'.",
                }

            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            msg = commit_message or f"Sync paper-trading ledger (UTC: {now_utc})"
            commit_cmd = ["commit", "-m", msg]
            has_name = _run_git(["config", "user.name"], cwd=wt_path, check=False).stdout.strip()
            has_email = _run_git(["config", "user.email"], cwd=wt_path, check=False).stdout.strip()
            if not has_name or not has_email:
                commit_cmd = [
                    "-c",
                    "user.name=Kalshi Tennis Lab Bot",
                    "-c",
                    "user.email=paper-trader@kalshi-tennis-lab.local",
                    *commit_cmd,
                ]
            _run_git(commit_cmd, cwd=wt_path, check=True)
            _run_git(["push", remote, f"HEAD:refs/heads/{target_branch}"], cwd=wt_path, check=True)

            return {
                "branch": target_branch,
                "pushed": True,
                "files": copied,
                "message": f"Pushed {len(copied)} file(s) to '{remote}/{target_branch}'.",
            }
        finally:
            if wt_path.exists():
                _run_git(["worktree", "remove", "--force", str(wt_path)], cwd=repo_root, check=False)
            _run_git(["worktree", "prune"], cwd=repo_root, check=False)
            if not remote_has_branch:
                _run_git(["branch", "-D", f"_ledger_sync_tmp_{target_branch}"], cwd=repo_root, check=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pull or push persistent paper-trading ledger files to the dedicated ledger-data branch."
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--pull", action="store_true", help="Restore ledger/paper_trades.db and scoreboard from ledger-data.")
    action.add_argument("--push", action="store_true", help="Commit and push ledger/paper_trades.db and scoreboard to ledger-data.")
    parser.add_argument("--remote", default="origin", help="Git remote name (default: origin).")
    parser.add_argument("--branch", default=DEFAULT_BRANCH, help="Dedicated ledger branch (default: ledger-data).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.pull:
        res = pull_ledger(remote=args.remote, branch=args.branch)
        print(res["message"])
        if res["restored"]:
            print("  Restored:", ", ".join(res["restored"]))
        return 0

    res = push_ledger(remote=args.remote, branch=args.branch)
    print(res["message"])
    if res["files"]:
        print("  Synced:", ", ".join(res["files"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
