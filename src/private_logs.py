"""The private price logs: where they live and how to get them on this machine.

    python src/private_logs.py           # get the latest copy: clones the first time, pulls after that
    python src/private_logs.py --push    # send rows written on this machine (after backfill_td.py --to-log)

Every board run logs the books' prices it saw, for the back-tests and the closing line:

    volume_log.csv      every priced player's rush attempts and receptions lines
    td_log.csv          every anytime TD price for a back, receiver or tight end the model can project
    closing_log.csv     where every leg the board has ever listed stands at each run, at the book that first listed it
    closing_graded.csv  written by the nightly grader from that log: each graded leg's last price before kickoff

They are book prices, and The Odds API's terms do not allow republishing its data, so they are kept out of the public
repository. They live in a private repository named after this one with "_logs" on the end. The board runs check it
out into private_logs/ with a deploy key (the Actions secret PRIVATE_LOGS_KEY, see .github/workflows/run.yml) and
push their new rows back. On a PC the same folder is an ordinary clone made with your own GitHub sign-in; the
back-tests (backtest_volume.py, backtest_td.py) bring it up to date before they read it. The grader (grade.py) does
not: run this script first when grading on a PC. private_logs/ is in .gitignore, so nothing in it can be committed to
the public repository by accident.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import board
from common import PRIVATE_LOGS, ROOT, az, utc_now

SUFFIX = "_logs"
FILES = ("volume_log.csv", "td_log.csv", "closing_log.csv", "closing_graded.csv")  # what the folder holds, see the top of this file


def repo() -> str | None:
    """'owner/name_logs': the private repository, named after the public one (from Actions or the git remote)."""
    public = board.repo_name()
    return f"{public}{SUFFIX}" if public else None


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(PRIVATE_LOGS), *args], capture_output=True, text=True, timeout=120)


def _why(done: subprocess.CompletedProcess) -> str:
    lines = (done.stderr or done.stdout or "").strip().splitlines()
    return lines[-1][:160] if lines else f"git exited with {done.returncode}"


def sync() -> str:
    """Bring private_logs/ up to date and say what happened, in one line. It never raises: a back-test can still
    run on the copy that is on disk, or on none."""
    where = PRIVATE_LOGS.name
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return f"private logs: {where}/ is checked out by the workflow"
    name = repo()
    try:
        if (PRIVATE_LOGS / ".git").exists():
            done = _git("pull", "--ff-only", "--quiet")
            return (f"private logs: {where}/ is up to date with {name}" if done.returncode == 0
                    else f"private logs: could not pull {name} ({_why(done)}), so the copy on disk is used")
        if PRIVATE_LOGS.exists() and any(PRIVATE_LOGS.iterdir()):
            return f"private logs: {where}/ is not a clone of {name}; what is in it is used as it is"
        if not name:
            return "private logs: this folder has no GitHub remote, so the private repository's name is not known"
        done = subprocess.run(["git", "clone", "--quiet", f"https://github.com/{name}.git", str(PRIVATE_LOGS)],
                              capture_output=True, text=True, timeout=300)
        return (f"private logs: cloned {name} into {where}/" if done.returncode == 0
                else f"private logs: could not clone {name} ({_why(done)}), so there are no logged lines to read")
    except (OSError, subprocess.SubprocessError) as problem:
        return f"private logs: git could not be run ({type(problem).__name__}), so the copy on disk is used"


def push(message: str | None = None) -> str:
    """Commit whatever changed in private_logs/ and push it. Says what happened, in one line."""
    if not (PRIVATE_LOGS / ".git").exists():
        return "private logs: private_logs/ is not a clone of the private repository, so there is nothing to push"
    _git("add", "-A")
    if _git("diff", "--cached", "--quiet").returncode == 0:
        return "private logs: nothing new to push"
    done = _git("commit", "--quiet", "-m", message or f"Rows added by hand {az(utc_now())}")
    if done.returncode != 0:
        return f"private logs: could not commit ({_why(done)})"
    _git("pull", "--rebase", "--quiet")
    done = _git("push", "--quiet")
    return "private logs: pushed" if done.returncode == 0 else f"private logs: could not push ({_why(done)})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Get the private price logs, or push rows written on this machine.")
    parser.add_argument("--push", action="store_true", help="commit and push what changed in private_logs/")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print(sync())
    if args.push:
        print(push())
    for name in FILES:
        path = PRIVATE_LOGS / name
        size = f"{sum(1 for _ in open(path, encoding='utf-8')) - 1:,} rows" if path.exists() else "not there yet"
        print(f"  {path.relative_to(ROOT)}: {size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
