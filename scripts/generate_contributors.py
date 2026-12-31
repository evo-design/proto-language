#!/usr/bin/env python
"""Regenerate the README's contributor grid from the commit history. Run every so often, e.g. before a release.

Everyone who authored or co-authored (a ``Co-authored-by:`` trailer) a commit on ``main`` appears once, as
their GitHub avatar linked to their profile, ordered by how many commits they are on. A commit identity
maps to a GitHub account through its noreply email, then through GitHub's record of the commits it
authored, then through ``ALIASES``. Bots and AI co-authors are left out. Needs the full history and an
authenticated ``gh`` CLI.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
README_PATH = REPO / "README.md"
START = "<!-- contributors:start -->"
END = "<!-- contributors:end -->"

AVATAR_SIZE = 48

# Commit names whose emails GitHub cannot match to an account, such as cluster hostnames.
ALIASES = {"Aditi Tushar Merchant": "adititm", "nikashchhadia": "nikashchhadia"}

# AI assistants that co-author commits. They are not people, and not all of them are named
# "[bot]": Copilot co-authors under a plain noreply address that resolves to a real-looking
# login, so filtering on "[bot]" alone would list it in the grid.
AI_EMAILS = frozenset({"noreply@anthropic.com", "codex@openai.com"})
AI_LOGINS = frozenset({"Copilot"})

_NOREPLY = re.compile(r"^(?:\d+\+)?(?P<login>[^@]+)@users\.noreply\.github\.com$")
_TRAILER = re.compile(r"^(?P<name>.+?)\s*<(?P<email>[^>]+)>$")

__all__ = ["END", "README_PATH", "START", "contributor_counts", "render_contributors", "update_readme"]


def _is_bot(name: str, email: str) -> bool:
    """Return whether an identity is a bot or an AI co-author."""
    return "[bot]" in name or email in AI_EMAILS or name in AI_LOGINS


def _commits(ref: str) -> list[tuple[str, list[tuple[str, str]]]]:
    """Return each commit's sha and its (name, email) identities: the author, then every co-author."""
    log = subprocess.run(
        ["git", "log", ref, "--format=%H%x00%aN%x00%aE%x00%(trailers:key=Co-authored-by,valueonly,separator=%x01)%x02"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    commits = []
    for record in filter(str.strip, log.split("\x02")):
        sha, name, email, trailers = record.strip("\n").split("\x00")
        people = [(name, email)]
        for trailer in filter(None, trailers.split("\x01")):
            match = _TRAILER.match(trailer.strip())
            if match:
                people.append((match["name"], match["email"]))
        commits.append((sha, people))
    return commits


def _commit_login(sha: str) -> str | None:
    """Return the GitHub login GitHub matched to a commit's author, or None."""
    result = subprocess.run(
        ["gh", "api", f"repos/{{owner}}/{{repo}}/commits/{sha}", "--jq", ".author.login // empty"],
        cwd=REPO,
        check=False,  # a commit GitHub cannot match to an account falls through to ALIASES
        capture_output=True,
        text=True,
    )
    # A failed call still prints to stdout — the error body, which is not a login. Only a
    # successful lookup can name an account; anything else falls through to ALIASES.
    return (result.stdout.strip() or None) if result.returncode == 0 else None


def contributor_counts(ref: str) -> Counter[str]:
    """Count the commits each GitHub account authored or co-authored on ``ref``.

    Args:
        ref (str): The git ref whose history to read.

    Returns:
        Counter[str]: Commits per GitHub login.

    Raises:
        ValueError: If an identity maps to no GitHub account; add its name to ``ALIASES``.
    """
    commits = _commits(ref)
    by_email: dict[str, str] = {}
    first_authored: dict[str, str] = {}
    for sha, people in commits:
        for name, email in people:
            if match := _NOREPLY.match(email):
                by_email[email] = match["login"]
            elif name in ALIASES:
                by_email[email] = ALIASES[name]
        first_authored.setdefault(people[0][1], sha)
    for email, sha in first_authored.items():
        if email not in by_email and (login := _commit_login(sha)):
            by_email[email] = login
    by_name = {name: by_email[email] for _, people in commits for name, email in people if email in by_email}

    counts: Counter[str] = Counter()
    unresolved = set()
    for _, people in commits:
        logins = set()
        for name, email in people:
            if _is_bot(name, email):
                continue
            login = by_email.get(email) or by_name.get(name)
            if login is None:
                unresolved.add(f"{name} <{email}>")
            elif "[bot]" not in login and login not in AI_LOGINS:
                logins.add(login)
        counts.update(logins)
    if unresolved:
        raise ValueError("No GitHub account for: " + ", ".join(sorted(unresolved)) + ". Add them to ALIASES.")
    return counts


def render_contributors(counts: Counter[str]) -> str:
    """Render the contributor grid as HTML.

    Args:
        counts (Counter[str]): Commits per GitHub login.

    Returns:
        str: The grid, between the README markers.
    """
    avatars = [
        f'<a href="https://github.com/{login}"><img src="https://github.com/{login}.png?size={AVATAR_SIZE * 2}" '
        f'width="{AVATAR_SIZE}" height="{AVATAR_SIZE}" alt="{login}" title="{login}"></a>'
        for login, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0].lower()))
    ]
    return "\n".join(['<p align="center">', *avatars, "</p>"])


def update_readme(ref: str) -> bool:
    """Write the contributor grid between the README's markers.

    Args:
        ref (str): The git ref whose history to read.

    Returns:
        bool: Whether the README changed.
    """
    text = README_PATH.read_text()
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    updated = f"{head}{START}\n{render_contributors(contributor_counts(ref))}\n{END}{tail}"
    if updated == text:
        return False
    README_PATH.write_text(updated)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default="origin/main", help="git ref whose history to read (default: origin/main)")
    args = parser.parse_args()
    try:
        changed = update_readme(args.ref)
    except ValueError as exc:
        sys.exit(str(exc))
    print("README.md updated" if changed else "README.md already up to date")
