"""Learn from what maintainers say on pull requests, where they already are.

The web interface asks a maintainer to open a separate site, click a role
toggle, and type their own name into a box. Nobody with fifty reviews a week is
going to do that, and the name they type is unverified anyway, so the resulting
citation says "correction by jbrockmendel" on nothing more than someone's word.

A GitHub App removes both problems at once, and it removes them rather than
patching them.

## Identity comes from GitHub, not from a login

Webhook deliveries are signed with a shared secret using HMAC SHA-256. Verifying
that signature proves the payload came from GitHub and has not been altered, so
`sender.login` is trustworthy without this application ever handling a password,
running an OAuth flow, or holding a session.

`author_association` arrives in the same payload and says whether the sender is
an OWNER, MEMBER or COLLABORATOR on that repository. That is GitHub's own answer
to "may this person speak for the project", which is exactly the question the
correction path needs answered and the exact question a text box cannot answer.

The one thing it does not answer is whether a *former* maintainer still counts,
because the field reflects current permissions. That is the same defect
`derive_maintainers.py` exists to correct, so the known-maintainer list is
consulted as well.

## Teaching, not correcting

A maintainer writing "@precedent the whatsnew note goes in the next release
file" has not corrected anything. There is no earlier answer, no cited rule,
nothing to retire. They are stating a convention, which is a different operation
from a correction and gets its own origin. See migration 0005.

The comment is stored as an ordinary `review_comments` row carrying its real
pull request number, so it is embedded, retrieved and cited on the same path as
anything else said in review. What differs is that it becomes a rule
immediately, with verified authorship, instead of waiting to be noticed by
clustering.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from precedent.agent.review import ReviewDecision, review
from precedent.db.retry import with_retry
from precedent.embed.provider import EmbeddingProvider
from precedent.embed.vector import encode
from precedent.extract import contradiction
from precedent.extract.persist import Candidate, persist_rule
from precedent.extract.schemas import DraftedRule, validated
from precedent.transform.normalize import MAINTAINER_ASSOCIATIONS

log = logging.getLogger(__name__)

# Events worth reading. Everything else GitHub sends is noise for this purpose.
HANDLED_EVENTS = frozenset({"issue_comment", "pull_request_review_comment"})

# Pull request actions worth acting on, unprompted. Deliberately not
# `synchronize`, which fires on every push: a contributor who force-pushes four
# times would collect four identical comments, and nothing the agent has to say
# changes between them. `reopened` is excluded for the same reason, since the
# comment from the first opening is still on the thread.
REVIEWED_ACTIONS = frozenset({"opened", "ready_for_review"})

CLAIM_REVIEW = text("""
    INSERT INTO pr_reviews (repo_id, source_repo, pr_number)
    VALUES (:repo_id, :source_repo, :pr_number)
    ON CONFLICT (repo_id, source_repo, pr_number) DO NOTHING
    RETURNING pr_number
""")

RELEASE_REVIEW = text("""
    DELETE FROM pr_reviews
    WHERE repo_id = :repo_id AND source_repo = :source_repo AND pr_number = :pr_number
      AND comment_url IS NULL AND silent_reason IS NULL
""")

RETIRED_STATEMENT = text("""
    SELECT statement FROM rules WHERE repo_id = :repo_id AND id = :rule_id
""")

RECORD_REVIEW = text("""
    UPDATE pr_reviews
    SET rule_ids = :rule_ids, comment_url = :comment_url, silent_reason = :silent_reason
    WHERE repo_id = :repo_id AND source_repo = :source_repo AND pr_number = :pr_number
""")

STORE_COMMENT = text("""
    INSERT INTO review_comments (
        repo_id, github_node_id, kind, pr_number, author, author_association,
        is_maintainer, file_path, body, url, created_at,
        embedding, embedding_model, embedded_at
    ) VALUES (
        :repo_id, :node_id, CAST('maintainer_correction' AS comment_kind), :pr_number,
        :author, :association, true, :file_path, :body, :url, now(),
        CAST(:embedding AS VECTOR(1536)), :embedding_model, now()
    )
    ON CONFLICT (repo_id, github_node_id) DO NOTHING
    RETURNING id
""")


class SignatureInvalid(Exception):
    """The delivery did not come from GitHub, or was altered in transit."""


class AlreadyHandled(Exception):
    """This exact comment has been learned from before.

    GitHub retries a delivery it believes timed out, so the same comment can
    arrive several times. Distinct from "there was nothing to learn": both do
    nothing, but reporting a retry as an empty comment would hide the retry.
    """


@dataclass(slots=True)
class TaughtRule:
    statement: str
    rule_id: str
    outcome: str
    comment_id: str
    author: str
    pr_number: int
    superseded_statement: str | None = None


def verify_signature(secret: str, body: bytes, header: str | None) -> None:
    """Check GitHub's HMAC over the raw body.

    The raw bytes matter. Parsing the JSON and re-serialising it changes
    whitespace and key order, and the signature is over what was actually sent.

    `compare_digest` rather than `==` because a plain comparison returns early
    on the first differing byte, and the time it takes to fail leaks how much of
    a guess was right.
    """
    if not secret:
        raise SignatureInvalid("no webhook secret is configured")
    if not header or not header.startswith("sha256="):
        raise SignatureInvalid("missing or malformed signature header")

    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, header):
        raise SignatureInvalid("signature does not match")


def extract_instruction(body: str, trigger: str) -> str | None:
    """The text after the trigger, or None when the comment is not addressed to us.

    Quoted lines are dropped first. GitHub's reply button quotes the message
    being replied to, so without this the agent would read its own earlier
    output back as though a maintainer had written it.
    """
    unquoted = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith(">"))
    match = re.search(rf"{re.escape(trigger)}\s*[:,]?\s*(.+)", unquoted, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return " ".join(match.group(1).split()).strip() or None


def speaks_for_project(
    association: str | None, login: str | None, known_maintainers: frozenset[str]
) -> bool:
    """Whether GitHub, or our own evidence, says this person speaks for the repo.

    `author_association` reflects permissions held *now*, so a maintainer who
    has stepped back reads as CONTRIBUTOR across their whole history. The
    derived list covers exactly that gap; see scripts/derive_maintainers.py.
    """
    if (association or "").upper() in MAINTAINER_ASSOCIATIONS:
        return True
    if not login:
        return False
    return login.lower() in known_maintainers


def parse_event(event: str, payload: dict) -> dict | None:
    """Flatten the two comment event shapes into one, or None if uninteresting."""
    if event not in HANDLED_EVENTS or payload.get("action") != "created":
        return None

    comment = payload.get("comment") or {}
    # An issue_comment fires for issues too. Only pull requests have review.
    if event == "issue_comment" and not (payload.get("issue") or {}).get("pull_request"):
        return None

    number = (payload.get("issue") or payload.get("pull_request") or {}).get("number")
    if number is None:
        return None

    return {
        # Where to reply. The pull request is not in the repository the memory
        # is about, so this cannot be taken from settings.
        "repo": (payload.get("repository") or {}).get("full_name"),
        "node_id": comment.get("node_id") or f"gh:{comment.get('id')}",
        "body": comment.get("body") or "",
        "author": ((comment.get("user") or {}).get("login")),
        "association": comment.get("author_association"),
        "url": comment.get("html_url"),
        "pr_number": number,
        "file_path": comment.get("path"),
    }


async def _store(
    engine: AsyncEngine,
    provider: EmbeddingProvider,
    *,
    repo_id: str,
    parsed: dict,
    instruction: str,
) -> str | None:
    vector = encode((await provider.embed([instruction]))[0])

    async def op() -> str | None:
        async with engine.begin() as conn:
            return (
                await conn.execute(
                    STORE_COMMENT,
                    {
                        "repo_id": repo_id,
                        "node_id": parsed["node_id"],
                        "pr_number": parsed["pr_number"],
                        "author": parsed["author"],
                        "association": parsed["association"] or "NONE",
                        "file_path": parsed["file_path"],
                        "body": instruction,
                        "url": parsed["url"],
                        "embedding": vector,
                        "embedding_model": getattr(provider, "model", None),
                    },
                )
            ).scalar_one_or_none()

    row = await with_retry(op, description="store taught comment")
    return str(row) if row else None


SYSTEM = """\
A maintainer has stated a convention while reviewing a pull request. Turn it \
into a rule the project can be held to.

Rules:

  - State it as an instruction, in one sentence, the way a contributing guide \
would put it.
  - Write it so it stands alone. Whoever reads it in six months will not have \
the pull request in front of them.
  - Add nothing the maintainer did not say. If they described a narrow case, \
the narrow case is the whole rule.
  - Refuse if there is no convention here. Questions, opinions about one \
specific change, and thinking aloud are not conventions. Set usable to false.

Reply with JSON only:

{
  "usable": true or false,
  "statement": "the convention, one sentence, imperative",
  "rationale": "why, one sentence, only if they gave a reason",
  "scope": "repo" | "directory" | "file" | "api" | "testing" | "docs" | "style" | "process",
  "scope_pattern": null
}
"""

VALID_SCOPES = {"repo", "directory", "file", "api", "testing", "docs", "style", "process"}


async def teach(
    engine: AsyncEngine,
    provider: EmbeddingProvider,
    chat,
    *,
    repo_id: str,
    parsed: dict,
    instruction: str,
) -> TaughtRule | None:
    """Turn a maintainer's pull request comment into a rule."""
    drafted = await chat.complete_json(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": (
                    f"On pull request #{parsed['pr_number']}"
                    + (f", on {parsed['file_path']}" if parsed.get("file_path") else "")
                    + f", {parsed['author']} wrote:\n\n{instruction}"
                ),
            },
        ]
    )

    draft = validated(DraftedRule, drafted, context="drafting a taught rule")
    statement = draft.statement.strip()
    if not draft.is_usable:
        log.info("nothing to learn from %s on #%s", parsed["author"], parsed["pr_number"])
        return None

    scope = draft.scope
    pattern = draft.scope_pattern if scope in ("directory", "file") else None

    comment_id = await _store(
        engine, provider, repo_id=repo_id, parsed=parsed, instruction=instruction
    )
    if comment_id is None:
        # ON CONFLICT DO NOTHING returned no row, so this delivery is a repeat.
        # Learning the same thing twice would inflate a rule's evidence on
        # nothing but network flakiness.
        raise AlreadyHandled(parsed["node_id"])

    now = datetime.now(UTC)

    async def judge(**kwargs):
        return await chat.complete_json(contradiction.build_messages(**kwargs))

    result = await persist_rule(
        engine,
        provider,
        repo_id=repo_id,
        candidate=Candidate(
            statement=statement,
            rationale=draft.rationale.strip() or None,
            scope=scope,
            scope_pattern=pattern,
            comment_ids=[comment_id],
            distinct_prs=1,
            distinct_authors=1,
            first_evidence_at=now,
            last_evidence_at=now,
        ),
        judge=judge,
        origin="taught",
    )

    # What this replaced, so the acknowledgement can name it. Supersession is
    # the outcome a maintainer most needs to see: it means their sentence
    # retired something the project used to hold, and saying which is the
    # difference between a receipt and a claim.
    retired: str | None = None
    if result.outcome == "superseded" and result.superseded_rule_id:
        async with engine.connect() as conn:
            retired = (
                await conn.execute(
                    RETIRED_STATEMENT,
                    {"repo_id": repo_id, "rule_id": result.superseded_rule_id},
                )
            ).scalar_one_or_none()

    log.info(
        "learned from %s on #%s (%s): %s",
        parsed["author"],
        parsed["pr_number"],
        result.outcome,
        statement[:70],
    )
    return TaughtRule(
        statement=statement,
        rule_id=result.rule_id,
        outcome=result.outcome,
        comment_id=comment_id,
        author=parsed["author"],
        pr_number=parsed["pr_number"],
        superseded_statement=retired,
    )


def acknowledge(learned: TaughtRule) -> str:
    """Say back what was recorded, and what it cost.

    The teaching path wrote to memory and returned 200 to GitHub, which nobody
    can see. A maintainer typed a correction, got silence, and had no way to
    tell whether it had worked, which is the same problem as an unverifiable
    citation pointed the other way: they are being asked to trust an invisible
    outcome.

    So the acknowledgement states the rule as stored rather than thanking them
    for it. A maintainer who reads it back and disagrees with the wording can
    correct the correction, which is only possible if the wording is shown.
    """
    body = [
        f"Recorded, from {learned.author}.",
        "",
        f"> {learned.statement}",
        "",
    ]

    if learned.outcome == "superseded" and learned.superseded_statement:
        body.append(
            f"This contradicts what I held before, so that rule is retired: "
            f"_{learned.superseded_statement.rstrip('.')}._"
        )
    elif learned.outcome == "merged":
        body.append(
            "I already held this. Your statement is added as further evidence "
            "rather than as a duplicate rule."
        )
    else:
        body.append("Nothing was retired; the project had not settled this before.")

    body += [
        "",
        (
            "Answers from here on cite this, attributed to you rather than inferred "
            "from a pattern. If the wording is wrong, say it again and I will hold "
            "the newer one."
        ),
    ]
    return "\n".join(body)


# ---------------------------------------------------------------------------
# Acting on a pull request, rather than being taught by one
# ---------------------------------------------------------------------------


def parse_pull_request(event: str, payload: dict) -> dict | None:
    """Flatten a pull_request event, or None when there is nothing to act on."""
    if event != "pull_request" or payload.get("action") not in REVIEWED_ACTIONS:
        return None

    pull = payload.get("pull_request") or {}
    number = pull.get("number")
    repo = (payload.get("repository") or {}).get("full_name")
    if not isinstance(number, int) or number <= 0 or not repo:
        return None

    # A draft is explicitly unfinished. Commenting on one is interrupting
    # somebody mid-sentence, and `ready_for_review` will bring it back here.
    if pull.get("draft") and payload.get("action") == "opened":
        return None

    return {
        "repo": repo,
        "pr_number": number,
        "title": pull.get("title") or "",
        "author": (pull.get("user") or {}).get("login"),
        "action": payload.get("action"),
    }


async def _claim(engine: AsyncEngine, *, repo_id: str, repo: str, pr_number: int) -> bool:
    """Take the right to comment on this pull request, or find it already taken.

    Claimed before the work rather than after, because the two ways this can go
    wrong are not equally bad. Claiming first can lose a comment if the process
    dies mid-review, and the maintainer can ask for it again. Claiming last
    would let a redelivered webhook post the same three conventions twice on
    somebody's first contribution, and nothing takes that back.
    """

    async def op() -> bool:
        async with engine.begin() as conn:
            row = await conn.execute(
                CLAIM_REVIEW,
                {"repo_id": repo_id, "source_repo": repo, "pr_number": pr_number},
            )
            return row.scalar_one_or_none() is not None

    return await with_retry(op, description="claim pull request review")


async def _release(engine: AsyncEngine, *, repo_id: str, repo: str, pr_number: int) -> None:
    """Give the claim back after a failure, so a retry is not locked out.

    Only removes a claim that never reached a decision. The WHERE clause is what
    makes that safe: once a comment or a silence has been recorded, this cannot
    touch it.
    """

    async def op() -> None:
        async with engine.begin() as conn:
            await conn.execute(
                RELEASE_REVIEW,
                {"repo_id": repo_id, "source_repo": repo, "pr_number": pr_number},
            )

    await with_retry(op, description="release pull request claim")


async def _record(
    engine: AsyncEngine,
    *,
    repo_id: str,
    repo: str,
    pr_number: int,
    rule_ids: list[str],
    comment_url: str | None,
    silent_reason: str | None,
) -> None:
    async def op() -> None:
        async with engine.begin() as conn:
            await conn.execute(
                RECORD_REVIEW,
                {
                    "repo_id": repo_id,
                    "source_repo": repo,
                    "pr_number": pr_number,
                    "rule_ids": rule_ids,
                    "comment_url": comment_url,
                    "silent_reason": silent_reason,
                },
            )

    await with_retry(op, description="record pull request review")


async def act_on_pull_request(
    engine: AsyncEngine,
    provider: EmbeddingProvider,
    github,
    *,
    repo_id: str,
    parsed: dict,
    trigger: str,
    source_repo: str,
) -> ReviewDecision:
    """Read a pull request nobody addressed, and decide whether to say anything.

    The whole of this path runs on its own initiative. Nothing here was asked
    for, which is why every step that could produce noise has a way of ending in
    silence: no claim, no matching rules, or no confident enough match.
    """
    repo = parsed["repo"]
    pr_number = parsed["pr_number"]

    if not await _claim(engine, repo_id=repo_id, repo=repo, pr_number=pr_number):
        raise AlreadyHandled(f"{repo}#{pr_number}")

    try:
        paths = await github.changed_files(repo, pr_number)
        decision = await review(
            engine,
            provider,
            repo_id=repo_id,
            pr_number=pr_number,
            title=parsed.get("title"),
            paths=paths,
            trigger=trigger,
            source_repo=source_repo,
        )
    except Exception:
        await _release(engine, repo_id=repo_id, repo=repo, pr_number=pr_number)
        raise

    comment_url: str | None = None
    if decision.will_speak:
        comment_url = await github.comment(repo, pr_number, decision.body)

    await _record(
        engine,
        repo_id=repo_id,
        repo=repo,
        pr_number=pr_number,
        rule_ids=[item.rule.id for item in decision.selected],
        comment_url=comment_url,
        silent_reason=decision.silent_reason,
    )
    return decision
