"""Erasing what FoodScholar holds about a person (FS-12).

The platform's account deletion (wisefood-api ``erasure.purge_user``) removes
the household, chat sessions in FoodChat, analytics identity and the Keycloak
user, and says of FoodScholar only "Q&A sessions, which carry their own Redis
TTL". The questions themselves stayed: ``qa_requests`` keeps the question,
the user and member ids, the answers and the pipeline trace indefinitely, and
``qa_feedback`` the person's comments, so an identifiable health question
outlived the account.

``erase_user`` removes, for a Keycloak subject and the member ids of their
household:

- their questions (``qa_requests`` rows by user or member) and all feedback
  on them. Deleted rather than anonymised: the question text is the personal
  data, and a row without it has no review value;
- the identity and comment of feedback they left on other rows;
- their FoodScholar chat sessions;
- their Q&A thread memory (pending clarifications, running summaries,
  research notes) and thread-ownership records.

Not reachable from here: Langfuse traces (a separate system, keyed by user or
member id, which become pseudonymous once the account is gone) and the
gateway's analytics (anonymised by the gateway itself).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)


async def erase_user(user_id: str, member_ids: Iterable[str] = ()) -> Dict[str, Any]:
    """Erase one person's FoodScholar data; best-effort per step, never raises."""
    members = sorted({m for m in member_ids if m})
    summary: Dict[str, Any] = {
        "user_id": user_id,
        "member_ids": members,
        "questions_deleted": 0,
        "feedback_deleted": 0,
        "feedback_anonymised": 0,
        "chat_sessions_deleted": 0,
        "threads_deleted": 0,
        "failures": [],
    }

    try:
        counts = await _erase_rows(user_id, members)
        summary.update(counts)
    except Exception:
        logger.warning("privacy.erase_rows_failed", exc_info=True)
        summary["failures"].append("questions")

    try:
        summary["chat_sessions_deleted"] = _erase_chat_sessions(user_id)
    except Exception:
        logger.warning("privacy.erase_sessions_failed", exc_info=True)
        summary["failures"].append("chat_sessions")

    try:
        summary["threads_deleted"] = _erase_threads(user_id, members)
    except Exception:
        logger.warning("privacy.erase_threads_failed", exc_info=True)
        summary["failures"].append("threads")

    logger.info(
        "privacy.erased",
        extra={k: v for k, v in summary.items() if k not in ("user_id", "member_ids")},
    )
    return summary


def _identity_clause(column_user, column_member, user_id: str, members: List[str]):
    from sqlalchemy import or_

    clauses = [column_user == user_id]
    if members:
        clauses.append(column_member.in_(members))
    return or_(*clauses)


async def _erase_rows(user_id: str, members: List[str]) -> Dict[str, int]:
    from sqlalchemy import delete, select, update

    from backend.postgres import POSTGRES_ASYNC_SESSION_FACTORY
    from models.db import QAFeedbackRecord, QARequestRecord

    theirs = _identity_clause(
        QARequestRecord.user_id, QARequestRecord.member_id, user_id, members
    )
    factory = POSTGRES_ASYNC_SESSION_FACTORY()
    async with factory() as session:
        # Feedback on their questions first, explicitly: the FK cascades, but
        # a table created before the cascade existed would refuse the delete.
        feedback = await session.execute(
            delete(QAFeedbackRecord).where(
                QAFeedbackRecord.request_id.in_(select(QARequestRecord.id).where(theirs))
            )
        )
        questions = await session.execute(delete(QARequestRecord).where(theirs))
        # Feedback they gave on anyone else's question keeps its signal and
        # loses who gave it and what they wrote.
        anonymised = await session.execute(
            update(QAFeedbackRecord)
            .where(
                _identity_clause(
                    QAFeedbackRecord.user_id, QAFeedbackRecord.member_id, user_id, members
                )
            )
            .values(user_id=None, member_id=None, reason=None, correlation_id=None)
        )
        await session.commit()
    return {
        "questions_deleted": int(questions.rowcount or 0),
        "feedback_deleted": int(feedback.rowcount or 0),
        "feedback_anonymised": int(anonymised.rowcount or 0),
    }


def _erase_chat_sessions(user_id: str) -> int:
    from services.session_store import SESSION_STORE

    deleted = 0
    for session_id in list(SESSION_STORE.list_user_sessions(user_id)):
        if SESSION_STORE.delete(session_id, user_id=user_id):
            deleted += 1
    return deleted


def _erase_threads(user_id: str, members: List[str], redis_client: Optional[Any] = None) -> int:
    """Delete thread memory owned by this person (owner records, see QAService)."""
    if redis_client is None:
        from backend.redis import RedisClientSingleton

        redis_client = RedisClientSingleton().client
    owners = {f"user:{user_id}"} | {f"member:{m}" for m in members}
    deleted = 0
    import json

    for key in redis_client.scan_iter(match="qa_thread_owner:*", count=500):
        raw = redis_client.get(key)
        try:
            owner = json.loads(raw).get("owner") if raw else None
        except (TypeError, ValueError, AttributeError):
            owner = None
        if owner not in owners:
            continue
        thread_id = str(key).split(":", 1)[1]
        redis_client.delete(
            key,
            f"qa_thread:{thread_id}",
            f"qa_conversation:{thread_id}",
            f"qa_notes:{thread_id}",
        )
        deleted += 1
    return deleted
