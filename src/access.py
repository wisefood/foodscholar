"""Who may call which route, once identity is verified (see identity.py).

Every route has exactly one declared policy here, in one table, so the answer
to "who can reach this?" is a lookup rather than a read of every handler. A
test fails when a route is added without an entry.

The policies only bite while ``FOODSCHOLAR_ASSERTION_SECRET`` is set. Without
it every check below is a no-op and the service behaves as it always did,
trusting the gateway (the startup log says so).

Levels:

- ``PUBLIC``: no identity needed. Anonymous callers are allowed, but a body
  or query ``user_id`` / ``member_id`` must still match the assertion (no
  assertion: none may be given). Used for routes that serve everyone the
  same thing, and for the Q&A routes FoodChat also calls.
- ``USER``: a verified identity is required.
- ``NOT_GUEST``: a verified identity without the ``guest`` role (the gateway
  refuses guests on these routes; this repeats it).
- ``roles(...)``: a verified identity holding at least one of these roles,
  mirroring the gateway's ``auth("admin,expert")`` gates.

Binding the subject (a body or query ``user_id`` that names someone else) is
done where the subject is read, through ``bind_subject`` and friends, because
that is where the identity enters the decision.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from fastapi import Request

import identity
from exceptions import AuthenticationError, AuthorizationError


@dataclass(frozen=True)
class Policy:
    level: str  # "public" | "user" | "not_guest" | "roles"
    roles: Tuple[str, ...] = ()

    def describe(self) -> str:
        return self.level if not self.roles else f"roles({','.join(self.roles)})"


PUBLIC = Policy("public")
USER = Policy("user")
NOT_GUEST = Policy("not_guest")


def roles(*names: str) -> Policy:
    return Policy("roles", tuple(sorted(n.lower() for n in names)))


ADMIN = roles("admin")
STAFF = roles("admin", "expert")

V1 = "/api/v1"

#: (method, route path template) -> policy. Templates are exactly what
#: FastAPI reports as ``request.scope["route"].path``.
ROUTE_POLICIES: Dict[Tuple[str, str], Policy] = {
    # --- service ---------------------------------------------------------
    ("GET", "/"): PUBLIC,
    ("GET", "/health"): PUBLIC,
    ("GET", "/health/live"): PUBLIC,
    ("GET", "/health/ready"): PUBLIC,
    ("GET", f"{V1}/worker/status"): STAFF,
    # --- Q&A ---------------------------------------------------------------
    # Public because FoodChat delegates questions here too; the subject is
    # still bound (see qa.py), so a member id needs a matching assertion.
    ("POST", f"{V1}/qa/ask"): PUBLIC,
    ("POST", f"{V1}/qa/ask/stream"): PUBLIC,
    ("POST", f"{V1}/qa/memory"): USER,
    ("POST", f"{V1}/qa/feedback"): USER,
    ("GET", f"{V1}/qa/requests"): STAFF,
    ("GET", f"{V1}/qa/requests/{{request_id}}"): STAFF,
    ("GET", f"{V1}/qa/feedback/list"): STAFF,
    ("GET", f"{V1}/qa/models"): PUBLIC,
    ("GET", f"{V1}/qa/runtime-info"): PUBLIC,
    ("GET", f"{V1}/qa/questions"): PUBLIC,
    ("GET", f"{V1}/qa/tips"): PUBLIC,
    ("GET", f"{V1}/qa/quiz"): PUBLIC,
    ("DELETE", f"{V1}/qa/cache/clear"): ADMIN,
    # --- privacy -------------------------------------------------------------
    # Admin, or the subject erasing themself (checked in the handler).
    ("DELETE", f"{V1}/privacy/users/{{user_id}}"): USER,
    # --- search summaries --------------------------------------------------
    ("POST", f"{V1}/search/summarize"): USER,
    ("DELETE", f"{V1}/search/cache/clear"): ADMIN,
    ("GET", f"{V1}/search/health"): PUBLIC,
    # --- chat sessions (owner checked against the asserted subject) ---------
    ("POST", f"{V1}/sessions/start"): USER,
    ("POST", f"{V1}/sessions/chat"): USER,
    ("GET", f"{V1}/sessions/users/{{user_id}}"): USER,
    ("GET", f"{V1}/sessions/{{session_id}}/context"): USER,
    ("GET", f"{V1}/sessions/{{session_id}}/history"): USER,
    ("DELETE", f"{V1}/sessions/{{session_id}}/history"): USER,
    ("DELETE", f"{V1}/sessions/{{session_id}}"): USER,
    # --- enrichment (gateway: admin,expert; /article: any non-guest) --------
    ("POST", f"{V1}/enrich/article"): NOT_GUEST,
    ("GET", f"{V1}/enrich/overview"): STAFF,
    ("POST", f"{V1}/enrich/batches"): STAFF,
    ("GET", f"{V1}/enrich/batches"): STAFF,
    ("GET", f"{V1}/enrich/batches/{{batch_id}}"): STAFF,
    ("POST", f"{V1}/enrich/articles"): STAFF,
    ("POST", f"{V1}/enrich/articles/{{urn:path}}"): STAFF,
    ("GET", f"{V1}/enrich/jobs"): STAFF,
    ("GET", f"{V1}/enrich/articles/{{urn:path}}"): STAFF,
    ("DELETE", f"{V1}/enrich/articles/{{urn:path}}"): STAFF,
    ("GET", f"{V1}/enrich/worker"): STAFF,
    ("POST", f"{V1}/enrich/worker/pause"): STAFF,
    ("POST", f"{V1}/enrich/worker/restart"): ADMIN,
    # --- guidelines ----------------------------------------------------------
    ("GET", f"{V1}/guidelines/storage/{{artifact_uuid}}"): USER,
    ("POST", f"{V1}/guidelines/extract/{{artifact_uuid}}"): NOT_GUEST,
    ("GET", f"{V1}/guidelines/extract/{{artifact_uuid}}"): USER,
    ("POST", f"{V1}/guidelines/import/{{artifact_uuid}}"): NOT_GUEST,
    ("POST", f"{V1}/guidelines/export/{{guide_urn}}"): STAFF,
    ("GET", f"{V1}/guidelines/export/{{guide_urn}}"): STAFF,
    ("GET", f"{V1}/guidelines/export/{{guide_urn}}/download"): STAFF,
    ("GET", f"{V1}/guidelines/worker/status"): STAFF,
    ("POST", f"{V1}/guidelines/enrichment/preview"): STAFF,
    ("POST", f"{V1}/guidelines/enrichment/enqueue"): ADMIN,
    ("GET", f"{V1}/guidelines/enrichment/status"): STAFF,
    ("GET", f"{V1}/guidelines/enrichment/worker/status"): STAFF,
    ("POST", f"{V1}/guidelines/corpus/page-summaries/backfill/{{guide_urn:path}}"): STAFF,
    ("GET", f"{V1}/guidelines/corpus/audit"): STAFF,
    ("GET", f"{V1}/guidelines/corpus/activation-plan"): STAFF,
    ("POST", f"{V1}/guidelines/corpus/activate/{{guide_urn:path}}"): ADMIN,
    # --- source integrator (gateway: admin,expert; user_sub bound) ----------
    ("POST", f"{V1}/integrator/sessions"): STAFF,
    ("GET", f"{V1}/integrator/sessions"): STAFF,
    ("GET", f"{V1}/integrator/sessions/{{session_id}}/history"): STAFF,
    ("POST", f"{V1}/integrator/sessions/{{session_id}}/chat"): STAFF,
    ("POST", f"{V1}/integrator/sessions/{{session_id}}/chat/stream"): STAFF,
    ("GET", f"{V1}/integrator/proposals"): STAFF,
    ("GET", f"{V1}/integrator/proposals/{{proposal_id}}"): STAFF,
    ("POST", f"{V1}/integrator/proposals"): STAFF,
    ("POST", f"{V1}/integrator/proposals/{{proposal_id}}/approve"): STAFF,
    ("POST", f"{V1}/integrator/proposals/{{proposal_id}}/reject"): STAFF,
    ("POST", f"{V1}/integrator/proposals/rerank"): STAFF,
    ("POST", f"{V1}/integrator/proposals/{{proposal_id}}/integrate"): STAFF,
    ("GET", f"{V1}/integrator/backlog"): STAFF,
    ("GET", f"{V1}/integrator/audit"): STAFF,
    ("GET", f"{V1}/integrator/runs/{{run_id}}"): STAFF,
    ("GET", f"{V1}/integrator/runs"): STAFF,
    # --- knowledge graph (reads are the corpus, open to any reader) ---------
    ("GET", f"{V1}/graph/summary"): PUBLIC,
    ("GET", f"{V1}/graph/facets"): PUBLIC,
    ("GET", f"{V1}/graph/facets/{{facet}}/roots"): PUBLIC,
    ("GET", f"{V1}/graph/nodes/{{node_id:path}}/children"): PUBLIC,
    ("GET", f"{V1}/graph/nodes/{{node_id:path}}/themes"): PUBLIC,
    ("GET", f"{V1}/graph/nodes/{{node_id:path}}/breadcrumb"): PUBLIC,
    ("GET", f"{V1}/graph/nodes/{{node_id:path}}/chunks"): PUBLIC,
    ("GET", f"{V1}/graph/nodes/{{node_id:path}}"): PUBLIC,
    ("GET", f"{V1}/graph/cards/{{target_id:path}}"): PUBLIC,
    ("GET", f"{V1}/graph/suggest"): PUBLIC,
    ("GET", f"{V1}/graph/search"): PUBLIC,
    ("GET", f"{V1}/graph/filters"): PUBLIC,
    ("GET", f"{V1}/graph/stream"): PUBLIC,
    ("GET", f"{V1}/graph/stream/expand"): PUBLIC,
    ("GET", f"{V1}/graph/entities"): PUBLIC,
    ("GET", f"{V1}/graph/entities/{{ontology_id}}"): PUBLIC,
    ("GET", f"{V1}/graph/entities/{{ontology_id}}/chunks"): PUBLIC,
    ("POST", f"{V1}/graph/reindex"): ADMIN,
}

#: A route nobody declared needs at least a verified identity.
DEFAULT_POLICY = USER


def policy_for(method: str, path_template: str) -> Policy:
    return ROUTE_POLICIES.get((method.upper(), path_template), DEFAULT_POLICY)


def check(policy: Policy, who: Optional[identity.Identity]) -> None:
    """Raise 401/403 unless ``who`` satisfies ``policy`` (enforcing only)."""
    if not identity.enforcing() or policy.level == "public":
        return
    if who is None:
        raise AuthenticationError(
            detail="This route needs the gateway's identity assertion."
        )
    if policy.level == "not_guest" and "guest" in who.roles:
        raise AuthorizationError(detail="Not available to guest accounts.")
    if policy.level == "roles" and not who.has_any_role(policy.roles):
        raise AuthorizationError(detail="Your role does not allow this.")


async def enforce_route_policy(request: Request) -> None:
    """App-wide dependency: apply the route's declared policy."""
    if not identity.enforcing():
        return
    route = request.scope.get("route")
    template = getattr(route, "path", None) or request.url.path
    check(policy_for(request.method, template), identity.current())


# ------------------------------------------------------------------ binding --

def bind_subject(
    user_id: Optional[str] = None,
    member_id: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """The user and member this request may act as.

    Not enforcing: the given values, unchanged (today's behaviour).
    Enforcing: the asserted ones. A given value that differs is refused with
    403, including any value at all on an anonymous request; the message is
    the same either way.
    """
    if not identity.enforcing():
        return user_id, member_id
    who = identity.current()
    asserted_user = who.sub if who else None
    asserted_member = who.member if who else None
    if user_id and user_id != asserted_user:
        raise AuthorizationError(detail="The identity in the request does not match the caller.")
    if member_id and member_id != asserted_member:
        raise AuthorizationError(detail="The identity in the request does not match the caller.")
    return asserted_user, asserted_member


def bind_user(user_id: Optional[str]) -> Optional[str]:
    """``bind_subject`` for a user id alone (sessions, search, integrator)."""
    bound, _ = bind_subject(user_id=user_id)
    return bound if identity.enforcing() else user_id


def require_member(member_id: Optional[str]) -> Optional[str]:
    """A member-scoped write: the asserted member, which must exist."""
    _, bound = bind_subject(member_id=member_id)
    if identity.enforcing() and not bound:
        raise AuthorizationError(detail="This action needs a member the gateway vouched for.")
    return bound if identity.enforcing() else member_id


def is_admin(claimed: bool = False) -> bool:
    """Admin as the assertion says; the claimed flag only when not enforcing."""
    if not identity.enforcing():
        return bool(claimed)
    who = identity.current()
    return bool(who and who.is_admin)


def owns_or_admin(user_id: Optional[str]) -> None:
    """Refuse unless the caller is ``user_id`` or an admin (enforcing only)."""
    if not identity.enforcing():
        return
    who = identity.current()
    if who is None:
        raise AuthenticationError(detail="This route needs the gateway's identity assertion.")
    if who.is_admin or (user_id and who.sub == user_id):
        return
    raise AuthorizationError(detail="The identity in the request does not match the caller.")
