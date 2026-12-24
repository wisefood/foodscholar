"""The agentic QA loop: plan → search → rank → evaluate → repair → answer.

``run_pipeline`` is an async generator of :class:`PipelineEvent`. The SSE
endpoint forwards events as frames; the classic ``/qa/ask`` endpoint drains
the generator and returns the terminal payload. Every event carries the
``request_id`` and a monotonic ``seq``.

Blocking work (Elasticsearch, Redis, the embedder, platform lookups) runs in
worker threads; LLM calls use the async client APIs; sub-question branches
run concurrently.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime
from typing import Any, AsyncIterator, Dict, List, Optional, Set, TYPE_CHECKING

from config import config
from models.qa import (
    ClaimVerdict,
    ClarificationRequest,
    ConversationContext,
    MemorySuggestion,
    PlannedSubQuestion,
    QARequest,
    QAResponse,
    QAUserContext,
    ResearchNote,
    SubQuestionFilters,
)
from services import health_safety
from services.qa_pipeline import ablation
from services.qa_pipeline import progress as research_progress
from services.qa_pipeline import ranking, relevance, retrieval
from services.qa_pipeline.answering import stream_answer
from services.qa_pipeline.evaluator import EvaluationResult, evaluate
from services.qa_pipeline.events import PipelineEvent
from services.qa_pipeline.repair import build_repair_plan
from services.qa_pipeline.state import EvidenceItem, PipelineState
from services.qa_pipeline.steps import StepTracker

if TYPE_CHECKING:  # pragma: no cover
    from services.qa_service import QAService

logger = logging.getLogger(__name__)

TTL_QA_NOTES = 86400  # matches the conversation-summary horizon (a day)
MAX_THREAD_NOTES = 20
CACHE_REPLAY_CHUNK_CHARS = 400

# Strong references to fire-and-forget post-answer tasks (conversation
# summary), so the event loop does not garbage-collect them mid-flight.
_background_tasks: Set[asyncio.Task] = set()


class _PlannerSwitchedOff(Exception):
    """The ablation switch that answers without the LLM planner."""


def _spawn_background(coro) -> None:
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


class _Emitter:
    """Stamps request_id and a monotonic seq into every event."""

    def __init__(self, request_id: str):
        self.request_id = request_id
        self.seq = 0

    def __call__(self, name: str, data: Optional[Dict[str, Any]] = None) -> PipelineEvent:
        payload = dict(data or {})
        payload["request_id"] = self.request_id
        payload["seq"] = self.seq
        self.seq += 1
        return PipelineEvent(name=name, data=payload)


def _notes_cache_key(thread_id: str) -> str:
    return f"qa_notes:{thread_id}"


async def _memory_suggestions(
    request: QARequest,
) -> Optional[List[MemorySuggestion]]:
    """Consent nudges for this asker and this question; None without a member.

    Computed on every request, cache hit or miss, and never stored with the
    answer: the answer to a question is shared, whether the asker already
    tracks the goal it expresses is not. Best-effort, never blocks: a failure
    is an empty list, not a lost answer.
    """
    if not request.member_id:
        return None
    try:
        from services.memory_service import MEMORY_SERVICE

        suggestions = await asyncio.to_thread(
            MEMORY_SERVICE.suggest, request.member_id, request.question
        )
        return [MemorySuggestion(**s) for s in suggestions]
    except Exception as exc:
        logger.warning("Memory suggestion skipped: %s", exc)
        return []


def _load_prior_notes(service: "QAService", thread_id: Optional[str]) -> List[ResearchNote]:
    if not thread_id:
        return []
    cached = service.thread_store.get(_notes_cache_key(thread_id))
    if not isinstance(cached, dict):
        return []
    notes = []
    for entry in cached.get("notes", []):
        if isinstance(entry, dict) and entry.get("text"):
            try:
                notes.append(ResearchNote(**entry))
            except Exception:
                continue
    return notes


def _merged_notes(
    prior: List[ResearchNote], new: List[ResearchNote]
) -> List[ResearchNote]:
    merged: List[ResearchNote] = []
    seen: Set[str] = set()
    for note in [*prior, *new]:
        key = note.text.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(note)
    return merged[-MAX_THREAD_NOTES:]


def _store_notes(
    service: "QAService",
    thread_id: str,
    prior: List[ResearchNote],
    new: List[ResearchNote],
) -> None:
    service.thread_store.set(
        _notes_cache_key(thread_id),
        {"notes": [note.model_dump() for note in _merged_notes(prior, new)]},
        ttl=TTL_QA_NOTES,
    )


def _repair_action_phrase(action: Dict[str, Any]) -> str:
    """A repair action as a sentence a reader understands, not an enum leak."""
    kind = action.get("action")
    value = str(action.get("new_query") or "").strip()
    if kind == "reformulate":
        return f'Reworded a search: "{value}"' if value else "Reworded a search"
    if kind == "switch_branch":
        target = "guidelines" if value == "guidelines" else "the literature"
        return f"Switched a search to {target}"
    if kind == "add_sub_question":
        return f'Added a search: "{value}"' if value else "Added a search"
    if kind == "recheck_gap":
        return f'Checked again before calling it a gap: "{value}"' if value else "Checked again"
    return str(kind or "Adjusted a search")


def _merged_facets(
    sub_questions: List[PlannedSubQuestion],
) -> SubQuestionFilters:
    """The union of every sub-question's attribute constraints, for ranking."""
    merged = SubQuestionFilters()
    for sq in sub_questions:
        f = sq.filters
        for field in (
            "study_types",
            "regions",
            "target_populations",
            "food_groups",
            "nutrients",
            "health_conditions",
        ):
            for term in getattr(f, field):
                if term not in getattr(merged, field):
                    getattr(merged, field).append(term)
    return merged


def _expand_branches(sub_questions: List[PlannedSubQuestion]) -> List[tuple]:
    tasks = []
    for sq in sub_questions:
        branches = ["articles", "guidelines"] if sq.branch == "both" else [sq.branch]
        for branch in branches:
            tasks.append((sq, branch))
    return tasks


def _sq_view(sq: PlannedSubQuestion) -> Dict[str, Any]:
    view = {
        "id": sq.id,
        "text": sq.text,
        "why": sq.why,
        "qtype": sq.qtype,
        "branch": sq.branch,
    }
    if not sq.filters.is_empty():
        view["filters"] = sq.filters.model_dump(exclude_none=True)
    return view


def _top_view(items: List[EvidenceItem], limit: int = 3) -> List[Dict[str, Any]]:
    return [
        {
            "urn": item.payload.get("urn"),
            "title": item.payload.get("title"),
            "source_type": item.payload.get("source_type"),
            "year": str(item.payload.get("publication_year") or "")[:4] or None,
            "adjusted_score": round(item.adjusted_score, 4),
            "score_parts": item.score_parts,
        }
        for item in items[:limit]
    ]


async def run_pipeline(
    service: "QAService",
    request: QARequest,
) -> AsyncIterator[PipelineEvent]:
    """Run the agentic QA pipeline, yielding events; terminal event ends it."""
    from services.qa_service import _request_trace_context

    request_id = str(uuid.uuid4())
    emit = _Emitter(request_id)
    steps = StepTracker()
    started = time.monotonic()

    service._validate_request(request)
    # A thread id this asker may use: the one sent, if this service issued it
    # to them; otherwise a fresh one, and nothing of the other thread is read
    # or written. From here on request.qa_thread_id is always set.
    request = await asyncio.to_thread(service.bind_thread, request)
    effective_model = service._resolve_model(request)
    effective_retriever = service._resolve_retriever(request)
    effective_rag = effective_retriever != "no_rag"

    yield emit(
        "stage.start",
        {
            "question": request.question,
            "mode": request.mode,
            "model": effective_model,
            "retriever": effective_retriever,
        },
    )

    user_context = await asyncio.to_thread(service._resolve_user_context, request)
    if not ablation.flag("QA_USER_CONTEXT_ENABLED"):
        # Ablation: nothing known about the asker. Answers to this thread's
        # own clarification are still applied below.
        user_context = QAUserContext()
    thread_context = await asyncio.to_thread(
        service._load_qa_thread, request.qa_thread_id
    )
    user_context = service._merge_thread_user_context(user_context, thread_context)
    # Ablation: a follow-up answered as if it were the first question.
    memory_on = ablation.flag("QA_THREAD_MEMORY_ENABLED")
    conversation_state = await asyncio.to_thread(
        service._load_conversation_state, request.qa_thread_id if memory_on else None
    )
    conversation_summary = conversation_state["summary"]
    prior_conversation_text = service.compose_prior_conversation(conversation_state)
    prior_notes = await asyncio.to_thread(
        _load_prior_notes, service, request.qa_thread_id if memory_on else None
    )
    # A follow-up is answered in the light of its thread, so neither its
    # question nor its answer means the same thing for anyone else: such a
    # request never reads or writes the shared answer cache.
    carries_prior_conversation = bool(
        conversation_summary or conversation_state["turns"] or prior_notes
    )

    # A pending clarification the client did not answer is re-served verbatim.
    if thread_context and request.clarification_response is None:
        clarification = ClarificationRequest(**thread_context["clarification"])
        response = service._build_clarification_response(
            request=request,
            request_id=request_id,
            thread_id=thread_context["thread_id"],
            clarification=clarification,
            model_used=effective_model,
            user_context=user_context,
        )
        yield emit(
            "step",
            steps.add(
                "clarification",
                "Waiting for one detail",
                detail=clarification.question,
            ).model_dump(),
        )
        response.reasoning_steps = steps.snapshot()
        yield emit("clarification", response.model_dump())
        return

    effective_question = service._compose_effective_question(
        request=request, thread_context=thread_context
    )
    user_context = service._apply_clarification_to_user_context(
        user_context,
        request.clarification_response,
        (thread_context or {}).get("clarification"),
    )
    answered_ids = service._answered_clarification_ids(thread_context, request)

    # ---- Safety -----------------------------------------------------------
    # Decided in code, before any model is asked: a question FoodScholar must
    # not give instructions for (self-harm, eating-disorder behaviours,
    # prolonged fasting, home-made infant formula, replacing a medicine) gets
    # a fixed, localised answer with a referral. Never cached.
    safety = health_safety.assess(effective_question)
    if safety.refusal:
        refusal = health_safety.refusal_answer(safety.refusal, request.language)
        yield emit("answer_started", {"model": refusal.model_used, "safety": "refused"})
        yield emit("answer_delta", {"text": refusal.answer})
        yield emit(
            "citations",
            {"citations": [], "confidence": refusal.confidence, "follow_up_suggestions": None},
        )
        yield emit(
            "step",
            steps.add(
                "answer",
                "Answered with a safety notice",
                detail="This question is answered with fixed guidance and a referral.",
            ).model_dump(),
        )
        response = QAResponse(
            question=effective_question,
            mode=request.mode,
            primary_answer=refusal,
            retrieved_sources=[],
            follow_up_suggestions=None,
            generated_at=datetime.now().isoformat(),
            cache_hit=False,
            request_id=request_id,
            qa_thread_id=request.qa_thread_id,
            needs_clarification=False,
            clarification=None,
            user_context=user_context,
            reasoning_steps=steps.snapshot(),
            conversation_context=ConversationContext(
                summary=conversation_summary,
                notes=prior_notes,
                turn_count=len(conversation_state["turns"]) + 1,
            ),
        )
        await service._persist_request(
            request.model_copy(
                update={"question": effective_question, "retriever": effective_retriever}
            ),
            response,
            effective_model,
            False,
            None,
            pipeline_meta={"mode": "agentic", "safety": safety.as_meta()},
        )
        if request.qa_thread_id and request.clarification_response:
            await asyncio.to_thread(service._clear_qa_thread, request.qa_thread_id)
        yield emit("done", response.model_dump())
        return

    # ---- Plan -------------------------------------------------------------
    from agents.qa_planner import QAPlannerAgent, build_fallback_pipeline_plan

    plan_step = steps.start("plan", "Planning the research")
    yield emit("step", plan_step.model_dump())

    plan_started = time.monotonic()
    try:
        if not ablation.flag("QA_PLANNER_ENABLED"):
            # Ablation: the question as asked, one article and one guideline
            # search, exactly what an unavailable planner falls back to.
            raise _PlannerSwitchedOff()
        plan = await QAPlannerAgent().plan(
            question=effective_question,
            request=request,
            user_context=user_context,
            answered_ids=answered_ids,
            prior_notes=prior_notes,
        )
    except Exception as exc:  # pragma: no cover - planner already guards
        if not isinstance(exc, _PlannerSwitchedOff):
            logger.warning("Planner crashed; deterministic fallback: %s", exc)
        plan = build_fallback_pipeline_plan(
            question=effective_question,
            request=request,
            user_context=user_context,
            answered_ids=answered_ids,
        )

    state = PipelineState(
        request=request,
        request_id=request_id,
        effective_question=effective_question,
        user_context=user_context,
        effective_model=effective_model,
        effective_retriever=effective_retriever,
        plan=plan,
    )
    state.prior_notes = prior_notes
    state.timings_ms["plan"] = int((time.monotonic() - plan_started) * 1000)

    yield emit(
        "stage.plan",
        {
            "canonical_question": plan.canonical_question,
            "risk_level": plan.risk_level,
            "safety_flags": plan.safety_flags,
            "sub_questions": [_sq_view(sq) for sq in plan.sub_questions],
            "prior_notes": [
                {"kind": n.kind, "text": n.text} for n in prior_notes
            ],
        },
    )
    search_count = len(plan.sub_questions)
    yield emit(
        "step",
        steps.finish(
            plan_step.id,
            title=(
                "Planned 1 search"
                if search_count == 1
                else f"Planned {search_count} searches"
            ),
            detail="; ".join(
                sq.why or sq.text for sq in plan.sub_questions[:4]
            ) or None,
            data={"sub_questions": [_sq_view(sq) for sq in plan.sub_questions]},
        ).model_dump(),
    )

    # ONE clarification per thread (see legacy rationale): once the user has
    # answered or declined anything, answer with reasonable assumptions.
    clarification_exhausted = (
        bool(request.clarification_response)
        or bool(answered_ids)
        # Ablation: never ask; answer with reasonable assumptions.
        or not ablation.flag("QA_CLARIFY_ENABLED")
    )
    clarification = (
        plan.clarification
        if plan.needs_clarification and not clarification_exhausted
        else None
    )
    ask_before_search = clarification is not None and (
        service._should_ask_clarification_before_scout(
            clarification, effective_rag=effective_rag
        )
    )
    if clarification and ask_before_search:
        thread_id = request.qa_thread_id or str(uuid.uuid4())
        await asyncio.to_thread(
            service._store_qa_thread,
            thread_id=thread_id,
            question=effective_question,
            request=request,
            clarification=clarification,
            user_context=user_context,
            answered_ids=answered_ids,
        )
        response = service._build_clarification_response(
            request=request,
            request_id=request_id,
            thread_id=thread_id,
            clarification=clarification,
            model_used=effective_model,
            user_context=user_context,
        )
        yield emit(
            "step",
            steps.add(
                "clarification",
                "Asking for one detail first",
                detail=clarification.question,
            ).model_dump(),
        )
        response.reasoning_steps = steps.snapshot()
        yield emit("clarification", response.model_dump())
        return

    # ---- Cache ------------------------------------------------------------
    cache_key = service._build_cache_key(
        request,
        question=effective_question,
        effective_retriever=effective_retriever,
        user_context=user_context,
    )
    if (
        clarification is None
        and not request.bypass_cache
        and not carries_prior_conversation
    ):
        cached = await asyncio.to_thread(service.cache_manager.get, cache_key)
        if cached:
            # The answer is shared; the thread, summary and context are this
            # asker's own, whatever the entry holds.
            cached = service.replay_cached_answer(
                cached,
                request_id=request_id,
                thread_id=request.qa_thread_id,
                question=effective_question,
                user_context=user_context,
            )
            if request.qa_thread_id and request.clarification_response:
                await asyncio.to_thread(
                    service._clear_qa_thread, request.qa_thread_id
                )
            yield emit("stage.cache", {"hit": True})
            yield emit(
                "step",
                steps.add(
                    "cache",
                    "Answer retrieved from cache",
                    detail="This question was answered recently; replaying it.",
                ).model_dump(),
            )
            answer_payload = cached.get("primary_answer") or {}
            answer_text = str(answer_payload.get("answer") or "")
            yield emit("answer_started", {"model": cached.get("primary_answer", {}).get("model_used", effective_model), "cache_hit": True})
            for offset in range(0, len(answer_text), CACHE_REPLAY_CHUNK_CHARS):
                yield emit(
                    "answer_delta",
                    {"text": answer_text[offset: offset + CACHE_REPLAY_CHUNK_CHARS]},
                )
            yield emit(
                "citations",
                {
                    "citations": answer_payload.get("citations", []),
                    "confidence": answer_payload.get("confidence", "medium"),
                    "follow_up_suggestions": cached.get("follow_up_suggestions"),
                },
            )
            # Nudges are the asker's, not the answer's: fresh on every hit,
            # replacing whatever an entry written before this baked in.
            nudges = await _memory_suggestions(request)
            cached["memory_suggestions"] = (
                None if nudges is None else [n.model_dump() for n in nudges]
            )
            # Start this asker's own thread memory, so a follow-up to a
            # replayed answer still knows what it follows.
            _spawn_background(
                asyncio.to_thread(
                    service._update_conversation_summary,
                    thread_id=request.qa_thread_id,
                    previous_summary=None,
                    question=effective_question,
                    answer_text=answer_text,
                    language=request.language,
                    trace_context=_request_trace_context(request),
                )
            )
            yield emit("done", cached)
            return

    # ---- Retrieval rounds ---------------------------------------------------
    max_repair_rounds = max(int(config.settings.get("QA_MAX_REPAIR_ROUNDS", 1)), 0)
    max_total_sub_questions = (
        max(int(config.settings.get("QA_MAX_SUBQUESTIONS", 3)), 1) + 2
    )
    evaluation: Optional[EvaluationResult] = None
    pool: List[EvidenceItem] = []

    if effective_rag and effective_retriever == "rag":
        to_search = list(plan.sub_questions)
        # The research log's reference points (see progress.py).
        question_terms = research_progress.key_terms(effective_question)
        baseline_overlap: Optional[float] = None
        selected_keys_before: Set[str] = set()
        # Gap notes of a first round that is being rechecked: dropped when
        # the recheck finds evidence.
        gap_notes_to_confirm: List[ResearchNote] = []
        for round_index in range(max_repair_rounds + 1):
            state.round = round_index
            retrieve_started = time.monotonic()
            pool_keys_before = {item.key for item in pool}
            statuses_before = len(state.branch_statuses)

            branch_tasks = _expand_branches(to_search)
            searched = [
                (sq.id, branch, sq.lexical_query or sq.text)
                for sq, branch in branch_tasks
            ]
            dense_queries = [sq.dense_query or sq.text for sq, _ in branch_tasks]
            vectors: List[Optional[List[float]]] = [None] * len(branch_tasks)
            if dense_queries:
                try:
                    embedded = await asyncio.to_thread(
                        service.embedder.encode,
                        dense_queries,
                        normalize_embeddings=True,
                    )
                    vectors = [vector.tolist() for vector in embedded]
                except Exception as exc:
                    logger.warning(
                        "Query embedding failed; lexical-only round: %s", exc
                    )

            search_steps: Dict[tuple, str] = {}
            for sq, branch in branch_tasks:
                yield emit(
                    "stage.search_started",
                    {
                        "sub_question_id": sq.id,
                        "branch": branch,
                        "why": sq.why,
                        "lexical_query": sq.lexical_query or sq.text,
                        "round": round_index,
                    },
                )
                branch_label = (
                    "guidelines" if branch == "guidelines" else "the literature"
                )
                step = steps.start(
                    "search",
                    f'Searching {branch_label}: "{sq.lexical_query or sq.text}"',
                    detail=sq.why or None,
                    data={
                        "sub_question_id": sq.id,
                        "branch": branch,
                        "lexical_query": sq.lexical_query or sq.text,
                    },
                    round=round_index,
                )
                search_steps[(sq.id, branch)] = step.id
                yield emit("step", step.model_dump())

            outcomes = await asyncio.gather(
                *[
                    asyncio.to_thread(
                        retrieval.run_branch,
                        sq,
                        branch=branch,
                        vector=vectors[index],
                        user_context=user_context,
                        expertise_level=request.expertise_level,
                    )
                    for index, (sq, branch) in enumerate(branch_tasks)
                ],
                return_exceptions=True,
            )

            new_items: List[EvidenceItem] = []
            for (sq, branch), outcome in zip(branch_tasks, outcomes):
                if isinstance(outcome, BaseException):
                    logger.error(
                        "Branch %s/%s failed: %r", sq.id, branch, outcome
                    )
                    status = {"ok": False, "error": repr(outcome)}
                    hits: List[EvidenceItem] = []
                else:
                    status = outcome.status
                    hits = outcome.items
                state.branch_statuses.append(
                    {"sub_question_id": sq.id, "branch": branch, **status}
                )
                new_items.extend(hits)
                top_titles = [
                    {
                        "title": item.payload.get("title"),
                        "year": str(
                            item.payload.get("publication_year") or ""
                        )[:4]
                        or None,
                        "source_type": item.payload.get("source_type"),
                    }
                    for item in hits[:3]
                ]
                yield emit(
                    "stage.search_results",
                    {
                        "sub_question_id": sq.id,
                        "branch": branch,
                        "hit_count": len(hits),
                        "ok": status.get("ok", False),
                        "top": top_titles,
                        "round": round_index,
                    },
                )
                step_id = search_steps.get((sq.id, branch))
                if step_id:
                    if not status.get("ok", False):
                        outcome_title = "Search unavailable"
                    elif not hits:
                        outcome_title = "No sources found"
                    elif len(hits) == 1:
                        outcome_title = "Found 1 source"
                    else:
                        outcome_title = f"Found {len(hits)} sources"
                    query_text = (sq.lexical_query or sq.text)
                    yield emit(
                        "step",
                        steps.finish(
                            step_id,
                            title=f'{outcome_title} — "{query_text}"',
                            data={"hit_count": len(hits), "top": top_titles},
                        ).model_dump(),
                    )

            pool = retrieval.merge_evidence(pool, new_items)
            state.timings_ms["retrieve"] = state.timings_ms.get(
                "retrieve", 0
            ) + int((time.monotonic() - retrieve_started) * 1000)

            # ---- Rank -------------------------------------------------------
            rank_started = time.monotonic()
            adjusted = ranking.adjust_evidence(
                list(pool),
                expertise_level=request.expertise_level,
                user_context=user_context,
                question_facets=_merged_facets(state.sub_questions()),
                design_neutral_sub_questions={
                    sq.id for sq in state.sub_questions() if sq.qtype == "quantity"
                },
            )
            relevance_started = time.monotonic()
            await relevance.grade_relevance(state, adjusted)
            state.timings_ms["relevance"] = state.timings_ms.get("relevance", 0) + int(
                (time.monotonic() - relevance_started) * 1000
            )
            selected, dropped = ranking.select_evidence(
                adjusted, top_k=request.top_k
            )
            state.evidence = selected
            state.timings_ms["rank"] = state.timings_ms.get("rank", 0) + int(
                (time.monotonic() - rank_started) * 1000
            )
            yield emit(
                "stage.rerank",
                {
                    "kept": len(selected),
                    "dropped": dropped,
                    "top": _top_view(selected, limit=min(request.top_k, 5)),
                    "round": round_index,
                },
            )
            yield emit(
                "step",
                steps.add(
                    "rank",
                    f"Prioritized evidence: kept {len(selected)} of {len(pool)}",
                    detail=(
                        "Ranked by relevance, recency, citation influence, "
                        "study design, and editorial tier."
                    ),
                    data={
                        "kept": len(selected),
                        "pool": len(pool),
                        "dropped": dropped,
                        "top": _top_view(selected, limit=3),
                    },
                    round=round_index,
                ).model_dump(),
            )

            # ---- Evaluate ----------------------------------------------------
            evaluate_started = time.monotonic()
            clarification_allowed = (
                not clarification_exhausted and not state.user_context.country
            )
            evaluation = await evaluate(
                state,
                clarification_allowed=clarification_allowed,
                max_repair_rounds=max_repair_rounds,
            )
            state.timings_ms["evaluate"] = state.timings_ms.get(
                "evaluate", 0
            ) + int((time.monotonic() - evaluate_started) * 1000)
            state.verdicts.append(
                {
                    "round": round_index,
                    "verdict": evaluation.verdict,
                    "reason": evaluation.reason,
                    "used_llm": evaluation.used_llm,
                }
            )

            # ---- Research log (observe-only) ------------------------------
            # How this round went: new or repeated searches, new evidence or
            # the same again, still on the question or wandering. Recorded
            # with the answer; nothing acts on it yet. Never fails a run.
            try:
                signals = research_progress.round_signals(
                    round_index=round_index,
                    searched=searched,
                    queries_tried_before=state.queries_tried,
                    branch_statuses=state.branch_statuses[statuses_before:],
                    pool_keys_before=pool_keys_before,
                    pool_keys={item.key for item in pool},
                    selected_keys_before=selected_keys_before,
                    selected=selected,
                    question_terms=question_terms,
                    per_sub_question=evaluation.per_sub_question,
                )
                status, status_reason = research_progress.assess_round(
                    signals,
                    verdict=evaluation.verdict,
                    used_llm=evaluation.used_llm,
                    baseline_overlap=baseline_overlap,
                )
                state.progress.append(
                    {**signals, "status": status, "reason": status_reason}
                )
                state.research_log.append(
                    research_progress.log_entry(
                        signals,
                        status,
                        status_reason,
                        searched=searched,
                        verdict=evaluation.verdict,
                        gaps=[
                            str(entry.get("gap"))
                            for entry in evaluation.per_sub_question
                            if entry.get("gap")
                        ],
                    )
                )
                if round_index == 0:
                    baseline_overlap = signals.get("question_overlap_selected")
                logger.info(
                    "QA research round %d: %s (%s) new_kept=%s repeated=%d overlap_new=%s",
                    round_index,
                    status,
                    status_reason,
                    signals.get("new_in_selected"),
                    len(signals.get("repeated_queries") or []),
                    signals.get("question_overlap_new"),
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Research log failed for round %d: %s", round_index, exc)
            if gap_notes_to_confirm:
                # The recheck kept evidence the gap notes said was missing:
                # they were a first-search impression, not something the
                # thread should remember as fact.
                if {item.key for item in selected} - selected_keys_before:
                    state.notes = [n for n in state.notes if n not in gap_notes_to_confirm]
                gap_notes_to_confirm = []
            state.queries_tried.update(
                research_progress.query_key(branch, query) for _, branch, query in searched
            )
            selected_keys_before = {item.key for item in selected}

            added_notes = state.add_notes(evaluation.notes)
            if added_notes:
                yield emit(
                    "stage.notes",
                    {
                        "notes": [note.model_dump() for note in added_notes],
                        "round": round_index,
                    },
                )
                yield emit(
                    "step",
                    steps.add(
                        "notes",
                        (
                            "Kept 1 research note"
                            if len(added_notes) == 1
                            else f"Kept {len(added_notes)} research notes"
                        ),
                        detail=added_notes[0].text,
                        data={
                            "notes": [note.model_dump() for note in added_notes]
                        },
                        round=round_index,
                    ).model_dump(),
                )

            yield emit(
                "stage.evaluate",
                {
                    "round": round_index,
                    "verdict": evaluation.verdict,
                    "reason": evaluation.reason,
                    "gaps": [
                        entry.get("gap")
                        for entry in evaluation.per_sub_question
                        if entry.get("gap")
                    ],
                },
            )
            verdict_titles = {
                "sufficient": "Evidence check: enough to answer",
                "vocabulary_mismatch": "Evidence check: rewording a search",
                "wrong_granularity": "Evidence check: switching source type",
                "decomposable_residue": "Evidence check: one more angle to search",
                "corpus_gap": "Evidence check: the corpus has a gap",
                "needs_user_clarification": "Evidence check: need one detail from you",
            }
            yield emit(
                "step",
                steps.add(
                    "evaluate",
                    verdict_titles.get(evaluation.verdict, "Evidence check"),
                    detail=evaluation.reason or None,
                    data={"verdict": evaluation.verdict},
                    round=round_index,
                ).model_dump(),
            )

            if evaluation.verdict == "needs_user_clarification" and (
                evaluation.clarification is not None
            ):
                thread_id = request.qa_thread_id or str(uuid.uuid4())
                await asyncio.to_thread(
                    service._store_qa_thread,
                    thread_id=thread_id,
                    question=effective_question,
                    request=request,
                    clarification=evaluation.clarification,
                    user_context=user_context,
                    answered_ids=answered_ids,
                )
                if state.notes:
                    await asyncio.to_thread(
                        _store_notes, service, thread_id, prior_notes, state.notes
                    )
                response = service._build_clarification_response(
                    request=request,
                    request_id=request_id,
                    thread_id=thread_id,
                    clarification=evaluation.clarification,
                    model_used=effective_model,
                    user_context=user_context,
                )
                yield emit(
                    "step",
                    steps.add(
                        "clarification",
                        "Asking for one detail",
                        detail=evaluation.clarification.question,
                        round=round_index,
                    ).model_dump(),
                )
                response.reasoning_steps = steps.snapshot()
                yield emit("clarification", response.model_dump())
                return

            if evaluation.verdict == "sufficient":
                break

            # A first-round "corpus_gap" may be rechecked (see repair.py);
            # a later one, or one with nothing new to try, ends the search.
            repair_plan = build_repair_plan(
                state,
                evaluation,
                max_total_sub_questions=max_total_sub_questions,
            )
            if not repair_plan.has_work:
                break
            if evaluation.verdict == "corpus_gap":
                gap_notes_to_confirm = [n for n in added_notes if n.kind == "gap"]
            state.repairs.append(
                {"round": round_index, "actions": repair_plan.actions}
            )
            if state.research_log and state.research_log[-1].get("round") == round_index:
                state.research_log[-1]["next"] = [
                    _repair_action_phrase(action) for action in repair_plan.actions[:4]
                ]
            yield emit(
                "stage.repair",
                {"round": round_index, "actions": repair_plan.actions},
            )
            yield emit(
                "step",
                steps.add(
                    "repair",
                    "Refining the search",
                    detail="; ".join(
                        _repair_action_phrase(action)
                        for action in repair_plan.actions[:3]
                    )
                    or None,
                    data={"actions": repair_plan.actions},
                    round=round_index,
                ).model_dump(),
            )
            to_search = repair_plan.to_search

    elif effective_rag and effective_retriever == "kggen":
        # Graph retriever: single pass through the adapter, then the same
        # ranking and answer stages.
        retrieve_started = time.monotonic()
        yield emit(
            "stage.search_started",
            {
                "sub_question_id": "sq1",
                "branch": "kggen",
                "why": "Hybrid retrieval over the knowledge graph: passage text, extracted relationships, and graph proximity.",
                "lexical_query": plan.article_query,
                "round": 0,
            },
        )
        kggen_step = steps.start(
            "search",
            f'Searching the knowledge graph: "{plan.article_query}"',
            detail="Hybrid retrieval over the knowledge graph: passage text, extracted relationships, and graph proximity.",
            data={"branch": "kggen"},
        )
        yield emit("step", kggen_step.model_dump())
        result = await asyncio.to_thread(
            service._retrieve_sources,
            question=effective_question,
            plan=plan,
            top_k=request.top_k,
            retriever=effective_retriever,
            user_context=user_context,
            expertise_level=request.expertise_level,
        )
        state.branch_statuses.append(
            {"sub_question_id": "sq1", "branch": "kggen", **result.status}
        )
        max_score = max(
            [p.get("_score", 0.0) or 0.0 for p in result.source_payloads] or [1.0]
        ) or 1.0
        pool = []
        for payload, source in zip(
            result.source_payloads, result.retrieved_sources
        ):
            item = EvidenceItem(payload=payload, source=source)
            item.rrf_norm = float(payload.get("_score", 0.0) or 0.0) / max_score
            item.sub_question_ids = ["sq1"]
            pool.append(item)
        adjusted = ranking.adjust_evidence(
            pool,
            expertise_level=request.expertise_level,
            user_context=user_context,
        )
        selected, dropped = ranking.select_evidence(adjusted, top_k=request.top_k)
        state.evidence = selected
        state.timings_ms["retrieve"] = int(
            (time.monotonic() - retrieve_started) * 1000
        )
        yield emit(
            "stage.search_results",
            {
                "sub_question_id": "sq1",
                "branch": "kggen",
                "hit_count": len(selected),
                "ok": result.status.get("ok", False),
                "top": [],
                "round": 0,
            },
        )
        yield emit(
            "stage.rerank",
            {
                "kept": len(selected),
                "dropped": dropped,
                "top": _top_view(selected, limit=min(request.top_k, 5)),
                "round": 0,
            },
        )
        yield emit(
            "step",
            steps.finish(
                kggen_step.id,
                title=f"Found {len(selected)} sources in the knowledge graph",
                data={"hit_count": len(selected)},
            ).model_dump(),
        )

    # ---- Answer -------------------------------------------------------------
    trace_context = _request_trace_context(request)
    context_payload = user_context.model_dump(exclude_none=True)
    context_payload["safety"] = {
        "risk_level": plan.risk_level,
        "flags": plan.safety_flags,
        "guardrails": plan.answer_guardrails,
    }
    context_payload["retrieval_reasoning"] = {
        "sub_questions": [_sq_view(sq) for sq in state.sub_questions()],
        "verdict": evaluation.verdict if evaluation else None,
        "gaps": [
            note.text for note in state.notes if note.kind == "gap"
        ][:4],
    }

    payloads = state.evidence_payloads() if effective_rag else []
    yield emit("answer_started", {"model": effective_model})
    answer_step = steps.start(
        "answer",
        "Writing the answer",
        detail=(
            f"Grounding on {len(payloads)} sources."
            if payloads
            else "Answering from general knowledge — no sources to cite."
        ),
        data={"model": effective_model, "sources": len(payloads)},
    )
    yield emit("step", answer_step.model_dump())

    answer_started = time.monotonic()
    final_answer = None
    final_event: Dict[str, Any] = {}
    follow_ups: List[str] = []
    claim_verdict_value: Optional[str] = None
    async for event in stream_answer(
        question=effective_question,
        payloads=payloads,
        expertise_level=request.expertise_level,
        language=request.language,
        model=effective_model,
        user_context=context_payload,
        prior_conversation=prior_conversation_text,
        trace_context=trace_context,
        intent=request.intent,
    ):
        if event["kind"] == "delta":
            yield emit("answer_delta", {"text": event["text"]})
        elif event["kind"] == "final":
            final_event = event
            final_answer = event["answer"]
            follow_ups = event["follow_ups"]
            claim_verdict_value = event.get("claim_verdict")
    # Deterministic notes, appended in code rather than left to the model:
    # a localised health caveat when the question touches a high-risk topic
    # (or the planner rated it high risk), and a label when retrieval was off.
    safety = health_safety.assess(
        effective_question,
        planner_risk=plan.risk_level,
        planner_flags=plan.safety_flags,
    )
    if final_answer is not None and not final_event.get("failed"):
        notes = [health_safety.caveat_text(safety, request.language)]
        if effective_retriever == "no_rag":
            notes.append(health_safety.general_knowledge_note(request.language))
        added = "\n\n".join(n for n in notes if n)
        if added:
            yield emit("answer_delta", {"text": "\n\n" + added})
            final_answer = final_answer.model_copy(
                update={"answer": health_safety.with_caveat(final_answer.answer, added)}
            )
    state.timings_ms["answer"] = int((time.monotonic() - answer_started) * 1000)
    state.timings_ms["total"] = int((time.monotonic() - started) * 1000)

    yield emit(
        "citations",
        {
            "citations": [c.model_dump() for c in final_answer.citations],
            "confidence": final_answer.confidence,
            "follow_up_suggestions": follow_ups or None,
        },
    )
    yield emit(
        "step",
        steps.finish(
            answer_step.id,
            title="Answer written",
            detail=(
                f"{len(final_answer.citations)} citations"
                if final_answer.citations
                else None
            ),
            data={"citations": len(final_answer.citations)},
        ).model_dump(),
    )

    conversation_thread_id = request.qa_thread_id or str(uuid.uuid4())

    response = QAResponse(
        question=effective_question,
        mode=request.mode,
        primary_answer=final_answer,
        secondary_answer=None,
        dual_answer_feedback=None,
        retrieved_sources=state.retrieved_sources() if effective_rag else [],
        follow_up_suggestions=follow_ups or None,
        generated_at=datetime.now().isoformat(),
        cache_hit=False,
        request_id=request_id,
        qa_thread_id=conversation_thread_id,
        needs_clarification=False,
        clarification=None,
        user_context=user_context,
        reasoning_steps=steps.snapshot(),
        # What the thread carries forward, made visible so the user can see
        # (and trust) that follow-ups build on this exchange.
        conversation_context=ConversationContext(
            summary=conversation_summary,
            notes=_merged_notes(prior_notes, state.notes),
            turn_count=len(conversation_state["turns"]) + 1,
        ),
        # Only a claim check carries a verdict; an ordinary question never
        # does, whatever its trailer said.
        claim_verdict=(
            ClaimVerdict(verdict=claim_verdict_value)
            if request.intent == "claim_check" and claim_verdict_value
            else None
        ),
    )

    # Memory nudges ride the done payload; best-effort, never blocks.
    response.memory_suggestions = await _memory_suggestions(request)

    # Research notes persist on the thread so a follow-up question's planner
    # starts from what this run already found.
    if state.notes:
        await asyncio.to_thread(
            _store_notes, service, conversation_thread_id, prior_notes, state.notes
        )

    from services.qa_service import TTL_QA_RESPONSE

    # Only the user-independent part of a complete answer is shared: no
    # thread, summary, context or nudges, never a model failure, and never an
    # answer shaped by a prior conversation.
    if not carries_prior_conversation and service.answer_is_cacheable(final_event):
        await asyncio.to_thread(
            service.cache_manager.set,
            cache_key,
            service.cacheable_payload(response),
            TTL_QA_RESPONSE,
        )

    _spawn_background(
        asyncio.to_thread(
            service._update_conversation_summary,
            thread_id=conversation_thread_id,
            previous_summary=conversation_summary,
            question=effective_question,
            answer_text=final_answer.answer or "",
            language=request.language,
            trace_context=trace_context,
        )
    )

    persist_request = request.model_copy(
        update={
            "question": effective_question,
            "retriever": effective_retriever,
        }
    )
    await service._persist_request(
        persist_request,
        response,
        effective_model,
        effective_rag,
        None,
        pipeline_meta={**state.pipeline_meta(), "safety": safety.as_meta()},
    )
    if request.qa_thread_id and request.clarification_response:
        await asyncio.to_thread(service._clear_qa_thread, request.qa_thread_id)

    yield emit("done", response.model_dump())
