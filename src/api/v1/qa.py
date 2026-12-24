"""Q&A API endpoints for non-contextual question answering."""
import asyncio
import logging
from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
from typing import Optional

from config import config

from models.qa import (
    QARequest,
    QAResponse,
    QAFeedbackRequest,
    QAFeedbackResponse,
    QAFeedbackListResponse,
    QARequestDetail,
    QARequestListResponse,
    MemoryDecisionRequest,
    MemoryDecisionResponse,
    MemorySuggestion,
    QARuntimeInfo,
    SimpleNutriQuestionsResponse,
    TipsOfTheDayResponse,
    DailyQuizResponse,
    AVAILABLE_GROQ_MODELS,
    DEFAULT_GROQ_MODEL,
)
from services.qa_service import QAService
from services.qa_review_service import QA_REVIEW_SERVICE
from services.memory_service import MEMORY_SERVICE
import access
from exceptions import GatewayTimeoutError, InvalidError, InternalError, NotFoundError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/qa", tags=["Question Answering"])


# Tips, quiz and starter questions take several model calls per generation.
# They run on their own small pool, so a burst of them cannot take the worker
# threads Q&A needs (FS-9).
_LEARN_EXECUTOR = None


async def _run_learn(fn, **kwargs):
    import concurrent.futures
    import contextvars

    global _LEARN_EXECUTOR
    if _LEARN_EXECUTOR is None:
        _LEARN_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(int(config.settings.get("LEARN_THREADPOOL_WORKERS", 4)), 1),
            thread_name_prefix="learn",
        )
    ctx = contextvars.copy_context()  # the verified identity rides along
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_LEARN_EXECUTOR, lambda: ctx.run(fn, **kwargs))


def _bound(request: QARequest) -> QARequest:
    """The request acting only as the caller the gateway vouched for.

    A no-op until identity assertions are on; then user_id and member_id come
    from the assertion, and a body naming someone else is refused (403).
    """
    user_id, member_id = access.bind_subject(request.user_id, request.member_id)
    if (user_id, member_id) == (request.user_id, request.member_id):
        return request
    return request.model_copy(update={"user_id": user_id, "member_id": member_id})

# One switch, read in one place (config.py, default off). This used to read
# the environment itself with a default of "true", so the code default and the
# config default disagreed.
qa_service = QAService(cache_enabled=bool(config.settings["CACHE_ENABLED"]))


@router.post("/ask", response_model=QAResponse)
async def ask_question(request: QARequest):
    """
    Ask a food science question and get a concise, cited answer.

    **Simple Mode (default):**
    Automatically retrieves relevant sources via semantic search
    and generates a citation-backed answer.

    **Advanced Mode:**
    Allows selecting a specific LLM model and toggling RAG on/off
    for comparison purposes.

    **Dual-Answer A/B Testing:**
    ~15-20% of simple-mode requests will return two answers generated
    with different approaches. Submit feedback via POST /qa/feedback.

    **Example Request (simple):**
    ```json
    {
        "question": "What are the health benefits of fermented foods?",
        "top_k": 5,
        "expertise_level": "intermediate"
    }
    ```

    **Example Request (advanced):**
    ```json
    {
        "question": "What are the health benefits of fermented foods?",
        "mode": "advanced",
        "model": "openai/gpt-oss-20b",
        "rag_enabled": false,
        "expertise_level": "expert"
    }
    ```
    """
    request = _bound(request)
    try:
        # Never the question text: it is health information, and this line is
        # joined to an identity by its request id.
        logger.info(
            "QA request: mode=%s, question_chars=%d",
            request.mode, len(request.question),
        )
        deadline = float(config.settings.get("QA_ANSWER_DEADLINE_SECONDS", 240) or 0)
        try:
            result = await asyncio.wait_for(
                qa_service.answer_question(request), timeout=deadline or None
            )
        except asyncio.TimeoutError:
            logger.error("qa.answer_deadline", extra={"deadline_seconds": deadline})
            raise GatewayTimeoutError(
                detail="The answer took too long. Please try again.",
                extra={"cause": "Timeout"},
            ) from None

        # Consent nudges: durable preferences phrased inside the question
        # ("I love lentils — enough protein?") become suggestions the user
        # answers via POST /qa/memory. Best-effort and off the event loop —
        # a failed nudge must never break an answered question. The agentic
        # pipeline computes them itself; only fill in when absent (legacy).
        if (
            request.member_id
            and not result.needs_clarification
            and result.memory_suggestions is None
        ):
            try:
                suggestions = await asyncio.to_thread(
                    MEMORY_SERVICE.suggest, request.member_id, request.question
                )
                if suggestions:
                    result.memory_suggestions = [
                        MemorySuggestion(**s) for s in suggestions
                    ]
            except Exception as e:
                logger.warning("Memory suggestion skipped: %s", e)

        return result
    except (InvalidError, GatewayTimeoutError):
        raise
    except Exception as e:
        logger.error("Error in ask_question: %s", e, exc_info=True)
        raise InternalError(
            detail="Error generating answer. Please try again.",
            extra={"cause": e.__class__.__name__},
        )


@router.post("/ask/stream")
async def ask_question_stream(request: QARequest):
    """
    Ask a question and receive the pipeline's reasoning as Server-Sent Events.

    The stream narrates every stage of the agentic pipeline and delivers the
    answer token by token:

    - `stage.start`, `stage.plan` (sub-questions with rationales),
      `stage.search_started` / `stage.search_results` per search,
      `stage.rerank`, `stage.notes` (research notes), `stage.evaluate`,
      `stage.repair`, `stage.cache`
    - `answer_started`, then incremental `answer_delta` events
    - `citations` with validated quotes
    - terminal: `done` (full QAResponse payload), or `clarification`
      (re-POST with `qa_thread_id` + `clarification_response`, exactly the
      non-streaming round-trip), or `error`

    Every event's data carries `request_id` and a monotonic `seq`. Comment
    frames (`: keep-alive`) are sent during quiet stretches.
    """
    from services.qa_pipeline.streaming import sse_frames

    request = _bound(request)
    logger.info(
        "QA stream request: mode=%s, question_chars=%d",
        request.mode, len(request.question),
    )

    # Validate before the stream starts so a bad request is still a 400,
    # not an error event on a 200 response.
    qa_service._validate_request(request)

    heartbeat_seconds = int(
        config.settings.get("QA_STREAM_HEARTBEAT_SECONDS", 15)
    )
    deadline_seconds = float(
        config.settings.get("QA_ANSWER_DEADLINE_SECONDS", 240) or 0
    ) or None

    # The pipeline runs as its own task feeding a queue; only the read of the
    # queue is timed, so a quiet stretch sends a keep-alive and never cancels
    # the pipeline (see services/qa_pipeline/streaming.py). The stream always
    # ends with done / clarification / error, and a client that goes away
    # cancels the pipeline and the model calls it was waiting on.
    return StreamingResponse(
        sse_frames(
            lambda: qa_service.run_pipeline(request),
            heartbeat_seconds=heartbeat_seconds,
            deadline_seconds=deadline_seconds,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Tell nginx-style proxies not to buffer the stream.
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/memory", response_model=MemoryDecisionResponse)
async def decide_memory(request: MemoryDecisionRequest):
    """Apply or decline a memory nudge from a QA turn.

    Acceptance writes the preference to the shared member profile with
    ``source: "foodscholar"`` provenance; a decline is recorded in
    ``memory_optouts`` so neither FoodScholar nor FoodChat re-asks.
    """
    member_id = access.require_member(request.member_id)
    try:
        applied = await asyncio.to_thread(
            MEMORY_SERVICE.decide,
            member_id,
            request.suggestion.kind,
            request.suggestion.value,
            request.decision,
            # Stored with the memory as its provenance: bounded.
            (request.suggestion.source_text or "")[:500],
        )
        return MemoryDecisionResponse(applied=applied, decision=request.decision)
    except ValueError as e:
        raise InvalidError(detail=str(e))
    except Exception as e:
        logger.error("Error in decide_memory: %s", e, exc_info=True)
        raise InternalError(
            detail="Error recording your choice. Please try again.",
            extra={"cause": e.__class__.__name__},
        )


# ---------------------------------------------------------------- review ----
#
# The read side of the two tables this service has been filling since they were
# added. There was no GET for either, so the questions people asked and the
# feedback they left could only be seen from a psql session — which is why no
# expert has ever reviewed them.
#
# Unauthenticated here, like every other route in this service: the gateway is
# the security perimeter and exposes these behind `auth("admin,expert")`.


@router.get("/requests", response_model=QARequestListResponse)
async def list_qa_requests(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    user_id: Optional[str] = Query(None, description="Keycloak subject"),
    member_id: Optional[str] = Query(None),
    correlation_id: Optional[str] = Query(
        None,
        description=(
            "The gateway's X-Request-Id. The only way to attribute a question "
            "asked inside a FoodChat turn, which arrives with no subject."
        ),
    ),
    language: Optional[str] = Query(None),
    mode: Optional[str] = Query(None),
    search: Optional[str] = Query(None, description="Case-insensitive substring of the question"),
    has_feedback: Optional[bool] = Query(None),
    negative_only: bool = Query(False, description="Only answers somebody marked unhelpful"),
):
    """Questions that were asked, newest first, with their feedback counts."""
    try:
        return await QA_REVIEW_SERVICE.list_requests(
            limit=limit,
            offset=offset,
            user_id=user_id,
            member_id=member_id,
            correlation_id=correlation_id,
            language=language,
            mode=mode,
            search=search,
            has_feedback=has_feedback,
            negative_only=negative_only,
        )
    except Exception as e:
        logger.error("Error listing QA requests: %s", e, exc_info=True)
        raise InternalError(
            detail="Error listing questions.", extra={"cause": e.__class__.__name__}
        )


@router.get("/requests/{request_id}", response_model=QARequestDetail)
async def get_qa_request(request_id: str):
    """One question with its answers, sources, pipeline trace and feedback."""
    try:
        detail = await QA_REVIEW_SERVICE.get_request(request_id)
    except Exception as e:
        logger.error("Error loading QA request %s: %s", request_id, e, exc_info=True)
        raise InternalError(
            detail="Error loading question.", extra={"cause": e.__class__.__name__}
        )
    if detail is None:
        # 404, not 400: the request was well-formed, the thing is not there.
        raise NotFoundError(detail=f"No QA request '{request_id}'")
    return detail


@router.get("/feedback/list", response_model=QAFeedbackListResponse)
async def list_qa_feedback(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    negative_only: bool = Query(False),
    user_id: Optional[str] = Query(None),
):
    """Feedback received, newest first, each with the question it is about.

    Mounted at `/feedback/list` rather than `/feedback` because the POST that
    submits feedback already owns that path, and giving one path two meanings
    is how a client ends up reading when it meant to write.
    """
    try:
        return await QA_REVIEW_SERVICE.list_feedback(
            limit=limit, offset=offset, negative_only=negative_only, user_id=user_id
        )
    except Exception as e:
        logger.error("Error listing QA feedback: %s", e, exc_info=True)
        raise InternalError(
            detail="Error listing feedback.", extra={"cause": e.__class__.__name__}
        )


@router.post("/feedback", response_model=QAFeedbackResponse)
async def submit_feedback(request: QAFeedbackRequest):
    """
    Submit feedback on a QA answer.

    Use `request_id` from `/qa/ask` and provide either:
    - `preferred_answer` for dual-answer A/B preference, and/or
    - `helpfulness` for general answer quality feedback.

    **Example (dual-answer A/B):**
    ```json
    {
        "request_id": "550e8400-e29b-41d4-a716-446655440000",
        "preferred_answer": "a",
        "reason": "More detailed citations"
    }
    ```

    **Example (single-answer/general):**
    ```json
    {
        "request_id": "550e8400-e29b-41d4-a716-446655440000",
        "helpfulness": "helpful",
        "target_answer": "primary",
        "reason": "Clear and actionable"
    }
    ```
    """
    user_id, member_id = access.bind_subject(request.user_id, request.member_id)
    if (user_id, member_id) != (request.user_id, request.member_id):
        request = request.model_copy(update={"user_id": user_id, "member_id": member_id})
    try:
        result = await qa_service.submit_feedback(request)
        return result
    except Exception as e:
        logger.error("Error submitting feedback: %s", e, exc_info=True)
        raise InternalError(
            detail="Error recording feedback.",
            extra={"cause": e.__class__.__name__},
        )


@router.get("/models")
async def list_available_models():
    """
    List available Groq models for advanced mode.

    Returns the list of models that can be passed in the `model` field
    when using `mode: "advanced"`.
    """
    return {
        "available_models": AVAILABLE_GROQ_MODELS,
        "default_model": DEFAULT_GROQ_MODEL,
    }


@router.get("/runtime-info", response_model=QARuntimeInfo)
async def get_runtime_info():
    """
    What a benchmark run records so its scores can be compared.

    Ranking weights, models and Langfuse prompts all change answers without a
    code change, so two runs are only comparable when this snapshot matches.
    Prompt versions are those this process last *served*: a prompt not used
    since startup is absent, so take a snapshot after a run as well as before.
    """
    return qa_service.runtime_info()


@router.get("/questions", response_model=SimpleNutriQuestionsResponse)
async def get_simple_nutri_questions(
    language: str = Query(
        default="en",
        description="Language for the starter questions (ISO 639-1 code, e.g. 'en', 'sl').",
    ),
):
    """Get 4 simple starter nutrition questions cached for 30 minutes."""
    try:
        # In a worker thread: generation calls a model, and a blocking call
        # here would freeze every other request (Q&A streams included).
        return await _run_learn(qa_service.get_simple_nutri_questions, language=language)
    except Exception as e:
        logger.error("Error getting starter nutrition questions: %s", e, exc_info=True)
        raise InternalError(
            detail="Error generating starter questions. Please try again.",
            extra={"cause": e.__class__.__name__},
        )


@router.get("/tips", response_model=TipsOfTheDayResponse)
async def get_tips_of_the_day(
    member_id: Optional[str] = Query(
        default=None,
        description=(
            "Optional WiseFood member id. When the member's profile has "
            "accumulated preferences, tips are biased toward their context "
            "and never mention their allergens/dislikes; otherwise generic."
        ),
    ),
    language: str = Query(
        default="en",
        description="Language for the tips (ISO 639-1 code, e.g. 'en', 'hu', 'sl').",
    ),
):
    """Get 2 did_you_know facts and 2 tips, cached for 30 minutes."""
    # Personalisation reads the member's profile with FoodScholar's service
    # account, so the member must be the one the gateway vouched for.
    _, member_id = access.bind_subject(member_id=member_id)
    try:
        # In a worker thread: generating the day's tips takes several model
        # calls, and calling it directly froze the whole server meanwhile, so
        # Q&A streams started during it hung until the client gave up.
        return await _run_learn(
            qa_service.get_tips_of_the_day, member_id=member_id, language=language
        )
    except Exception as e:
        logger.error("Error getting nutrition tips of the day: %s", e, exc_info=True)
        raise InternalError(
            detail="Error generating tips of the day. Please try again.",
            extra={"cause": e.__class__.__name__},
        )


@router.get("/quiz", response_model=DailyQuizResponse)
async def get_daily_quiz(
    member_id: Optional[str] = Query(
        default=None,
        description=(
            "Optional WiseFood member id. Biases the sources toward the "
            "member's topics and drops questions that mention their "
            "allergens/dislikes, exactly as for the tips."
        ),
    ),
    language: str = Query(
        default="en",
        description="Language of the quiz (ISO 639-1 code, e.g. 'en', 'hu', 'sl').",
    ),
    count: int = Query(
        default=3,
        description="How many questions (clamped to 1-5).",
    ),
):
    """Today's quiz: grounded multiple-choice questions, cached for the day.

    Each question comes with the source it was written from (same `evidence`
    shape as the tips). Returns an empty list, not an error, when no valid
    question could be generated.
    """
    _, member_id = access.bind_subject(member_id=member_id)
    try:
        return await _run_learn(
            qa_service.get_daily_quiz,
            member_id=member_id,
            language=language,
            count=count,
        )
    except Exception as e:
        logger.error("Error getting the daily quiz: %s", e, exc_info=True)
        raise InternalError(
            detail="Error generating the daily quiz. Please try again.",
            extra={"cause": e.__class__.__name__},
        )


@router.delete("/cache/clear")
async def clear_qa_cache(
    pattern: Optional[str] = Query(
        default="qa:*",
        description="Cache key pattern to clear",
    )
):
    """Clear cached Q&A responses.

    Only Q&A answer keys: the pattern must be ``qa:*`` or ``qa:<hash>``. It used
    to be any Redis pattern, run through KEYS, on a Redis that also holds
    sessions and job queues.
    """
    from utilities.cache import is_safe_cache_pattern

    if not is_safe_cache_pattern(pattern, "qa:"):
        raise InvalidError(detail="pattern must be 'qa:*' or 'qa:<hash>'")
    try:
        cleared = await asyncio.to_thread(
            qa_service.cache_manager.clear_pattern, pattern, prefix="qa:"
        )
        return {
            "message": "Cache cleared successfully",
            "pattern": pattern,
            "entries_cleared": cleared,
        }
    except Exception as e:
        logger.error("Error clearing QA cache: %s", e, exc_info=True)
        raise InternalError(detail="Error clearing cache.")
