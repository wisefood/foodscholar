"""Q&A service for non-contextual question answering."""
import asyncio
import json
import logging
import random
import re
import time
import uuid

import obs_context
import wf_telemetry
from contextlib import suppress
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

_TIP_PASSAGE_MAX_CHARS = 320
_TIP_PASSAGE_MIN_CHARS = 60

try:
    import json5  # type: ignore
except Exception:  # pragma: no cover
    json5 = None

from models.qa import (
    QARequest,
    QAResponse,
    QAAnswer,
    RetrievedSource,
    QAClarifierSafetyPlan,
    ClarificationOption,
    ClarificationRequest,
    QAUserContext,
    DualAnswerFeedback,
    QAFeedbackRequest,
    QAFeedbackResponse,
    SimpleNutriQuestionsResponse,
    TipsOfTheDayResponse,
    DailyQuizResponse,
    QuizItem,
    QARuntimeInfo,
    AVAILABLE_GROQ_MODELS,
    DEFAULT_GROQ_MODEL,
)
from backend.elastic import ELASTIC_CLIENT
from backend.groq import GROQ_CHAT
from backend.langfuse import build_trace_config, langfuse_enabled
from backend.model_output import normalize_model_text
from config import config
from backend.prompts import (
    QA_STARTER_QUESTIONS,
    QA_TIPS_FROM_GUIDELINES,
    QA_TIPS_FROM_ARTICLES,
    QA_TIP_REWRITE,
    QA_CONVERSATION_SUMMARY,
    QA_DAILY_QUIZ,
    served_prompt_versions,
)
from services.daily_quiz import (
    QUIZ_COUNT_DEFAULT,
    build_quiz_source_context,
    clamp_quiz_count,
    validate_quiz_items,
)
from services.learn_sources import (
    APPLIES_TO_NOTE,
    balanced_order,
    blend,
    dedupe,
    guideline_age_window,
    guideline_applies_to,
    read_recent_sources,
    remember_sources,
)


def _request_trace_context(request: "QARequest") -> Dict[str, Optional[str]]:
    """Derive Langfuse trace context (session + user) from a QA request.

    ``qa_thread_id`` is the short-horizon conversational thread, so it doubles as
    the Langfuse session id; ``user_id`` (falling back to ``member_id``) attributes
    the trace to a user. Only opaque identifiers are surfaced — never PII.
    """
    return {
        "session_id": request.qa_thread_id,
        "user_id": request.user_id or request.member_id,
    }
from services.article_policy import (
    article_filter_query,
    filter_and_rank,
    is_expert_audience,
)
from services.qa_retrievers import (
    QARetrieverAdapters,
    RetrievalResult,
    GUIDELINE_SOURCE_EXCLUDES,
    guideline_base_query,
    guideline_context_should_clauses,
    guideline_tip_pool_query,
)
from utilities.cache import CacheManager
from utilities.ttl_map import TTLMap
from utilities.languages import normalize_language
from exceptions import InvalidError

logger = logging.getLogger(__name__)

# The `rag` retriever's query embedder; its 384 dims must match ES_DIM.
QA_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TTL_QA_RESPONSE = 86400  # 1 day
TTL_QA_FEEDBACK = 2592000  # 30 days
TTL_QA_CLARIFICATION_THREAD = 1800  # 30 minutes
# A day, not an hour: a conversation the user resumes after lunch or the next
# morning should still know itself. The UI persists the thread id just as long.
TTL_QA_CONVERSATION = 86400
# Who a thread belongs to. As long as the conversation it names.
TTL_QA_THREAD_OWNER = TTL_QA_CONVERSATION
# How many recent exchanges travel verbatim alongside the compacted summary
# (sliding window: full fidelity for what was just said, compaction for the rest).
QA_CONVERSATION_VERBATIM_TURNS = 2
QA_CONVERSATION_TURN_ANSWER_CHARS = 1500
TTL_SIMPLE_NUTRI_QUESTIONS = 1800  # 30 minutes
TTL_TIPS_OF_THE_DAY = 1800  # 30 minutes
# The daily quiz key carries the UTC day, so a new day is a new key; the TTL
# only bounds how long a day's entry lingers.
TTL_DAILY_QUIZ = 86400
QUIZ_SOURCE_POOL_SIZE = 16
QUIZ_SOURCE_LIMIT = 10
MAX_QUIZ_GEN_ATTEMPTS = 2
TIP_GROUNDING_TOP_K = 3
TIP_SOURCE_ARTICLE_POOL_SIZE = 10
TIP_SOURCE_ARTICLE_MIN_ABSTRACT_CHARS = 40
TIP_SOURCE_GUIDELINE_POOL_SIZE = 24
TIP_SOURCE_GUIDELINE_MIN_RULE_CHARS = 12
TIP_SOURCE_TOPIC_QUERIES = [
    "fruit vegetables daily intake healthy eating",
    "whole grains bread rice pasta dietary guidance",
    "water drinks sugar beverages hydration guideline",
    "fish eggs legumes beans protein foods guideline",
    "milk dairy calcium dietary guide",
    "salt sodium limit food guide",
    "saturated fat oils spreads dietary guidance",
    "red meat processed meat weekly intake guideline",
    "breakfast cereals fiber wholegrain guideline",
    "snacks sweets alcohol moderation dietary guide",
]
QA_GUIDELINE_RAG_TOP_K_MAX = 5
MAX_TIP_REGEN_ATTEMPTS = 3
MAX_SIMPLE_QUESTION_REGEN_ATTEMPTS = 3
REGION_LABELS = {
    "EU": "European Union",
    "GR": "Greece",
    "HU": "Hungary",
    "SI": "Slovenia",
    "UK": "United Kingdom",
    "US": "United States",
}
TIPS_OF_THE_DAY_TIPS_COUNT = 2
TIPS_OF_THE_DAY_DID_YOU_KNOW_COUNT = 2
SIMPLE_NUTRI_QUESTION_MODEL = config.settings["QA_UTILITY_MODEL"]
SIMPLE_QUESTION_BLOCKED_TERMS = [
    "do you",
    "what's your",
    "what is your",
    "your ",
    "go-to",
    "meal plan",
    "meal-planning",
    "plan meals",
    "lunch",
    "dinner",
    "breakfast",
    "snack",
    "recipe",
    "menu",
    "prep in",
    "prepare in",
    "what should i eat",
    "what to eat",
]
ANIMAL_EVIDENCE_TERMS = [
    "animal",
    "animals",
    "animal study",
    "animal studies",
    "animal model",
    "mouse",
    "mice",
    "dogs",
    "cats",
    "mouse model",
    "rat",
    "rats",
    "murine",
    "rodent",
    "zebrafish",
    "drosophila",
    "canine",
    "dog model",
    "pig model",
    "rabbit",
    "preclinical",
    "in vivo",
]
HUMAN_EVIDENCE_TERMS = [
    "human", "humans", "participant", "participants", "patient", "patients", "adult",
    "adults", "clinical trial", "randomized", "rct", "cohort", "meta-analysis",
    "systematic review", "cross-sectional", "observational study",
]


def _compile_term_patterns(terms: List[str]) -> List[re.Pattern]:
    return [
        re.compile(r"\b" + re.escape(term.lower()) + r"\b")
        for term in terms
        if isinstance(term, str) and term.strip()
    ]


_ANIMAL_TERM_PATTERNS = _compile_term_patterns(ANIMAL_EVIDENCE_TERMS)
_HUMAN_TERM_PATTERNS = _compile_term_patterns(HUMAN_EVIDENCE_TERMS)


AMBIGUITY_KEYWORDS = [
    "better", "worse", "should", "recommend", "best", "opinion",
    "compared", "versus", "vs", "controversial", "debate",
    "safe", "dangerous", "risk", "healthy", "unhealthy",
]

DUAL_ANSWER_STRATEGIES = [
    ("model_comparison", {}, {"model": config.settings["QA_FAST_MODEL"]}),
    ("temperature_variation", {"temperature": 0.3}, {"temperature": 0.7}),
    ("top_k_variation", {"top_k": 5}, {"top_k": 10}),
]


#: The product surface this service reports activity under.
APP_NAME = "foodscholar"


class QAService:
    """Service for non-contextual Q&A with optional RAG."""

    INDEX_NAME = "articles"
    GUIDELINES_INDEX_NAME = "guidelines"

    def __init__(self, cache_enabled: bool = True):
        # Cached answers, switched by CACHE_ENABLED (off in production).
        self.cache_manager = CacheManager(enabled=cache_enabled)
        # Thread state is not a cache: pending clarifications, the running
        # summary with recent turns, and research notes are what a follow-up
        # question is answered from. It lived on cache_manager until a
        # production CACHE_ENABLED=false silently cost every follow-up its
        # context, so it is always on, whatever that flag says.
        self.thread_store = CacheManager(enabled=True)
        # Consecutive failures to persist a question. Reset on the first
        # success, so a non-zero value means "right now", not "ever".
        self._persist_failures = 0
        self._embedder = None
        self._simple_question_llm = None
        self._conversation_summary_llm = None
        self._simple_question_redis = None
        # Process-local mirrors of Redis state, bounded and expiring (a plain
        # dict here kept every unanswered clarification forever).
        self._qa_threads = TTLMap(
            ttl_seconds=TTL_QA_CLARIFICATION_THREAD, max_entries=5000
        )
        self._thread_owners = TTLMap(ttl_seconds=TTL_QA_THREAD_OWNER, max_entries=20000)
        self._retriever_adapters = QARetrieverAdapters(
            embed_query=self._embed_query,
            articles_index=self.INDEX_NAME,
            guidelines_index=self.GUIDELINES_INDEX_NAME,
        )

    @property
    def embedder(self):
        """Lazy-load the sentence-transformers model."""
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(QA_EMBED_MODEL)
            logger.info("Loaded %s embedding model", QA_EMBED_MODEL)
        return self._embedder

    def _embed_query(self, question: str) -> List[float]:
        """Embed a question string into a 384-dim vector."""
        embedding = self.embedder.encode(question, normalize_embeddings=True)
        return embedding.tolist()

    @property
    def simple_question_llm(self):
        """Lazy-load Groq client for starter nutrition question generation."""
        if self._simple_question_llm is None:
            # gpt-oss-20b is a reasoning model: without an explicit token budget
            # and minimal reasoning it spends the completion on hidden reasoning
            # and truncates the JSON payload (~12 items), making it unparseable.
            self._simple_question_llm = GROQ_CHAT.get_client(
                model=SIMPLE_NUTRI_QUESTION_MODEL,
                temperature=0.8,
                max_tokens=2048,
                reasoning_effort="low",
            )
        return self._simple_question_llm

    @property
    def conversation_summary_llm(self):
        """Lazy-load a small Groq client for running conversation summaries."""
        if self._conversation_summary_llm is None:
            self._conversation_summary_llm = GROQ_CHAT.get_client(
                model=SIMPLE_NUTRI_QUESTION_MODEL,
                temperature=0.2,
                max_tokens=512,
                reasoning_effort="low",
            )
        return self._conversation_summary_llm

    @property
    def simple_question_redis(self):
        """Strict Redis client for starter question caching."""
        if self._simple_question_redis is None:
            from backend.redis import RedisClientSingleton

            client = RedisClientSingleton().client
            client.ping()
            self._simple_question_redis = client
        return self._simple_question_redis

    def get_simple_nutri_questions(
        self, language: str = "en", _retry: bool = False
    ) -> SimpleNutriQuestionsResponse:
        """Return 4 starter nutrition questions with strict Redis caching."""
        language = normalize_language(language)
        cache_key = self.cache_manager.generate_cache_key(
            prefix="qa",
            data={
                "type": "simple_nutri_questions",
                "version": 3,
                "count": 4,
                "language": language,
            },
        )

        try:
            cached = self.simple_question_redis.get(cache_key)
            if cached:
                payload = json.loads(cached) if isinstance(cached, str) else cached
                cached_questions = self._normalize_simple_questions(
                    payload.get("questions", []),
                    count=4,
                )
                if len(cached_questions) == 4:
                    payload["questions"] = cached_questions
                    payload["cache_hit"] = True
                    return SimpleNutriQuestionsResponse(**payload)
                logger.warning(
                    "Cached starter questions failed guardrails; regenerating."
                )
        except Exception as e:
            logger.error(
                "Redis read failed for starter questions cache key %s: %s",
                cache_key,
                e,
                exc_info=True,
            )
            raise RuntimeError(
                "Redis is required for starter question caching but is unavailable."
            ) from e

        # One generation per key at a time, within the caller's hourly budget;
        # everyone else waits for that result or gets the static fallback.
        gate = self._learn_gate(cache_key, self._learn_caller(None))
        if gate == "busy" and not _retry and self._wait_for_learn_cache(cache_key):
            return self.get_simple_nutri_questions(language=language, _retry=True)
        if gate != "go":
            return SimpleNutriQuestionsResponse(
                questions=self._generate_fallback_questions(count=4, language=language),
                generated_at=datetime.now().isoformat(),
                cache_hit=False,
            )
        try:
            generated_questions = self._generate_simple_nutri_questions(
                count=4, language=language
            )
            response = SimpleNutriQuestionsResponse(
                questions=generated_questions,
                generated_at=datetime.now().isoformat(),
                cache_hit=False,
            )

            self._persist_simple_questions_generation(
                cache_key=cache_key,
                questions=response.questions,
                generated_at=response.generated_at,
                model=SIMPLE_NUTRI_QUESTION_MODEL,
                count=4,
            )

            try:
                self.simple_question_redis.setex(
                    cache_key,
                    TTL_SIMPLE_NUTRI_QUESTIONS,
                    json.dumps(response.model_dump()),
                )
            except Exception as e:
                logger.error(
                    "Redis write failed for starter questions cache key %s: %s",
                    cache_key,
                    e,
                    exc_info=True,
                )
                raise RuntimeError(
                    "Redis is required for starter question caching but is unavailable."
                ) from e

            return response
        finally:
            self._learn_release(cache_key)

    def get_tips_of_the_day(
        self,
        member_id: Optional[str] = None,
        language: str = "en",
        _retry: bool = False,
    ) -> TipsOfTheDayResponse:
        """Return 2 tips + 2 did-you-know facts with strict Redis caching.

        Generic for everyone by default; when ``member_id`` resolves to a
        profile with accumulated preferences (likes, diets, standing seeds),
        the guideline source pool is biased toward those topics and tips that
        mention the member's allergens/dislikes are dropped. Members without
        profile signal share the global generic cache entry.
        """
        tips_count = TIPS_OF_THE_DAY_TIPS_COUNT
        did_you_know_count = TIPS_OF_THE_DAY_DID_YOU_KNOW_COUNT
        # One of the four interface languages: any other value used to be its
        # own cache key, so varying it forced a fresh generation every call.
        language = normalize_language(language)
        member_context = self._tip_member_context(member_id)
        cache_data = {
            "type": "tips_of_the_day",
            # v7: items are generated in `language`, so a v6 entry holds
            # English text under a key that no longer implies English.
            # v8: rules carry who they are for, and the pool is balanced
            # across guides and journals; a v7 entry may state a group's
            # amount as everyone's.
            "version": 8,
            "tips_count": tips_count,
            "did_you_know_count": did_you_know_count,
            # Part of the key, not just the prompt: the cache is shared across
            # every reader, and a 30-minute entry generated for one locale
            # would otherwise be served to all the others.
            "language": language,
        }
        if member_context:
            # Personalized entries are cached per topic/avoid fingerprint —
            # same profile → same key, so the daily-seed stability holds.
            cache_data["member_topics"] = member_context["topics"]
            cache_data["member_avoid"] = member_context["avoid"]
        cache_key = self.cache_manager.generate_cache_key(
            prefix="qa",
            data=cache_data,
        )

        try:
            cached = self.simple_question_redis.get(cache_key)
            if cached:
                payload = json.loads(cached) if isinstance(cached, str) else cached
                payload = self._normalize_tips_payload(
                    payload,
                    tips_count=tips_count,
                    did_you_know_count=did_you_know_count,
                    language=language,
                )
                if self._is_tips_payload_appropriate(
                    payload,
                    tips_count=tips_count,
                    did_you_know_count=did_you_know_count,
                ):
                    did_you_know_detail, tips_detail = self._normalize_tip_details(
                        payload,
                        tips_count=tips_count,
                        did_you_know_count=did_you_know_count,
                        language=language,
                    )
                    payload["did_you_know_detail"] = did_you_know_detail
                    payload["tips_detail"] = tips_detail
                    payload["cache_hit"] = True
                    return TipsOfTheDayResponse(**payload)
                logger.warning(
                    "Cached tips payload failed guardrails; regenerating content."
                )
        except Exception as e:
            logger.error(
                "Redis read failed for tips cache key %s: %s",
                cache_key,
                e,
                exc_info=True,
            )
            raise RuntimeError(
                "Redis is required for tips caching but is unavailable."
            ) from e

        # One generation per key at a time (no stampede at every expiry), and
        # at most QA_LEARN_GENERATIONS_PER_HOUR generations per caller: a
        # request over either limit waits for the running generation or gets
        # the static tips, uncached and without a database row.
        gate = self._learn_gate(cache_key, self._learn_caller(member_id))
        if gate == "busy" and not _retry and self._wait_for_learn_cache(cache_key):
            return self.get_tips_of_the_day(
                member_id=member_id, language=language, _retry=True
            )
        if gate != "go":
            return self._fallback_tips_response(
                tips_count=tips_count,
                did_you_know_count=did_you_know_count,
                language=language,
            )
        try:
            generated_payload = self._generate_tips_of_the_day(
                tips_count=tips_count,
                did_you_know_count=did_you_know_count,
                member_context=member_context,
                language=language,
            )
            generated_payload = self._normalize_tips_payload(
                generated_payload,
                tips_count=tips_count,
                did_you_know_count=did_you_know_count,
                language=language,
            )
            did_you_know_detail, tips_detail = self._normalize_tip_details(
                generated_payload,
                tips_count=tips_count,
                did_you_know_count=did_you_know_count,
                language=language,
            )
            response = TipsOfTheDayResponse(
                did_you_know=generated_payload["did_you_know"],
                tips=generated_payload["tips"],
                did_you_know_detail=did_you_know_detail,
                tips_detail=tips_detail,
                generated_at=datetime.now().isoformat(),
                cache_hit=False,
            )

            self._persist_tips_generation(
                cache_key=cache_key,
                tips=response.tips,
                did_you_know=response.did_you_know,
                tips_detail=[d.model_dump() for d in response.tips_detail],
                did_you_know_detail=[d.model_dump() for d in response.did_you_know_detail],
                generated_at=response.generated_at,
                model=SIMPLE_NUTRI_QUESTION_MODEL,
                tips_count=tips_count,
                did_you_know_count=did_you_know_count,
            )

            try:
                self.simple_question_redis.setex(
                    cache_key,
                    TTL_TIPS_OF_THE_DAY,
                    json.dumps(response.model_dump()),
                )
            except Exception as e:
                logger.error(
                    "Redis write failed for tips cache key %s: %s",
                    cache_key,
                    e,
                    exc_info=True,
                )
                raise RuntimeError(
                    "Redis is required for tips caching but is unavailable."
                ) from e

            return response
        finally:
            self._learn_release(cache_key)

    def get_daily_quiz(
        self,
        member_id: Optional[str] = None,
        language: str = "en",
        count: int = QUIZ_COUNT_DEFAULT,
        _retry: bool = False,
    ) -> DailyQuizResponse:
        """A few grounded multiple-choice questions, the same all day.

        Sources are sampled the way the tips of the day are (guideline rules
        first, articles to top up), biased toward a member's topics when the
        profile has some, and never mentioning their allergens or dislikes.
        Cached per UTC day, language, count and member fingerprint. Unlike
        tips, Redis is a convenience here: without it the quiz is generated
        per request. When nothing valid comes back the list is empty, not an
        error, so the reader's page can fall back to its own questions.
        """
        count = clamp_quiz_count(count)
        language = normalize_language(language)
        member_context = self._tip_member_context(member_id)
        cache_data: Dict[str, Any] = {
            "type": "daily_quiz",
            # v2: questions name the group a rule is for (a v1 entry asked
            # about a 1-4 year old's portion as if it were everyone's).
            "version": 2,
            "day": datetime.now(timezone.utc).strftime("%Y%m%d"),
            "count": count,
            "language": language,
        }
        if member_context:
            cache_data["member_topics"] = member_context["topics"]
            cache_data["member_avoid"] = member_context["avoid"]
        cache_key = self.cache_manager.generate_cache_key(prefix="qa", data=cache_data)

        try:
            cached = self.simple_question_redis.get(cache_key)
            if cached:
                payload = json.loads(cached) if isinstance(cached, (str, bytes)) else cached
                payload["cache_hit"] = True
                return DailyQuizResponse(**payload)
        except Exception as e:
            logger.warning("Daily quiz cache read failed for %s: %s", cache_key, e)

        gate = self._learn_gate(cache_key, self._learn_caller(member_id))
        if gate == "busy" and not _retry and self._wait_for_learn_cache(cache_key):
            return self.get_daily_quiz(
                member_id=member_id, language=language, count=count, _retry=True
            )
        if gate != "go":
            # Empty, not an error: the reader's page falls back to its own.
            return DailyQuizResponse(
                questions=[], generated_at=datetime.now().isoformat(), cache_hit=False
            )
        try:
            questions = self._generate_daily_quiz(
                count=count, member_context=member_context, language=language
            )
            response = DailyQuizResponse(
                questions=[QuizItem(**q) for q in questions],
                generated_at=datetime.now().isoformat(),
                cache_hit=False,
            )
            if response.questions:
                # Today's sources go to the back of the queue for two weeks.
                self._learn_remember(
                    "quiz", [q.evidence.urn for q in response.questions if q.evidence]
                )
                # An empty quiz is not cached: the next request tries again.
                try:
                    self.simple_question_redis.setex(
                        cache_key, TTL_DAILY_QUIZ, json.dumps(response.model_dump())
                    )
                except Exception as e:
                    logger.warning("Daily quiz cache write failed for %s: %s", cache_key, e)
            return response
        finally:
            self._learn_release(cache_key)

    # ------------------------------------------------- learn generation gate --
    #
    # Tips, the daily quiz and the starter questions each cost several model
    # calls per generation, and every generation also wrote a database row and
    # (tips, quiz) pushed its sources to the back of the shared rotation. Any
    # cache miss generated, concurrent misses all generated, and `language`
    # used to be free text in the key. Language is now normalised; these
    # bound the rest.

    LEARN_LOCK_SECONDS = 120
    LEARN_WAIT_SECONDS = 20.0
    LEARN_WAIT_POLL_SECONDS = 0.5

    @staticmethod
    def _learn_caller(member_id: Optional[str]) -> str:
        """Whose hourly generation budget a request spends."""
        import hashlib

        import identity

        who = identity.current()
        raw = f"user:{who.sub}" if who else (f"member:{member_id}" if member_id else "anonymous")
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _learn_gate(self, cache_key: str, caller: str) -> str:
        """'go' (this request generates, holding the key's lock), 'busy' or 'limited'.

        Fails open ('go') when Redis is unreachable, i.e. exactly the previous
        behaviour; those paths already need Redis for their cache.
        """
        try:
            redis_client = self.simple_question_redis
            if not redis_client.set(
                f"lock:{cache_key}", "1", nx=True, ex=self.LEARN_LOCK_SECONDS
            ):
                return "busy"
            limit = int(config.settings.get("QA_LEARN_GENERATIONS_PER_HOUR", 30) or 0)
            if limit > 0:
                bucket = f"learn_gen:{caller}:{int(time.time() // 3600)}"
                used = int(redis_client.incr(bucket))
                if used == 1:
                    redis_client.expire(bucket, 3700)
                if used > limit:
                    redis_client.delete(f"lock:{cache_key}")
                    logger.warning("learn.generation_budget_exhausted")
                    return "limited"
            return "go"
        except Exception as exc:
            logger.warning("learn.gate_unavailable: %s", exc.__class__.__name__)
            return "go"

    def _learn_release(self, cache_key: str) -> None:
        with suppress(Exception):
            self.simple_question_redis.delete(f"lock:{cache_key}")

    def _wait_for_learn_cache(self, cache_key: str) -> bool:
        """Wait (bounded) for the generation another request is running."""
        deadline = time.monotonic() + self.LEARN_WAIT_SECONDS
        while time.monotonic() < deadline:
            try:
                if self.simple_question_redis.get(cache_key):
                    return True
                if not self.simple_question_redis.get(f"lock:{cache_key}"):
                    return bool(self.simple_question_redis.get(cache_key))
            except Exception:
                return False
            time.sleep(self.LEARN_WAIT_POLL_SECONDS)
        return False

    def _fallback_tips_response(
        self, *, tips_count: int, did_you_know_count: int, language: str
    ) -> TipsOfTheDayResponse:
        payload = self._normalize_tips_payload(
            self._format_tips_payload(
                self._generate_fallback_tips(
                    tips_count=tips_count, did_you_know_count=did_you_know_count
                ),
                tips_count=tips_count,
                did_you_know_count=did_you_know_count,
            ),
            tips_count=tips_count,
            did_you_know_count=did_you_know_count,
            language=language,
        )
        did_you_know_detail, tips_detail = self._normalize_tip_details(
            payload,
            tips_count=tips_count,
            did_you_know_count=did_you_know_count,
            language=language,
        )
        return TipsOfTheDayResponse(
            did_you_know=payload["did_you_know"],
            tips=payload["tips"],
            did_you_know_detail=did_you_know_detail,
            tips_detail=tips_detail,
            generated_at=datetime.now().isoformat(),
            cache_hit=False,
        )

    def _generate_daily_quiz(
        self,
        *,
        count: int,
        member_context: Optional[Dict[str, List[str]]] = None,
        language: str = "en",
    ) -> List[Dict[str, Any]]:
        """Best of a couple of attempts, each from a different source pool."""
        best: List[Dict[str, Any]] = []
        for attempt in range(1, MAX_QUIZ_GEN_ATTEMPTS + 1):
            try:
                items = self._generate_daily_quiz_once(
                    count=count,
                    member_context=member_context,
                    language=language,
                    seed_offset=attempt,
                )
            except Exception as e:
                logger.error(
                    "Daily quiz attempt %d/%d failed: %s",
                    attempt,
                    MAX_QUIZ_GEN_ATTEMPTS,
                    e,
                    exc_info=True,
                )
                continue
            if len(items) > len(best):
                best = items
            if len(best) >= count:
                break
        return best[:count]

    def _quiz_sources(
        self,
        *,
        count: int,
        seed: int,
        member_topics: List[str],
    ) -> List[Dict[str, Any]]:
        """Numbered sources for the quiz prompt: rules and studies, blended.

        Rules come guide by guide, studies journal by journal, and whatever
        was shown on recent days goes last (see services.learn_sources). Each
        rule carries its guide's title and who it applies to.
        """
        pool_size = max(QUIZ_SOURCE_POOL_SIZE, count * 4)
        recent = self._learn_recent("quiz")
        query = (
            " ".join(member_topics)
            if member_topics
            else self._tip_source_query(seed, branch="guidelines")
        )
        guidelines = self._learn_guideline_pool(
            size=pool_size, seed=seed, query=query, recent=recent
        )
        titles = self._guide_titles(guidelines)
        rule_sources: List[Dict[str, Any]] = []
        for guideline in guidelines:
            rule_text = self._extract_guideline_rule_text(guideline)
            if not rule_text:
                continue
            rule_sources.append(
                {
                    "text": rule_text,
                    "guide": titles.get(guideline.get("guide_urn") or "", ""),
                    "applies_to": guideline_applies_to(guideline),
                    "evidence": {
                        # The guideline's own id, as the tips use: it resolves
                        # to the exact guide page the rule came from.
                        "urn": self._guideline_document_urn(guideline),
                        "passage": self._extract_guideline_passage(guideline),
                        "title": guideline.get("title", None),
                        "publication_year": self._guideline_publication_year(guideline),
                        **self._guideline_link_hints(guideline),
                    },
                }
            )

        study_sources: List[Dict[str, Any]] = []
        for article in self._learn_article_pool(
            size=pool_size,
            seed=seed,
            query=self._tip_source_query(seed, branch="articles"),
            recent=recent,
        ):
            abstract = " ".join(
                str(article.get("abstract") or article.get("description") or "").split()
            )
            urn = str(article.get("urn", article.get("_id", "")) or "").strip()
            if not urn or len(abstract) < TIP_SOURCE_ARTICLE_MIN_ABSTRACT_CHARS:
                continue
            year = article.get("publication_year")
            study_sources.append(
                {
                    "text": abstract,
                    "evidence": {
                        "urn": urn,
                        "passage": abstract[:_TIP_PASSAGE_MAX_CHARS].strip(),
                        "title": article.get("title", None),
                        "publication_year": str(year) if year else None,
                        "source_type": "article",
                    },
                }
            )
        # Two rules, then a study: studies take part every day.
        return blend(rule_sources, study_sources, run=2)[:QUIZ_SOURCE_LIMIT]

    # ── Learn source pools (quiz + tips): balanced, broad, not repeating ──

    @staticmethod
    def _learn_today() -> int:
        return datetime.now(timezone.utc).date().toordinal()

    def _learn_redis(self):
        try:
            return self.simple_question_redis
        except Exception:
            return None

    def _learn_recent(self, kind: str) -> Set[str]:
        """Sources of this kind shown in the last two weeks."""
        return read_recent_sources(self._learn_redis(), kind, self._learn_today())

    def _learn_remember(self, kind: str, urns: List[Optional[str]]) -> None:
        remember_sources(self._learn_redis(), kind, urns, self._learn_today())

    def _learn_guideline_pool(
        self, *, size: int, seed: int, query: Optional[str], recent: Set[str]
    ) -> List[Dict[str, Any]]:
        """Rules for the day: half on topic, half from the whole catalogue.

        Unseen first, then one guide at a time in turn, so neither a narrow
        profile nor one large guide decides what everyone sees every day.
        """
        topical = (
            self._get_random_tip_source_guidelines(size=size, seed=seed, query=query)
            if query
            else []
        )
        broad = self._get_random_tip_source_guidelines(
            size=size, seed=seed + 7919, query=None
        )
        pool = dedupe(blend(topical or [], broad or [], run=1), key=self._guideline_document_urn)
        return balanced_order(
            pool,
            key=self._guideline_document_urn,
            group=lambda g: g.get("guide_urn"),
            recent=recent,
            limit=size,
        )

    def _learn_article_pool(
        self, *, size: int, seed: int, query: Optional[str], recent: Set[str]
    ) -> List[Dict[str, Any]]:
        """Studies for the day, the same way: on topic and broad, unseen first,
        one journal at a time in turn."""

        def urn(article: Dict[str, Any]) -> str:
            return str(article.get("urn", article.get("_id", "")) or "").strip()

        topical = (
            self._get_random_tip_source_articles(size=size, seed=seed, query=query)
            if query
            else []
        )
        broad = self._get_random_tip_source_articles(
            size=size, seed=seed + 7919, query=None
        )
        pool = dedupe(blend(topical or [], broad or [], run=1), key=urn)
        return balanced_order(
            pool,
            key=urn,
            group=lambda a: str(a.get("venue") or a.get("journal") or "").strip().lower(),
            recent=recent,
            limit=size,
        )

    def _guide_titles(self, guidelines: List[Dict[str, Any]]) -> Dict[str, str]:
        """Guide titles by guide urn ("Eating guidelines for 1-4 year olds"):
        often the only place a rule's population is written down."""
        cache: Dict[str, str] = self.__dict__.setdefault("_guide_title_cache", {})
        titles: Dict[str, str] = {}
        for guideline in guidelines:
            guide_urn = guideline.get("guide_urn")
            if not isinstance(guide_urn, str) or not guide_urn or guide_urn in titles:
                continue
            if guide_urn not in cache:
                try:
                    guide = ELASTIC_CLIENT.get_entity("guides", guide_urn) or {}
                except Exception:
                    continue  # not cached: the next pool tries again
                cache[guide_urn] = " ".join(str(guide.get("title") or "").split())
            titles[guide_urn] = cache[guide_urn]
        return titles

    def _generate_daily_quiz_once(
        self,
        *,
        count: int,
        member_context: Optional[Dict[str, List[str]]] = None,
        language: str = "en",
        seed_offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """One generation pass: sample sources, ask the model, validate."""
        # A daily seed, offset from the tips' so the quiz is not the tips
        # restated: stable within a day, different the next.
        seed = int(datetime.now(timezone.utc).strftime("%Y%m%d")) + 101 + int(seed_offset or 0)
        member_topics = (member_context or {}).get("topics") or []
        avoid_terms = (member_context or {}).get("avoid") or []
        sources = self._quiz_sources(count=count, seed=seed, member_topics=member_topics)
        if not sources:
            logger.warning("Daily quiz: no sources available.")
            return []

        prompt = QA_DAILY_QUIZ.compile(
            count=count,
            language=language,
            source_context=build_quiz_source_context(sources),
        )
        response = self.simple_question_llm.invoke(
            prompt,
            config=build_trace_config(
                run_name="qa-daily-quiz",
                tags=["qa", "generated-content", "quiz"],
            ),
        )
        parsed = self._parse_tip_candidates_json(response.content)
        items = parsed.get("items") if isinstance(parsed, dict) else parsed
        return validate_quiz_items(
            items,
            sources,
            count=count,
            is_unsafe=lambda text: bool(
                self._violates_tip_safety_policy(text) or self._mentions_animal_testing(text)
            ),
            avoid_terms=avoid_terms,
        )

    def _parse_iso_datetime(self, value: str) -> datetime:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def _persist_simple_questions_generation(
        self,
        *,
        cache_key: str,
        questions: List[str],
        generated_at: str,
        model: Optional[str],
        count: int,
    ) -> None:
        """Best-effort persistence for starter questions (sync)."""
        with suppress(Exception):
            from backend.postgres import POSTGRES_SYNC_SESSION_FACTORY
            from models.db import SimpleNutriQuestionsRecord

            factory = POSTGRES_SYNC_SESSION_FACTORY()
            with factory() as session:
                session.add(
                    SimpleNutriQuestionsRecord(
                        cache_key=cache_key,
                        model=model,
                        count=count,
                        questions=questions,
                        generated_at=self._parse_iso_datetime(generated_at),
                    )
                )
                session.commit()

    def _persist_tips_generation(
        self,
        *,
        cache_key: str,
        tips: List[str],
        did_you_know: List[str],
        tips_detail: List[Dict[str, Any]],
        did_you_know_detail: List[Dict[str, Any]],
        generated_at: str,
        model: Optional[str],
        tips_count: int,
        did_you_know_count: int,
    ) -> None:
        """Best-effort persistence for tips (sync)."""
        with suppress(Exception):
            from backend.postgres import POSTGRES_SYNC_SESSION_FACTORY
            from models.db import TipsOfTheDayRecord

            factory = POSTGRES_SYNC_SESSION_FACTORY()
            with factory() as session:
                session.add(
                    TipsOfTheDayRecord(
                        cache_key=cache_key,
                        model=model,
                        tips_count=tips_count,
                        did_you_know_count=did_you_know_count,
                        tips=tips,
                        did_you_know=did_you_know,
                        tips_detail=tips_detail,
                        did_you_know_detail=did_you_know_detail,
                        generated_at=self._parse_iso_datetime(generated_at),
                    )
                )
                session.commit()

    def runtime_info(self) -> QARuntimeInfo:
        """Everything that changes answers without a code change, as of now."""
        from services.qa_pipeline.ablation import catalog as ablation_catalog
        from services.qa_pipeline.ranking import ranking_config

        settings = config.settings
        retrieval_keys = [
            "QA_MAX_SUBQUESTIONS",
            "QA_MAX_REPAIR_ROUNDS",
            "QA_GUIDELINE_RETRIEVAL_MODE",
            "QA_GUIDELINE_KNN_BOOST",
            "QA_PLANNER_ENABLED",
            "QA_GAP_RECHECK_ENABLED",
            "QA_CLARIFY_ENABLED",
            "QA_USER_CONTEXT_ENABLED",
            "QA_RETRIEVAL_LEGS",
            "QA_KNN_CANDIDATES",
            "QA_RANKING_PRIORS_ENABLED",
        ] + sorted(k for k in settings if k.startswith("KG_RETRIEVAL_"))
        return QARuntimeInfo(
            git_commit=str(settings.get("GIT_COMMIT") or "unknown"),
            pipeline_mode=str(settings.get("QA_PIPELINE_MODE", "agentic")),
            models={
                "answer": DEFAULT_GROQ_MODEL,
                "planner": settings["QA_PLANNER_MODEL"],
                "evaluator": settings["QA_EVALUATOR_MODEL"],
                "fast": settings["QA_FAST_MODEL"],
                "utility": settings["QA_UTILITY_MODEL"],
                "memory_extractor": settings["MEMORY_EXTRACTOR_MODEL"],
                "embedding": QA_EMBED_MODEL,
            },
            prompt_versions=served_prompt_versions(),
            langfuse_enabled=langfuse_enabled(),
            ranking=ranking_config(),
            retrieval={k: settings.get(k) for k in retrieval_keys},
            answer_cache_enabled=bool(self.cache_manager.enabled),
            ablation=ablation_catalog(),
            generated_at=datetime.now(timezone.utc).isoformat(),
        )

    async def answer_question(self, request: QARequest) -> QAResponse:
        """Answer a question; agentic pipeline by default, legacy on rollback.

        The agentic pipeline (``services.qa_pipeline``) plans typed
        sub-questions, runs hybrid retrieval with influence/recency-aware
        ranking, evaluates evidence sufficiency with bounded repair, and
        streams the answer. This non-streaming entrypoint drains the event
        stream and returns the terminal payload, so ``POST /qa/ask`` keeps
        its exact contract. ``QA_PIPELINE_MODE=legacy`` restores the previous
        single-pass flow.
        """
        from services.qa_pipeline import ablation

        # An ablation request is answered with its settings on top of the
        # deployment's, for this request only (refused unless enabled).
        with ablation.active(self._ablation_overlay(request)):
            if str(config.settings.get("QA_PIPELINE_MODE", "agentic")).lower() == "legacy":
                return await self._answer_question_legacy_safely(request)

            final: Optional[QAResponse] = None
            async for event in self.run_pipeline(request):
                if event.name in ("done", "clarification"):
                    payload = {k: v for k, v in event.data.items() if k != "seq"}
                    final = QAResponse(**payload)
            if final is None:  # pragma: no cover - the pipeline always terminates
                raise RuntimeError("QA pipeline produced no terminal event")
            return final

    async def _answer_question_legacy_safely(self, request: QARequest) -> QAResponse:
        """The legacy flow behind the same deterministic safety layer (FS-8)."""
        from services import health_safety

        safety = health_safety.assess(request.question)
        if safety.refusal:
            return QAResponse(
                question=request.question,
                mode=request.mode,
                primary_answer=health_safety.refusal_answer(
                    safety.refusal, request.language
                ),
                retrieved_sources=[],
                generated_at=datetime.now().isoformat(),
                cache_hit=False,
                request_id=str(uuid.uuid4()),
                qa_thread_id=self.bind_thread(request).qa_thread_id,
                needs_clarification=False,
            )
        response = await self._answer_question_legacy(request)
        if response.needs_clarification:
            return response
        caveat = health_safety.caveat_text(safety, request.language)
        if caveat:
            response.primary_answer = response.primary_answer.model_copy(
                update={
                    "answer": health_safety.with_caveat(
                        response.primary_answer.answer, caveat
                    )
                }
            )
        return response

    def _ablation_overlay(self, request: QARequest) -> Dict[str, Any]:
        """The request's ablation settings, typed; InvalidError when refused."""
        from services.qa_pipeline import ablation

        try:
            return ablation.validate(getattr(request, "ablation", None))
        except ablation.AblationError as exc:
            raise InvalidError(detail=str(exc), extra={"field": "ablation"}) from None

    async def _ablated_pipeline(self, request: QARequest):
        from services.qa_pipeline import ablation
        from services.qa_pipeline.orchestrator import run_pipeline

        with ablation.active(self._ablation_overlay(request)):
            async for event in run_pipeline(self, request):
                yield event

    def run_pipeline(self, request: QARequest):
        """The agentic pipeline as an async generator of PipelineEvents."""
        from services.qa_pipeline.orchestrator import run_pipeline

        if getattr(request, "ablation", None):
            return self._ablated_pipeline(request)
        return run_pipeline(self, request)

    async def _answer_question_legacy(self, request: QARequest) -> QAResponse:
        """
        Main orchestration: validate, clarify if needed, retrieve, generate.

        Flow:
        1. Validate request (model selection in advanced mode)
        2. Resolve member/country/experience context
        3. Ask one structured clarification only when materially needed
        4. Check cache
        5. Retrieve sources, if enabled
        6. Generate primary answer via QAAgent
        7. Optionally generate secondary answer (dual-answer A/B)
        8. Cache and persist result
        """
        request_id = str(uuid.uuid4())

        self._validate_request(request)
        # Same thread binding as the agentic pipeline: only this asker's own,
        # server-issued thread is continued.
        request = self.bind_thread(request)

        effective_model = self._resolve_model(request)
        effective_retriever = self._resolve_retriever(request)
        effective_rag = effective_retriever != "no_rag"
        user_context = self._resolve_user_context(request)
        thread_context = self._load_qa_thread(request.qa_thread_id)
        user_context = self._merge_thread_user_context(user_context, thread_context)
        # Running conversation summary for free-form follow-ups. Present only when
        # the client is continuing a thread (it echoes back qa_thread_id); the
        # answer is generated stateless otherwise. Facts only — mode-agnostic.
        conversation_summary = self._load_conversation_summary(request.qa_thread_id)

        if thread_context and request.clarification_response is None:
            clarification = ClarificationRequest(**thread_context["clarification"])
            return self._build_clarification_response(
                request=request,
                request_id=request_id,
                thread_id=thread_context["thread_id"],
                clarification=clarification,
                model_used=effective_model,
                user_context=user_context,
            )

        effective_question = self._compose_effective_question(
            request=request,
            thread_context=thread_context,
        )
        user_context = self._apply_clarification_to_user_context(
            user_context,
            request.clarification_response,
            (thread_context or {}).get("clarification"),
        )
        answered_ids = self._answered_clarification_ids(thread_context, request)
        # The clarifier LLM call is synchronous; keep it off the event loop.
        plan = await asyncio.to_thread(
            self._plan_clarification_safety,
            question=effective_question,
            request=request,
            user_context=user_context,
            answered_ids=answered_ids,
            model=effective_model,
        )

        # ONE clarification per thread. Re-planning after each answer could
        # demand ever more detail ("caloric goal?" → "none" → same question
        # rephrased) — an interrogation loop, not a conversation. Once the
        # user has answered or declined anything, we answer with reasonable
        # assumptions instead of asking again.
        clarification_exhausted = bool(request.clarification_response) or bool(answered_ids)
        clarification = (
            plan.clarification
            if plan.needs_clarification and not clarification_exhausted
            else None
        )
        ask_before_scout = (
            clarification is not None
            and self._should_ask_clarification_before_scout(
                clarification,
                effective_rag=effective_rag,
            )
        )
        if clarification and ask_before_scout:
            thread_id = request.qa_thread_id or str(uuid.uuid4())
            self._store_qa_thread(
                thread_id=thread_id,
                question=effective_question,
                request=request,
                clarification=clarification,
                user_context=user_context,
                answered_ids=answered_ids,
            )
            return self._build_clarification_response(
                request=request,
                request_id=request_id,
                thread_id=thread_id,
                clarification=clarification,
                model_used=effective_model,
                user_context=user_context,
            )

        # A bypass counts as a lookup that already ran and missed. So does a
        # follow-up: its answer depends on the thread, not only the question.
        cache_checked = request.bypass_cache or bool(conversation_summary)
        # Cache check
        cache_key = self._build_cache_key(
            request,
            question=effective_question,
            effective_retriever=effective_retriever,
            user_context=user_context,
        )
        if clarification is None and not cache_checked:
            cache_checked = True
            cached = self.cache_manager.get(cache_key)
            if cached:
                logger.info("Cache hit for QA")
                cached = self.replay_cached_answer(
                    cached,
                    request_id=request_id,
                    thread_id=request.qa_thread_id,
                    question=effective_question,
                    user_context=user_context,
                )
                if request.qa_thread_id and request.clarification_response:
                    self._clear_qa_thread(request.qa_thread_id)
                return QAResponse(**cached)

        # Retrieval
        source_payloads: List[Dict[str, Any]] = []
        retrieved_sources: List[RetrievedSource] = []
        retrieval_result = await asyncio.to_thread(
            self._retrieve_sources,
            question=effective_question,
            plan=plan,
            top_k=request.top_k,
            retriever=effective_retriever,
            user_context=user_context,
            expertise_level=request.expertise_level,
        )
        if effective_rag:
            source_payloads = retrieval_result.source_payloads
            retrieved_sources = retrieval_result.retrieved_sources

        scout_clarification = None if clarification_exhausted else self._build_scout_clarification(
            question=effective_question,
            plan=plan,
            pending_clarification=clarification,
            request=request,
            user_context=user_context,
            answered_ids=answered_ids,
            source_payloads=source_payloads,
            retrieved_sources=retrieved_sources,
            retrieval_result=retrieval_result,
            effective_rag=effective_rag,
        )
        if scout_clarification:
            thread_id = request.qa_thread_id or str(uuid.uuid4())
            self._store_qa_thread(
                thread_id=thread_id,
                question=effective_question,
                request=request,
                clarification=scout_clarification,
                user_context=user_context,
                answered_ids=answered_ids,
            )
            return self._build_clarification_response(
                request=request,
                request_id=request_id,
                thread_id=thread_id,
                clarification=scout_clarification,
                model_used=effective_model,
                user_context=user_context,
            )

        if not cache_checked:
            cached = self.cache_manager.get(cache_key)
            if cached:
                logger.info("Cache hit for QA")
                cached = self.replay_cached_answer(
                    cached,
                    request_id=request_id,
                    thread_id=request.qa_thread_id,
                    question=effective_question,
                    user_context=user_context,
                )
                if request.qa_thread_id and request.clarification_response:
                    self._clear_qa_thread(request.qa_thread_id)
                return QAResponse(**cached)

        # Primary answer
        from agents.qa_agent import QAAgent

        primary_agent = QAAgent(
            model=effective_model,
            temperature=0.3,
            trace_context=_request_trace_context(request),
        )
        context_payload = user_context.model_dump(exclude_none=True)
        context_payload["safety"] = {
            "risk_level": plan.risk_level,
            "flags": plan.safety_flags,
            "guardrails": plan.answer_guardrails,
        }
        context_payload["retrieval_plan"] = {
            "article_query": plan.article_query,
            "guideline_query": plan.guideline_query,
        }
        context_payload["retrieval_scout"] = self._summarize_retrieval_scout(
            retrieval_result,
            source_payloads,
        )
        if effective_rag and source_payloads:
            primary_answer, follow_ups = await asyncio.to_thread(
                primary_agent.generate_answer_with_rag,
                question=effective_question,
                articles=source_payloads,
                expertise_level=request.expertise_level,
                language=request.language,
                retriever=effective_retriever,
                user_context=context_payload,
                prior_conversation=conversation_summary,
            )
        else:
            primary_answer, follow_ups = await asyncio.to_thread(
                primary_agent.generate_answer_without_rag,
                question=effective_question,
                expertise_level=request.expertise_level,
                language=request.language,
                user_context=context_payload,
                prior_conversation=conversation_summary,
            )

        # Dual-answer logic (simple mode only)
        secondary_answer: Optional[QAAnswer] = None
        dual_feedback: Optional[DualAnswerFeedback] = None
        dual_strategy: Optional[str] = None
        if request.mode == "simple" and self._should_generate_dual_answer(
            effective_question
        ):
            secondary_answer, dual_feedback, dual_strategy = (
                await asyncio.to_thread(
                    self._generate_secondary_answer,
                    request,
                    source_payloads,
                    request_id,
                    question=effective_question,
                    retriever=effective_retriever,
                    user_context=context_payload,
                )
            )

        # Return a thread id the UI can echo back to continue this conversation.
        # Reuse an existing one (clarification/continuation) or mint a fresh one so
        # a first answer is already threadable. Whether context is actually carried
        # stays the UI's choice: it must send this id back for the next follow-up.
        conversation_thread_id = request.qa_thread_id or str(uuid.uuid4())

        response = QAResponse(
            question=effective_question,
            mode=request.mode,
            primary_answer=primary_answer,
            secondary_answer=secondary_answer,
            dual_answer_feedback=dual_feedback,
            retrieved_sources=retrieved_sources,
            follow_up_suggestions=follow_ups or None,
            generated_at=datetime.now().isoformat(),
            cache_hit=False,
            request_id=request_id,
            qa_thread_id=conversation_thread_id,
            needs_clarification=False,
            clarification=None,
            user_context=user_context,
        )

        # Cache only non-dual, complete answers to questions asked outside a
        # conversation, and only their user-independent part.
        if (
            secondary_answer is None
            and not conversation_summary
            and (primary_answer.citations or primary_answer.confidence != "low")
            and not (primary_answer.answer or "").startswith(
                "Unable to generate an answer"
            )
        ):
            self.cache_manager.set(
                cache_key, self.cacheable_payload(response), ttl=TTL_QA_RESPONSE
            )

        # Update the running thread summary for the next free-form follow-up.
        # Best-effort and mode-agnostic (facts only); never blocks the answer.
        await asyncio.to_thread(
            self._update_conversation_summary,
            thread_id=conversation_thread_id,
            previous_summary=conversation_summary,
            question=effective_question,
            answer_text=getattr(primary_answer, "answer", "") or "",
            language=request.language,
            trace_context=_request_trace_context(request),
        )

        # Persist to PostgreSQL
        persist_request = request.model_copy(
            update={
                "question": effective_question,
                "retriever": effective_retriever,
            }
        )
        await self._persist_request(
            persist_request, response, effective_model, effective_rag, dual_strategy
        )
        if request.qa_thread_id and request.clarification_response:
            self._clear_qa_thread(request.qa_thread_id)

        return response

    def _resolve_retriever(self, request: QARequest) -> str:
        """Resolve the effective retriever after advanced-mode toggles."""
        if request.mode == "advanced" and not request.rag_enabled:
            return "no_rag"
        return request.retriever

    def _plan_clarification_safety(
        self,
        *,
        question: str,
        request: QARequest,
        user_context: QAUserContext,
        answered_ids: Set[str],
        model: str,
    ) -> QAClarifierSafetyPlan:
        """Run the single structured clarifier/safety step with fallback."""
        from agents.qa_clarifier import (
            QAClarifierSafetyAgent,
            build_fallback_plan,
        )

        try:
            return QAClarifierSafetyAgent(model=model).plan(
                question=question,
                request=request,
                user_context=user_context,
                answered_ids=answered_ids,
            )
        except Exception as exc:
            logger.warning(
                "Using fallback QA clarifier/safety plan: %s",
                exc,
                exc_info=True,
            )
            return build_fallback_plan(
                question=question,
                request=request,
                user_context=user_context,
                answered_ids=answered_ids,
            )

    def _retrieve_sources(
        self,
        *,
        question: str,
        plan: QAClarifierSafetyPlan,
        top_k: int,
        retriever: str,
        user_context: Optional[QAUserContext],
        expertise_level: Optional[str] = None,
    ) -> RetrievalResult:
        """
        Retrieve evidence through the selected adapter, then apply editorial policy.

        Articles the catalog marks as restricted for this audience are dropped and
        the rest are re-ranked by indexing tier. The Elastic retriever already
        excludes them in the query; this second pass covers retrievers that cannot
        (KG-Gen) and applies the tier boost uniformly.
        """
        adapter = self._retriever_adapters.get(retriever)

        started = time.perf_counter()
        result = adapter.retrieve(
            question=question,
            plan=plan,
            top_k=top_k,
            user_context=user_context,
            expertise_level=expertise_level,
        )

        before = len(result.source_payloads)
        result.source_payloads, result.retrieved_sources = filter_and_rank(
            result.source_payloads,
            result.retrieved_sources,
            expertise_level=expertise_level,
            limit=top_k,
        )
        if len(result.source_payloads) != before:
            result.status["editorial_policy"] = {
                "expertise_level": expertise_level,
                "expert_audience": is_expert_audience(expertise_level),
                "payloads_before": before,
                "payloads_after": len(result.source_payloads),
            }

        logger.info("QA retrieval status: %s", result.status)
        self._report_qa_search(
            question=question,
            retriever=retriever,
            top_k=top_k,
            expertise_level=expertise_level,
            first_pass=before,
            final=len(result.source_payloads),
            status=result.status,
            started=started,
        )
        return result

    @staticmethod
    def _report_qa_search(
        *,
        question: str,
        retriever: str,
        top_k: int,
        expertise_level: Optional[str],
        first_pass: int,
        final: int,
        status: Optional[Dict[str, Any]],
        started: float,
    ) -> None:
        """Report the evidence retrieval behind one answer. Never raises.

        This is the only search FoodScholar performs, and it was invisible: the
        gateway sees a question arrive and an answer leave, so "the answer was
        thin" and "retrieval found four documents and editorial policy dropped
        three of them" looked identical from outside. The two counts are what
        separate them — `first_pass` is what the retriever returned, `final`
        what survived the audience and tier filter.

        `user_context` is deliberately not reported: it carries the asker's
        country, allergies and dietary profile, and health attributes have no
        place in an analytics table.
        """
        try:
            status = status or {}
            filters: Dict[str, Any] = {
                "retriever": status.get("retriever") or retriever,
                "top_k": top_k,
                "expertise_level": expertise_level,
                "article_hits": status.get("article_hits"),
                "guideline_hits": status.get("guideline_hits"),
            }
            if status.get("ok") is False:
                # Why it found nothing, when it found nothing because it broke.
                filters["error"] = "retrieval_failed"
            wf_telemetry.TELEMETRY.search(
                surface="qa",
                raw_query=question,
                filters={k: v for k, v in filters.items() if v is not None},
                result_count_first_pass=first_pass,
                result_count_final=final,
                latency_ms=(time.perf_counter() - started) * 1000.0,
                user_id=obs_context.get_user_sub(),
                app=APP_NAME,
            )
        except Exception:  # pragma: no cover - defensive
            logger.debug("qa.search_report_failed", exc_info=True)

    @staticmethod
    def _should_ask_clarification_before_scout(
        clarification: ClarificationRequest,
        *,
        effective_rag: bool,
    ) -> bool:
        """Only defer clarification types that benefit from evidence scouting."""
        if clarification.id == "country_or_region" and effective_rag:
            return False
        return True

    def _build_scout_clarification(
        self,
        *,
        question: str,
        plan: QAClarifierSafetyPlan,
        pending_clarification: Optional[ClarificationRequest],
        request: QARequest,
        user_context: QAUserContext,
        answered_ids: Set[str],
        source_payloads: List[Dict[str, Any]],
        retrieved_sources: List[RetrievedSource],
        retrieval_result: RetrievalResult,
        effective_rag: bool,
    ) -> Optional[ClarificationRequest]:
        """Ask evidence-backed clarifications after the retrieval scout pass."""
        if not effective_rag or "country_or_region" in answered_ids:
            return None
        if user_context.country:
            return None

        wants_region = (
            pending_clarification is not None
            and pending_clarification.id == "country_or_region"
        ) or self._looks_region_sensitive_question(question, plan)
        if not wants_region:
            return None

        options = self._region_options_from_guideline_scout(
            source_payloads=source_payloads,
            retrieved_sources=retrieved_sources,
        )
        if not options and pending_clarification:
            options = pending_clarification.options
        if not options:
            return None

        if not any(option.value == "general" for option in options):
            options.append(
                ClarificationOption(
                    label="No preference",
                    value="general",
                    description="Use the best available evidence across regions.",
                )
            )

        status = retrieval_result.status or {}
        reason = (
            "Guideline candidates vary by region, and regional dietary "
            "guidance can change the practical recommendation."
        )
        if status.get("guideline_hits") == 0:
            reason = (
                "No strong regional guideline candidate was found, so the "
                "answer can use a general evidence base if preferred."
            )

        return ClarificationRequest(
            id="country_or_region",
            question="Which country or guideline region should the answer use?",
            input_type="single_choice",
            options=options[:5],
            allow_free_text=True,
            reason=reason,
        )

    @staticmethod
    def _looks_region_sensitive_question(
        question: str,
        plan: QAClarifierSafetyPlan,
    ) -> bool:
        text = " ".join(
            [
                question,
                plan.canonical_question,
                plan.guideline_query,
            ]
        ).lower()
        terms = [
            "how much",
            "how many",
            "how often",
            "weekly",
            "per week",
            "per day",
            "should",
            "recommend",
            "guideline",
            "intake",
            "serving",
            "portion",
        ]
        return any(term in text for term in terms)

    def _region_options_from_guideline_scout(
        self,
        *,
        source_payloads: List[Dict[str, Any]],
        retrieved_sources: List[RetrievedSource],
    ) -> List[ClarificationOption]:
        seen: Set[str] = set()
        options: List[ClarificationOption] = []

        for source in source_payloads:
            if source.get("source_type") != "guideline":
                continue
            value = self._source_region_value(source)
            if not value or value in seen:
                continue
            seen.add(value)
            options.append(
                ClarificationOption(
                    label=self._region_label(value),
                    value=value,
                    description="Found matching guideline candidates for this region.",
                )
            )
            if len(options) >= 4:
                return options

        for source in retrieved_sources:
            if source.source_type != "guideline":
                continue
            value = self._source_region_value(
                {
                    "country": source.venue,
                    "guide_region": source.venue,
                    "tags": source.tags,
                }
            )
            if not value or value in seen:
                continue
            seen.add(value)
            options.append(
                ClarificationOption(
                    label=self._region_label(value),
                    value=value,
                    description="Found matching guideline candidates for this region.",
                )
            )
            if len(options) >= 4:
                break

        return options

    @staticmethod
    def _source_region_value(source: Dict[str, Any]) -> Optional[str]:
        for key in ("country", "guide_region", "venue", "source"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().upper()
        tags = source.get("tags")
        if isinstance(tags, list):
            for tag in tags:
                if isinstance(tag, str) and 1 < len(tag.strip()) <= 8:
                    return tag.strip().upper()
        return None

    @staticmethod
    def _region_label(value: str) -> str:
        return REGION_LABELS.get(value.upper(), value)

    @staticmethod
    def _summarize_retrieval_scout(
        retrieval_result: RetrievalResult,
        source_payloads: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        guideline_regions = []
        for source in source_payloads:
            if source.get("source_type") != "guideline":
                continue
            region = QAService._source_region_value(source)
            if region and region not in guideline_regions:
                guideline_regions.append(region)
        return {
            "status": retrieval_result.status,
            "guideline_regions": guideline_regions[:6],
            "source_count": len(source_payloads),
        }

    def _resolve_user_context(self, request: QARequest) -> QAUserContext:
        """Resolve country/region and audience context for retrieval and answering."""
        context = QAUserContext(
            experience_group=request.experience_group or request.expertise_level,
            country=request.country,
            region=request.region,
            member_age_group=request.member_age_group,
        )
        if not context.country and context.region:
            context.country = self._country_from_region(context.region)

        if not request.member_id:
            return context

        try:
            member_context = self._lookup_member_context(request.member_id)
        except Exception as exc:
            logger.warning(
                "Unable to resolve WiseFood member context for %s: %s",
                request.member_id,
                exc,
                exc_info=True,
            )
            return context

        data = context.model_dump()
        data.update({k: v for k, v in member_context.items() if v is not None})
        if not data.get("country") and data.get("region"):
            data["country"] = self._country_from_region(data["region"])
        return QAUserContext(**data)

    def _lookup_member_context(self, member_id: str) -> Dict[str, Any]:
        """Fetch member household context through the WiseFood API client."""
        from backend.platform import WISEFOOD_PLATFORM

        client = WISEFOOD_PLATFORM.get_client()
        try:
            members_proxy = getattr(client, "members", None) or getattr(
                client, "member", None
            )
            households_proxy = getattr(client, "households", None) or getattr(
                client, "household", None
            )
            if not members_proxy or not households_proxy:
                raise RuntimeError("WiseFood Client does not expose members/households")

            member = members_proxy.get(member_id)
            household_id = self._object_value(member, "household_id")
            household = households_proxy.get(household_id) if household_id else None

            region = self._object_value(household, "region") if household else None
            profile = self._member_profile_dict(member)
            experience_group = (
                profile.get("experience_group")
                or profile.get("expertise_level")
                or profile.get("nutrition_experience")
            )

            return {
                "country": self._country_from_region(region),
                "region": region,
                "experience_group": experience_group,
                "member_age_group": self._object_value(member, "age_group"),
                "profile": self._safe_profile_subset(profile),
            }
        finally:
            WISEFOOD_PLATFORM.return_client(client)

    @staticmethod
    def _object_value(obj: Any, key: str) -> Optional[Any]:
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(key)
        if hasattr(obj, key):
            return getattr(obj, key)
        data = getattr(obj, "_data", None)
        if isinstance(data, dict):
            return data.get(key)
        return None

    def _member_profile_dict(self, member: Any) -> Dict[str, Any]:
        try:
            profile = getattr(member, "profile", None)
        except Exception:
            return {}
        if profile is None:
            return {}
        if isinstance(profile, dict):
            return profile
        if hasattr(profile, "to_dict"):
            data = profile.to_dict()
            return data if isinstance(data, dict) else {}
        data = getattr(profile, "_data", None)
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _safe_profile_subset(profile: Dict[str, Any]) -> Dict[str, Any]:
        allowed = {
            "dietary_groups",
            "allergies",
            "nutritional_preferences",
            "properties",
        }
        return {key: profile[key] for key in allowed if key in profile}

    @staticmethod
    def _country_from_region(region: Optional[str]) -> Optional[str]:
        if not isinstance(region, str) or not region.strip():
            return None
        region = region.strip()
        if "-" in region:
            return region.split("-", 1)[0].upper()
        if len(region) <= 3:
            return region.upper()
        return region

    def _load_qa_thread(
        self, thread_id: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        if not thread_id:
            return None

        now = datetime.now(timezone.utc).timestamp()
        thread = self._qa_threads.get(thread_id)
        if thread and thread.get("expires_at", 0) > now:
            return thread
        if thread:
            self._qa_threads.pop(thread_id, None)

        cached = self.thread_store.get(f"qa_thread:{thread_id}")
        if isinstance(cached, dict):
            cached["thread_id"] = thread_id
            cached.setdefault("expires_at", now + TTL_QA_CLARIFICATION_THREAD)
            self._qa_threads[thread_id] = cached
            return cached
        return None

    def _clear_qa_thread(self, thread_id: str) -> None:
        self._qa_threads.pop(thread_id, None)
        self.thread_store.delete(f"qa_thread:{thread_id}")

    # ------------------------------------------------------ thread ownership --
    #
    # A thread's memory (pending clarification, running summary with the last
    # questions verbatim, research notes) is the asker's. It used to be loaded
    # by id alone, ids were accepted from the client as-is, and a cached answer
    # carried the first asker's thread id and summary to everyone who asked the
    # same question. Now every thread id is minted here, recorded with its
    # owner, and honoured only for that owner.

    @staticmethod
    def _thread_owner_key(thread_id: str) -> str:
        return f"qa_thread_owner:{thread_id}"

    @staticmethod
    def asker_key(request: QARequest) -> str:
        """Who a thread belongs to: the user, else the member, else anonymous.

        Anonymous threads are still unguessable (server-minted UUIDs that are
        never replayed to anyone else), which is all the protection a caller
        without an identity can have.
        """
        if request.user_id:
            return f"user:{request.user_id}"
        if request.member_id:
            return f"member:{request.member_id}"
        return "anonymous"

    def _thread_owner(self, thread_id: str) -> Optional[str]:
        record = self.thread_store.get(self._thread_owner_key(thread_id))
        if isinstance(record, dict) and isinstance(record.get("owner"), str):
            return record["owner"]
        owner = self._thread_owners.get(thread_id)
        return owner if isinstance(owner, str) else None

    def _record_thread_owner(self, thread_id: str, owner: str) -> None:
        self._thread_owners.set(thread_id, owner)
        self.thread_store.set(
            self._thread_owner_key(thread_id),
            {"owner": owner, "updated_at": datetime.now(timezone.utc).isoformat()},
            ttl=TTL_QA_THREAD_OWNER,
        )

    def bind_thread(self, request: QARequest) -> QARequest:
        """The request with a thread id this asker may use.

        The id the client sent is kept only when this service issued it to the
        same asker; anything else (an id it never issued, one that expired, or
        another asker's) is replaced by a fresh one, so nothing of that thread
        is loaded or written. Always returns a request carrying a thread id.
        """
        owner = self.asker_key(request)
        requested = (request.qa_thread_id or "").strip() or None
        if requested:
            current_owner = self._thread_owner(requested)
            if current_owner == owner:
                self._record_thread_owner(requested, owner)  # refresh the TTL
                return request
            logger.info(
                "qa.thread_rebound",
                extra={"reason": "foreign" if current_owner else "unknown"},
            )
        thread_id = str(uuid.uuid4())
        self._record_thread_owner(thread_id, owner)
        return request.model_copy(update={"qa_thread_id": thread_id})

    # ----------------------------------------------------- answer cache hygiene --

    #: What a cached answer may never carry: these belong to the asker, not
    #: to the question.
    _ASKER_FIELDS = (
        "qa_thread_id",
        "conversation_context",
        "user_context",
        "memory_suggestions",
        "request_id",
    )

    @classmethod
    def cacheable_payload(cls, response: QAResponse) -> Dict[str, Any]:
        """The user-independent part of an answer, for the shared cache."""
        payload = response.model_dump()
        for key in cls._ASKER_FIELDS:
            payload[key] = None
        payload["request_id"] = ""
        return payload

    @staticmethod
    def answer_is_cacheable(final_event: Dict[str, Any]) -> bool:
        """Only a complete, well-formed answer is cached.

        A model failure ("Unable to generate an answer...") or a stream that
        broke off produces an answer too, and caching it served the failure
        to everyone asking that question for a day.
        """
        answer = final_event.get("answer")
        if answer is None or final_event.get("failed"):
            return False
        if not (getattr(answer, "answer", "") or "").strip():
            return False
        return bool(final_event.get("parsed_trailer")) or bool(
            getattr(answer, "citations", None)
        )

    @staticmethod
    def replay_cached_answer(
        cached: Dict[str, Any],
        *,
        request_id: str,
        thread_id: Optional[str],
        question: str,
        user_context: Optional[QAUserContext],
    ) -> Dict[str, Any]:
        """A cached answer, re-addressed to this asker.

        Whatever an entry holds (entries written before this change carried
        the first asker's thread, summary and context), the asker-specific
        fields are replaced with this request's own.
        """
        payload = dict(cached)
        payload["cache_hit"] = True
        payload["request_id"] = request_id
        payload["qa_thread_id"] = thread_id
        payload["question"] = question
        payload["user_context"] = (
            user_context.model_dump() if user_context is not None else None
        )
        payload["conversation_context"] = {"summary": None, "notes": [], "turn_count": 1}
        payload["memory_suggestions"] = None
        return payload

    def _conversation_cache_key(self, thread_id: str) -> str:
        return f"qa_conversation:{thread_id}"

    def _load_conversation_state(self, thread_id: Optional[str]) -> Dict[str, Any]:
        """Load the thread's memory: compacted summary + recent verbatim turns.

        Stateless by default: only returns context when the client opts into a
        thread by echoing back a ``qa_thread_id`` from a prior answer. The UI
        decides when a thread continues.
        """
        state: Dict[str, Any] = {"summary": None, "turns": []}
        if not thread_id:
            return state
        cached = self.thread_store.get(self._conversation_cache_key(thread_id))
        if isinstance(cached, dict):
            summary = cached.get("summary")
            if isinstance(summary, str) and summary.strip():
                state["summary"] = summary
            turns = cached.get("turns")
            if isinstance(turns, list):
                state["turns"] = [
                    turn
                    for turn in turns
                    if isinstance(turn, dict) and turn.get("question")
                ][-QA_CONVERSATION_VERBATIM_TURNS:]
        return state

    def _load_conversation_summary(self, thread_id: Optional[str]) -> Optional[str]:
        """Just the compacted summary (legacy path)."""
        return self._load_conversation_state(thread_id)["summary"]

    @staticmethod
    def compose_prior_conversation(state: Dict[str, Any]) -> Optional[str]:
        """The prompt-facing thread memory: summary + recent verbatim turns.

        The sliding window: the last exchanges ride verbatim so precise
        follow-ups ("what was the second reason?") resolve, while everything
        older lives in the iteratively compacted summary.
        """
        parts: List[str] = []
        summary = state.get("summary")
        if isinstance(summary, str) and summary.strip():
            parts.append(summary.strip())
        turns = state.get("turns") or []
        if turns:
            lines = ["MOST RECENT EXCHANGES (verbatim):"]
            for turn in turns:
                lines.append(f"User: {str(turn.get('question', '')).strip()}")
                answer = str(turn.get("answer", "")).strip()
                if answer:
                    lines.append(f"FoodScholar: {answer}")
            parts.append("\n".join(lines))
        return "\n\n".join(parts) if parts else None

    def _update_conversation_summary(
        self,
        *,
        thread_id: Optional[str],
        previous_summary: Optional[str],
        question: str,
        answer_text: str,
        language: str,
        trace_context: Dict[str, Optional[str]],
    ) -> None:
        """Regenerate and persist the running thread summary after an answer.

        Best-effort: a summarization failure must never fail the answer that was
        already produced — it only means the next follow-up loses this turn's
        context. Only runs when the client is threading (``thread_id`` present).
        """
        if not thread_id:
            return
        try:
            prompt = QA_CONVERSATION_SUMMARY.compile(
                previous_summary=(previous_summary or "").strip() or "(none)",
                question=question,
                answer=answer_text,
                language=language or "en",
            )
            response = self.conversation_summary_llm.invoke(
                prompt,
                config=build_trace_config(
                    run_name="qa-conversation-summary",
                    session_id=thread_id,
                    user_id=trace_context.get("user_id"),
                    tags=["qa", "conversation", "summary"],
                ),
            )
            summary = (getattr(response, "content", "") or "").strip()
            if not summary:
                return
            # The sliding window: keep the last exchanges verbatim next to the
            # compacted summary. Re-read here (not passed in) so the write is
            # correct even when the caller only held the summary.
            previous_turns = self._load_conversation_state(thread_id)["turns"]
            turns = [
                *previous_turns,
                {
                    "question": question[:500],
                    "answer": answer_text[:QA_CONVERSATION_TURN_ANSWER_CHARS],
                },
            ][-QA_CONVERSATION_VERBATIM_TURNS:]
            self.thread_store.set(
                self._conversation_cache_key(thread_id),
                {
                    "thread_id": thread_id,
                    "summary": summary,
                    "turns": turns,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
                ttl=TTL_QA_CONVERSATION,
            )
        except Exception as exc:
            logger.warning(
                "Conversation summary update skipped for thread %s: %s",
                thread_id,
                exc,
            )

    @staticmethod
    def _merge_thread_user_context(
        current: QAUserContext,
        thread_context: Optional[Dict[str, Any]],
    ) -> QAUserContext:
        if not thread_context or not isinstance(thread_context.get("user_context"), dict):
            return current

        stored = {
            key: value
            for key, value in thread_context["user_context"].items()
            if value not in (None, "", [], {})
        }
        current_data = current.model_dump()
        merged = {**stored, **{k: v for k, v in current_data.items() if v not in (None, "", [], {})}}
        return QAUserContext(**merged)

    @staticmethod
    def _answered_clarification_ids(
        thread_context: Optional[Dict[str, Any]],
        request: QARequest,
    ) -> Set[str]:
        answered = set()
        if thread_context:
            answered.update(
                str(item)
                for item in thread_context.get("answered_ids", [])
                if item
            )
        if request.clarification_response and request.clarification_response.question_id:
            answered.add(request.clarification_response.question_id)
        return answered

    def _apply_clarification_to_user_context(
        self,
        user_context: QAUserContext,
        clarification_response: Optional[Any],
        clarification: Optional[Dict[str, Any]] = None,
    ) -> QAUserContext:
        """Fold a clarification answer into the asker's region / age group.

        These fields are rendered into the answer's system prompt, so only
        values this service offered are applied: a selected value must be one
        of the stored clarification's options, and free text is applied only
        when it names a country (mapped to its ISO code) or matches an
        option. Anything else stays where it already is, in the question the
        user sent (user content), and never becomes system-prompt context.
        """
        if clarification_response is None or not clarification_response.question_id:
            return user_context
        stored = clarification if isinstance(clarification, dict) else {}
        if stored.get("id") and stored.get("id") != clarification_response.question_id:
            return user_context

        options = [o for o in (stored.get("options") or []) if isinstance(o, dict)]
        offered = {
            str(o.get("value")).strip(): o
            for o in options
            if isinstance(o.get("value"), (str, int)) and str(o.get("value")).strip()
        }
        selected = [
            value.strip()
            for value in clarification_response.selected_values
            if isinstance(value, str) and value.strip() in offered
        ]
        free_text = (
            clarification_response.free_text.strip()
            if isinstance(clarification_response.free_text, str)
            else None
        )

        data = user_context.model_dump()
        if clarification_response.question_id == "country_or_region":
            value = selected[0] if selected else (
                self._matching_option(free_text, options)
                or self._country_code_from_text(free_text)
            )
            if value and value != "general":
                data["region"] = value[:128]
                data["country"] = self._country_from_region(value)

        if clarification_response.question_id == "target_age_group":
            value = selected[0] if selected else self._matching_option(free_text, options)
            if value:
                data["member_age_group"] = value[:64]

        return QAUserContext(**data)

    @staticmethod
    def _matching_option(text: Optional[str], options: List[Dict[str, Any]]) -> Optional[str]:
        """The value of the option whose value or label ``text`` names."""
        if not text:
            return None
        needle = text.strip().casefold()
        for option in options:
            value = option.get("value")
            label = option.get("label")
            if value is None:
                continue
            if needle in {str(value).casefold(), str(label or "").casefold()}:
                return str(value)
        return None

    @staticmethod
    def _country_code_from_text(text: Optional[str]) -> Optional[str]:
        """An ISO 3166 alpha-2 code for a country named in free text, or None."""
        if not text or len(text) > 128:
            return None
        try:
            import pycountry
        except Exception:  # pragma: no cover - deployment shape
            return None
        candidates = [text] + [part for part in re.split(r"[,/;()]", text) if part.strip()]
        for candidate in candidates:
            candidate = candidate.strip()
            if len(candidate) < 2:
                continue
            try:
                return pycountry.countries.lookup(candidate).alpha_2
            except LookupError:
                continue
        return None

    def _store_qa_thread(
        self,
        *,
        thread_id: str,
        question: str,
        request: QARequest,
        clarification: ClarificationRequest,
        user_context: QAUserContext,
        answered_ids: Optional[Set[str]] = None,
    ) -> None:
        now = datetime.now(timezone.utc).timestamp()
        payload = {
            "thread_id": thread_id,
            "question": question,
            "request": request.model_dump(),
            "clarification": clarification.model_dump(),
            "user_context": user_context.model_dump(),
            "answered_ids": sorted(answered_ids or set()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "expires_at": now + TTL_QA_CLARIFICATION_THREAD,
        }
        self._qa_threads[thread_id] = payload
        self.thread_store.set(
            f"qa_thread:{thread_id}",
            payload,
            ttl=TTL_QA_CLARIFICATION_THREAD,
        )

    def _compose_effective_question(
        self,
        *,
        request: QARequest,
        thread_context: Optional[Dict[str, Any]],
    ) -> str:
        if not thread_context or not request.clarification_response:
            return request.question

        base_question = thread_context.get("question") or request.question
        clarification = thread_context.get("clarification") or {}
        answer_text = self._format_clarification_answer(
            clarification=clarification,
            response=request.clarification_response.model_dump(),
        )
        if not answer_text:
            return base_question

        clarification_question = clarification.get("question") or "Clarification"
        return (
            f"{base_question}\n\n"
            f"User clarification - {clarification_question}: {answer_text}"
        )

    @staticmethod
    def _format_clarification_answer(
        *,
        clarification: Dict[str, Any],
        response: Dict[str, Any],
    ) -> str:
        options = clarification.get("options") or []
        labels_by_value = {
            str(option.get("value")): option.get("label", option.get("value"))
            for option in options
            if isinstance(option, dict)
        }
        # Only options that were offered; free text is the place for anything
        # else (and it is length-limited by the request model).
        selected = [
            str(labels_by_value[str(value)])
            for value in response.get("selected_values", [])
            if value and str(value) in labels_by_value
        ][:5]
        free_text = response.get("free_text")
        parts = selected
        if isinstance(free_text, str) and free_text.strip():
            parts.append(free_text.strip())
        return "; ".join(parts)

    def _build_material_clarification(
        self,
        *,
        question: str,
        request: QARequest,
        user_context: QAUserContext,
        answered_ids: Optional[Set[str]] = None,
    ) -> Optional[ClarificationRequest]:
        from agents.qa_clarifier import build_fallback_plan

        plan = build_fallback_plan(
            question=question,
            request=request,
            user_context=user_context,
            answered_ids=answered_ids,
        )
        return plan.clarification if plan.needs_clarification else None

    def _build_clarification_response(
        self,
        *,
        request: QARequest,
        request_id: str,
        thread_id: str,
        clarification: ClarificationRequest,
        model_used: str,
        user_context: QAUserContext,
    ) -> QAResponse:
        answer = QAAnswer(
            answer=f"Before answering, FoodScholar needs one detail: {clarification.question}",
            citations=[],
            confidence="low",
            model_used=model_used,
            rag_used=False,
            sources_consulted=0,
            articles_consulted=0,
        )
        return QAResponse(
            question=request.question,
            mode=request.mode,
            primary_answer=answer,
            retrieved_sources=[],
            follow_up_suggestions=None,
            generated_at=datetime.now().isoformat(),
            cache_hit=False,
            request_id=request_id,
            qa_thread_id=thread_id,
            needs_clarification=True,
            clarification=clarification,
            user_context=user_context,
        )

    async def _persist_request(
        self,
        request: QARequest,
        response: QAResponse,
        effective_model: str,
        effective_rag: bool,
        dual_strategy: Optional[str] = None,
        pipeline_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist the QA request and response to PostgreSQL (best-effort)."""
        from backend.postgres import POSTGRES_ASYNC_SESSION_FACTORY
        from models.db import QARequestRecord

        try:
            factory = POSTGRES_ASYNC_SESSION_FACTORY()
            async with factory() as session:
                record = QARequestRecord(
                    pipeline_meta=pipeline_meta,
                    id=uuid.UUID(response.request_id),
                    question=request.question,
                    mode=request.mode,
                    model=effective_model,
                    rag_enabled=effective_rag,
                    top_k=request.top_k,
                    expertise_level=request.expertise_level,
                    language=request.language,
                    user_id=request.user_id,
                    member_id=request.member_id,
                    correlation_id=obs_context.get_request_id(),
                    primary_answer=response.primary_answer.model_dump(),
                    secondary_answer=(
                        response.secondary_answer.model_dump()
                        if response.secondary_answer
                        else None
                    ),
                    dual_strategy=dual_strategy,
                    retrieved_article_urns=[
                        a.urn for a in response.retrieved_sources
                    ],
                    confidence=response.primary_answer.confidence,
                    articles_consulted=response.primary_answer.articles_consulted,
                    cache_hit=response.cache_hit,
                )
                session.add(record)
                await session.commit()
                logger.info(
                    "qa.persisted",
                    extra={
                        "request_id": obs_context.get_request_id(),
                        "qa_request_id": response.request_id,
                        "cache_hit": bool(response.cache_hit),
                    },
                )
            wf_telemetry.TELEMETRY.event(
                "qa.answered",
                props={
                    "qa_request_id": response.request_id,
                    "mode": request.mode,
                    "language": request.language,
                    "model": effective_model,
                    "rag_enabled": bool(effective_rag),
                    "cache_hit": bool(response.cache_hit),
                    "confidence": response.primary_answer.confidence,
                    "articles_consulted": response.primary_answer.articles_consulted,
                    "dual_strategy": dual_strategy,
                },
                user_id=request.user_id,
                member_id=request.member_id,
                app=APP_NAME,
            )
        except Exception as e:
            # Best-effort by design — a database blip must not cost the user an
            # answer they already waited for. But it used to fail *silently*,
            # which meant an outage looked like nobody asking questions. The
            # counter makes the difference visible at a glance.
            self._persist_failures += 1
            logger.error(
                "qa.persist_failed",
                extra={
                    "request_id": obs_context.get_request_id(),
                    "qa_request_id": response.request_id,
                    "consecutive_failures": self._persist_failures,
                    "cause": e.__class__.__name__,
                },
                exc_info=True,
            )
            wf_telemetry.TELEMETRY.event(
                "qa.persist_failed",
                props={
                    # The answer's own id, so a failure can be matched to the
                    # `qa.answered` row for the same question — without it the
                    # event says only that something failed, which is a count
                    # and not a diagnosis. The exception class name is the
                    # reason category; the message and stack stay in the log,
                    # where they are not keyed to a user.
                    "qa_request_id": response.request_id,
                    "cause": e.__class__.__name__,
                    "consecutive_failures": self._persist_failures,
                },
                app=APP_NAME,
            )
        else:
            self._persist_failures = 0

    def _guideline_context_should_clauses(
        self,
        user_context: Optional[QAUserContext],
    ) -> List[Dict[str, Any]]:
        """Build non-restrictive boosts for region and audience-specific guidance."""
        return guideline_context_should_clauses(user_context)

    def _retrieve_articles(
        self,
        question: str,
        top_k: int,
        retriever: str = "rag",
        user_context: Optional[QAUserContext] = None,
        expertise_level: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[RetrievedSource]]:
        plan = QAClarifierSafetyPlan(
            original_question=question,
            canonical_question=question,
            article_query=question,
            guideline_query=f"{question} dietary guideline recommendation",
        )
        # Tips and secondary lookups go to every reader, so they default to the
        # non-expert audience: expert-only articles stay out unless a caller
        # says otherwise.
        result = self._retrieve_sources(
            question=question,
            plan=plan,
            top_k=top_k,
            retriever=retriever,
            user_context=user_context,
            expertise_level=expertise_level,
        )
        return result.source_payloads, result.retrieved_sources

    def _generate_simple_nutri_questions(
        self, count: int = 4, language: str = "en"
    ) -> List[str]:
        """Generate assistant-directed nutrition questions with validation."""
        for attempt in range(1, MAX_SIMPLE_QUESTION_REGEN_ATTEMPTS + 1):
            try:
                questions = self._generate_simple_questions_once(
                    count=count, language=language
                )
                questions = self._normalize_simple_questions(questions, count=count)
                if len(questions) == count:
                    return questions
                logger.warning(
                    "Starter questions failed guardrails; regenerating (%d/%d).",
                    attempt,
                    MAX_SIMPLE_QUESTION_REGEN_ATTEMPTS,
                )
            except Exception as e:
                logger.error(
                    "Error generating starter questions attempt %d/%d with %s: %s",
                    attempt,
                    MAX_SIMPLE_QUESTION_REGEN_ATTEMPTS,
                    SIMPLE_NUTRI_QUESTION_MODEL,
                    e,
                    exc_info=True,
                )

        logger.warning(
            "Falling back to static-safe starter questions after %d failed attempts.",
            MAX_SIMPLE_QUESTION_REGEN_ATTEMPTS,
        )
        return self._generate_fallback_questions(count=count, language=language)

    # Rotating theme seeds for starter-question generation. Without a seed the
    # model converges on the same few questions every cache refresh; sampling
    # themes per batch keeps returning users seeing fresh, varied chips —
    # including the food-safety/food-waste side of the assistant.
    STARTER_QUESTION_THEMES = [
        "fruit and vegetables",
        "whole grains and bread",
        "protein foods",
        "dairy and alternatives",
        "hydration and drinks",
        "salt and sugar",
        "fats and oils",
        "food storage and leftovers",
        "reducing food waste at home",
        "budget-friendly healthy eating",
        "everyday snacks",
        "cooking methods and nutrients",
        "reading food labels",
        "seasonal and local eating",
        "family and kids' meals",
        "breakfast habits",
    ]

    def _generate_simple_questions_once(
        self, count: int, language: str = "en"
    ) -> List[str]:
        """Single pass generation for starter nutrition questions."""
        themes = ", ".join(
            random.sample(
                self.STARTER_QUESTION_THEMES,
                k=min(3, len(self.STARTER_QUESTION_THEMES)),
            )
        )
        prompt = QA_STARTER_QUESTIONS.compile(
            count=count, language=language, themes=themes
        )
        response = self.simple_question_llm.invoke(
            prompt,
            config=build_trace_config(
                run_name="qa-starter-questions",
                tags=["qa", "generated-content", "starter-questions"],
            ),
        )
        parsed = self._parse_questions_json(response.content)
        questions = parsed.get("questions", [])
        if not isinstance(questions, list):
            return []
        return [q for q in questions if isinstance(q, str)]

    def _normalize_simple_questions(self, questions: List[str], count: int) -> List[str]:
        """Normalize and validate starter questions."""
        unique = []
        seen = set()
        for question in questions:
            cleaned = " ".join(question.split()).strip()
            if not cleaned:
                continue
            if not cleaned.endswith("?"):
                cleaned += "?"
            if not self._is_simple_question_appropriate(cleaned):
                continue

            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(cleaned)

            if len(unique) >= count:
                break

        return unique[:count]

    def _is_simple_question_appropriate(self, question: str) -> bool:
        """Guardrails for starter questions."""
        normalized = question.lower()
        if any(term in normalized for term in SIMPLE_QUESTION_BLOCKED_TERMS):
            return False
        if self._violates_tip_safety_policy(normalized):
            return False
        if self._mentions_animal_testing(normalized):
            return False
        return True

    def _tip_member_context(
        self, member_id: Optional[str]
    ) -> Optional[Dict[str, List[str]]]:
        """Profile-derived tip steering for a member, or None for generic tips.

        topics — likes, dietary groups, standing seeds: biases which guideline
        rules seed the generation. avoid — allergies + dislikes: tips whose
        text mentions these are dropped outright. Best-effort: any lookup
        failure degrades to the generic (None) path.
        """
        if not member_id:
            return None
        try:
            context = self._lookup_member_context(member_id)
        except Exception as exc:
            logger.warning(
                "Tips personalization skipped — member lookup failed for %s: %s",
                member_id,
                exc,
            )
            return None

        profile = context.get("profile") or {}
        prefs = profile.get("nutritional_preferences") or {}
        props = profile.get("properties") or {}

        def clean(values) -> List[str]:
            out = []
            for value in values or []:
                text = str(value).strip().lower()
                if text and text not in out:
                    out.append(text)
            return out

        topics = clean(
            list(prefs.get("food_likes") or [])
            + list(profile.get("dietary_groups") or [])
            + [s.get("name") for s in (props.get("standing_seeds") or [])
               if isinstance(s, dict)]
            # Consented dietary goals (e.g. reduce_fat captured from a QA
            # concern) bias the tips too — the demo's learning→planning loop.
            + [str(g.get("label") or g.get("slug") or "").replace("_", " ")
               for g in (props.get("dietary_goals") or []) if isinstance(g, dict)]
        )[:8]
        avoid = clean(
            list(profile.get("allergies") or [])
            + list(prefs.get("food_dislikes") or [])
        )[:12]

        if not topics and not avoid:
            return None
        return {"topics": topics, "avoid": avoid}

    @staticmethod
    def _mentions_any_term(text: str, terms: List[str]) -> bool:
        """Word-boundary check of any term (or simple plural) in the text."""
        haystack = (text or "").lower()
        for term in terms or []:
            cleaned = str(term).strip().lower()
            if cleaned and re.search(r"\b" + re.escape(cleaned) + r"s?\b", haystack):
                return True
        return False

    def _generate_tips_of_the_day(
        self,
        tips_count: int = TIPS_OF_THE_DAY_TIPS_COUNT,
        did_you_know_count: int = TIPS_OF_THE_DAY_DID_YOU_KNOW_COUNT,
        member_context: Optional[Dict[str, List[str]]] = None,
        language: str = "en",
    ) -> Dict[str, Any]:
        """Generate grounded tips/facts with validation and regeneration."""
        for attempt in range(1, MAX_TIP_REGEN_ATTEMPTS + 1):
            try:
                payload = self._generate_tips_payload_once(
                    tips_count=tips_count,
                    did_you_know_count=did_you_know_count,
                    seed_offset=attempt,
                    member_context=member_context,
                    language=language,
                )
                # During generation attempts, don't auto-fill missing items with
                # fallbacks; allow regeneration to kick in.
                payload = self._normalize_tips_payload(
                    payload,
                    tips_count=tips_count,
                    did_you_know_count=did_you_know_count,
                    fill_with_fallback=False,
                    language=language,
                )

                if self._is_tips_payload_appropriate(
                    payload,
                    tips_count=tips_count,
                    did_you_know_count=did_you_know_count,
                ):
                    # Final normalize can fill (should be no-op when complete).
                    final = self._normalize_tips_payload(
                        payload,
                        tips_count=tips_count,
                        did_you_know_count=did_you_know_count,
                        fill_with_fallback=True,
                        language=language,
                    )
                    # Today's sources go to the back of the queue for two weeks.
                    self._learn_remember(
                        "tips",
                        [
                            (item.get("evidence") or {}).get("urn")
                            for key in ("did_you_know_detail", "tips_detail")
                            for item in (final.get(key) or [])
                            if isinstance(item, dict)
                        ],
                    )
                    return final

                logger.warning(
                    "Tips payload failed guardrails; regenerating (%d/%d).",
                    attempt,
                    MAX_TIP_REGEN_ATTEMPTS,
                )
            except Exception as e:
                logger.error(
                    "Error generating tips attempt %d/%d with %s: %s",
                    attempt,
                    MAX_TIP_REGEN_ATTEMPTS,
                    SIMPLE_NUTRI_QUESTION_MODEL,
                    e,
                    exc_info=True,
                )

        logger.warning(
            "Falling back to static-safe tips after %d failed attempts.",
            MAX_TIP_REGEN_ATTEMPTS,
        )
        return self._format_tips_payload(
            self._generate_fallback_tips(
                tips_count=tips_count,
                did_you_know_count=did_you_know_count,
            ),
            tips_count=tips_count,
            did_you_know_count=did_you_know_count,
        )

    def _generate_tips_payload_once(
        self,
        tips_count: int,
        did_you_know_count: int,
        *,
        seed_offset: int = 0,
        member_context: Optional[Dict[str, List[str]]] = None,
        language: str = "en",
    ) -> Dict[str, Any]:
        """Single generation pass for tips/facts."""
        total_count = tips_count + did_you_know_count
        candidate_count = max(total_count * 3, 12)

        # Use a daily seed so content varies day-to-day but stays stable within a day.
        daily_seed = int(datetime.now(timezone.utc).strftime("%Y%m%d")) + int(
            seed_offset or 0
        )
        member_topics = (member_context or {}).get("topics") or []
        avoid_terms = (member_context or {}).get("avoid") or []
        # Profile topics steer the source pool toward the member's context;
        # without them the rotating daily topic keeps tips generic.
        guideline_query = (
            " ".join(member_topics)
            if member_topics
            else self._tip_source_query(daily_seed, branch="guidelines")
        )
        # Balanced, broad and fresh-first: see services.learn_sources.
        recent = self._learn_recent("tips")
        source_guidelines = self._learn_guideline_pool(
            size=max(TIP_SOURCE_GUIDELINE_POOL_SIZE, candidate_count),
            seed=daily_seed,
            query=guideline_query,
            recent=recent,
        )
        candidates = self._generate_tip_candidates_from_guidelines(
            guidelines=source_guidelines,
            candidate_count=candidate_count,
            language=language,
        )
        # Studies take part every day, not only when the rules run dry: about
        # a third of the candidates, from a pool spread across journals.
        study_pool = self._learn_article_pool(
            size=TIP_SOURCE_ARTICLE_POOL_SIZE,
            seed=daily_seed,
            query=self._tip_source_query(daily_seed, branch="articles"),
            recent=recent,
        )
        if study_pool and candidates:
            try:
                study_candidates = self._generate_tip_candidates_from_articles(
                    articles=study_pool,
                    candidate_count=max(candidate_count // 3, 2),
                    language=language,
                )
            except Exception:
                logger.exception("Study-based tip candidates failed; rules only today.")
                study_candidates = []
            # A study reports a finding, it does not advise: from studies only
            # "did you know" facts, never a "try this" (a single trial on
            # infant formula is not a tip for every parent). Advice comes from
            # the guidelines.
            study_candidates = [
                c for c in study_candidates
                if isinstance(c, dict) and str(c.get("kind", "")).lower() == "did_you_know"
            ]
            candidates = blend(candidates, study_candidates, run=2)
        if member_topics and len(candidates) < total_count:
            # Lexical guideline matching runs dry on niche profile topics
            # ("pastitsio", "fakes") — top up SEMANTICALLY: kNN over the
            # articles index with the embedded topics, so personalization
            # degrades to related content, not to generic tips. (Guideline
            # docs carry no embeddings, so semantic runs on articles only.)
            semantic_articles = self._get_semantic_tip_source_articles(
                topics=member_topics,
                size=max(TIP_SOURCE_ARTICLE_POOL_SIZE, candidate_count),
            )
            if semantic_articles:
                candidates.extend(
                    self._generate_tip_candidates_from_articles(
                        articles=semantic_articles,
                        candidate_count=candidate_count - len(candidates),
                        language=language,
                    )
                )
        if not candidates:
            logger.warning(
                "No guideline-backed tips could be generated; falling back to article sources."
            )
            article_query = self._tip_source_query(daily_seed, branch="articles")
            source_articles = self._get_random_tip_source_articles(
                size=max(TIP_SOURCE_ARTICLE_POOL_SIZE, candidate_count),
                seed=daily_seed,
                query=article_query,
            )
            candidates = self._generate_tip_candidates_from_articles(
                articles=source_articles,
                candidate_count=candidate_count,
                language=language,
            )

        if avoid_terms:
            # Never serve a member a tip promoting their allergen or a
            # declared dislike — drop, don't rewrite.
            before = len(candidates)
            candidates = [
                c for c in candidates
                if not self._mentions_any_term(str(c.get("text", "")), avoid_terms)
            ]
            if len(candidates) < before:
                logger.info(
                    "Dropped %d tip candidate(s) mentioning member avoid-terms.",
                    before - len(candidates),
                )

        did_you_know_detail: List[Dict[str, Any]] = []
        tips_detail: List[Dict[str, Any]] = []
        seen = set()

        for item in candidates:
            if (
                len(did_you_know_detail) >= did_you_know_count
                and len(tips_detail) >= tips_count
            ):
                break
            if not isinstance(item, dict):
                continue

            kind = str(item.get("kind", "")).strip().lower()
            text = str(item.get("text", "")).strip()
            urn = str(item.get("urn", "")).strip()
            passage = str(item.get("passage", "")).strip()
            title = item.get("title", None)
            publication_year = item.get("publication_year", None)

            if kind not in ("tip", "did_you_know") or not text:
                continue
            if not self._is_tip_line_appropriate(text):
                continue
            if not urn or not passage:
                continue

            key = f"{kind}:{text.lower()}"
            if key in seen:
                continue
            seen.add(key)

            record = {
                "text": text,
                "evidence": {
                    "urn": urn,
                    "passage": passage,
                    "title": title if isinstance(title, str) and title.strip() else None,
                    "publication_year": (
                        publication_year
                        if isinstance(publication_year, str)
                        and publication_year.strip()
                        else None
                    ),
                    # Link hints, so the citation resolves even if the rule
                    # itself is no longer publicly readable.
                    "source_type": item.get("source_type") or None,
                    "guide_urn": item.get("guide_urn") or None,
                    "page_no": item.get("page_no") or None,
                    "region": item.get("region") or None,
                    # Who the rule is for, when it names an age group.
                    "age_min_months": item.get("age_min_months"),
                    "age_max_months": item.get("age_max_months"),
                },
            }

            if (
                kind == "did_you_know"
                and len(did_you_know_detail) < did_you_know_count
            ):
                did_you_know_detail.append(record)
            elif kind == "tip" and len(tips_detail) < tips_count:
                tips_detail.append(record)

        # No fallback here; allow regeneration to try a different random pool.
        return {
            "did_you_know": [d["text"] for d in did_you_know_detail],
            "tips": [d["text"] for d in tips_detail],
            "did_you_know_detail": did_you_know_detail,
            "tips_detail": tips_detail,
        }

    def _tip_source_query(self, seed: int, *, branch: str) -> str:
        """Select a varied topical query for daily tip source scouting."""
        offset = 0 if branch == "guidelines" else len(TIP_SOURCE_TOPIC_QUERIES) // 2
        idx = (int(seed) + offset) % len(TIP_SOURCE_TOPIC_QUERIES)
        return TIP_SOURCE_TOPIC_QUERIES[idx]

    def _get_random_tip_source_guidelines(
        self, *, size: int, seed: int, query: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Fetch a randomized pool of dietary guideline rules for tips/facts."""
        try:
            guidelines = self._search_tip_source_guidelines(
                size=size,
                seed=seed,
                query=query,
            )
        except Exception:
            logger.exception(
                "Topic guideline fetch failed for tips; falling back to random search."
            )
            try:
                guidelines = ELASTIC_CLIENT.random_search(
                    index_name=self.GUIDELINES_INDEX_NAME,
                    size=size,
                    seed=seed,
                    filter_query=guideline_tip_pool_query(),
                    source_excludes=GUIDELINE_SOURCE_EXCLUDES,
                )
            except Exception:
                logger.exception("Random guideline fetch failed for tips.")
                return []

        cleaned: List[Dict[str, Any]] = []
        seen_rules = set()
        for guideline in guidelines:
            if not isinstance(guideline, dict):
                continue
            rule_text = self._extract_guideline_rule_text(guideline)
            if len(rule_text) < TIP_SOURCE_GUIDELINE_MIN_RULE_CHARS:
                continue
            if self._mentions_animal_testing(rule_text):
                continue
            key = rule_text.lower()
            if key in seen_rules:
                continue
            seen_rules.add(key)
            cleaned.append(guideline)

        return cleaned[:size]

    def _search_tip_source_guidelines(
        self,
        *,
        size: int,
        seed: int,
        query: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Search a topical-but-randomized guideline pool for daily tips."""
        return ELASTIC_CLIENT.random_search(
            index_name=self.GUIDELINES_INDEX_NAME,
            size=size,
            seed=seed,
            filter_query=guideline_tip_pool_query(query),
            source_excludes=GUIDELINE_SOURCE_EXCLUDES,
        )


    @staticmethod
    def _guideline_link_hints(guideline: dict) -> dict:
        """
        Where a tip's rule lives, carried alongside its id.

        The id alone is only resolvable while the rule is publicly readable. A
        rule that is later archived — or that was never activated — makes the
        citation a dead end, because the client cannot look up which guide or
        page it belonged to. Carrying the guide and page means the link still
        lands somewhere useful.
        """
        pages = [
            ref.get("page_start")
            for ref in (guideline.get("source_refs") or [])
            if isinstance(ref, dict) and ref.get("page_start")
        ]
        page_no = guideline.get("page_no") or (pages[0] if pages else None)
        # And who it is for: the age window, only when the rule names a group
        # (a toddler portion must not read as everyone's).
        age_min, age_max = guideline_age_window(guideline)
        return {
            "source_type": "guideline",
            "guide_urn": guideline.get("guide_urn") or None,
            "page_no": int(page_no) if isinstance(page_no, int) else None,
            "region": guideline.get("guide_region") or None,
            "age_min_months": age_min,
            "age_max_months": age_max,
        }

    def _generate_tip_candidates_from_guidelines(
        self, *, guidelines: List[Dict[str, Any]], candidate_count: int,
        language: str = "en"
    ) -> List[Dict[str, Any]]:
        """Generate tip/fact candidates grounded in dietary guideline rule_text."""
        if not guidelines:
            return []

        guideline_context = self._prepare_tip_guideline_context(guidelines)
        prompt = QA_TIPS_FROM_GUIDELINES.compile(
            candidate_count=candidate_count,
            guideline_context=guideline_context,
            language=language,
        )
        items: List[Any] = []
        try:
            response = self.simple_question_llm.invoke(
                prompt,
                config=build_trace_config(
                    run_name="qa-tips-from-guidelines",
                    tags=["qa", "generated-content", "tips"],
                ),
            )
            parsed = self._parse_tip_candidates_json(response.content)
            parsed_items = parsed.get("items", [])
            if isinstance(parsed_items, list):
                items = parsed_items
        except Exception as e:
            logger.warning(
                "Guideline tip JSON generation failed; using rule_text fallback: %s",
                e,
            )

        valid: List[Dict[str, Any]] = []
        seen = set()
        for item in items:
            if len(valid) >= candidate_count:
                break
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind", "tip")).strip().lower()
            text = str(item.get("text", "")).strip()
            guideline_idx = self._coerce_source_index(
                item.get("guideline", item.get("article")),
                len(guidelines),
            )
            if kind not in ("tip", "did_you_know"):
                continue
            if not text or guideline_idx is None:
                continue
            if self._mentions_animal_testing(
                text
            ) or self._violates_tip_safety_policy(text):
                continue

            guideline = guidelines[guideline_idx - 1]
            rule_text = self._extract_guideline_rule_text(guideline)
            if not rule_text:
                continue

            key = f"{kind}:{text.lower()}"
            if key in seen:
                continue
            seen.add(key)

            valid.append(
                {
                    "kind": kind,
                    "text": text,
                    # The guideline's OWN id (not guide_urn): the UI resolves it
                    # via the catalog to deep-link to the exact guide page the
                    # rule came from (page_no/source_refs). With guide_urn it
                    # could only ever land on page 1.
                    "urn": self._guideline_document_urn(guideline),
                    "passage": self._extract_guideline_passage(guideline),
                    "title": guideline.get("title", None),
                    "publication_year": self._guideline_publication_year(guideline),
                    **self._guideline_link_hints(guideline),
                }
            )

        if len(valid) < candidate_count:
            for fallback in self._generate_rule_based_tip_candidates_from_guidelines(
                guidelines,
                candidate_count=candidate_count - len(valid),
            ):
                key = (
                    f"{fallback.get('kind')}:"
                    f"{str(fallback.get('text', '')).lower()}"
                )
                if key in seen:
                    continue
                valid.append(fallback)
                seen.add(key)
                if len(valid) >= candidate_count:
                    break

        return valid

    def _prepare_tip_guideline_context(
        self, guidelines: List[Dict[str, Any]]
    ) -> str:
        """Prepare compact guideline rule context for tip generation.

        Each rule carries its guide's title and who it applies to, behind a
        note that a tip must name that group: rules are often written for one
        group ("Eating guidelines for 1-4 year olds") without saying so.
        """
        titles = self._guide_titles(guidelines)
        snippets = [APPLIES_TO_NOTE]
        for idx, guideline in enumerate(guidelines, 1):
            rule_text = self._extract_guideline_rule_text(guideline)
            food_groups = guideline.get("food_groups") or []
            target_populations = guideline.get("target_populations") or []
            if isinstance(food_groups, list):
                food_groups_text = ", ".join(str(x) for x in food_groups if x)
            else:
                food_groups_text = str(food_groups)
            if isinstance(target_populations, list):
                populations_text = ", ".join(str(x) for x in target_populations if x)
            else:
                populations_text = str(target_populations)
            guide_title = titles.get(guideline.get("guide_urn") or "", "")
            snippet = (
                f"Guideline {idx}:\n"
                f"- Title: {guideline.get('title', 'N/A')}\n"
                f"- Guide: {guide_title or guideline.get('guide_urn', 'N/A')}\n"
                f"- Region: {guideline.get('guide_region', 'N/A')}\n"
                f"- Food groups: {food_groups_text or 'N/A'}\n"
                f"- Target populations: {populations_text or 'N/A'}\n"
                f"- Applies to: {guideline_applies_to(guideline) or 'not stated'}\n"
                f"- Rule text: {rule_text[:500]}"
            )
            snippets.append(snippet)
        return "\n\n".join(snippets)

    def _generate_rule_based_tip_candidates_from_guidelines(
        self, guidelines: List[Dict[str, Any]], candidate_count: int
    ) -> List[Dict[str, Any]]:
        """Create safe guideline-backed items without relying on model JSON."""
        candidates: List[Dict[str, Any]] = []
        seen = set()

        for guideline in guidelines:
            if len(candidates) >= candidate_count:
                break
            rule_text = self._extract_guideline_rule_text(guideline)
            if not rule_text:
                continue

            source_payload = {
                # Guideline id, not guide_urn — see the LLM branch above.
                "urn": self._guideline_document_urn(guideline),
                "passage": self._extract_guideline_passage(guideline),
                "title": guideline.get("title", None),
                "publication_year": self._guideline_publication_year(guideline),
                **self._guideline_link_hints(guideline),
            }
            for kind, text in (
                ("tip", self._guideline_rule_to_tip(rule_text)),
                ("did_you_know", self._guideline_rule_to_fact(rule_text)),
            ):
                if len(candidates) >= candidate_count:
                    break
                if not text or not self._is_tip_line_appropriate(text):
                    continue
                key = f"{kind}:{text.lower()}"
                if key in seen:
                    continue
                seen.add(key)
                candidates.append({"kind": kind, "text": text, **source_payload})

        return candidates[:candidate_count]

    def _extract_guideline_rule_text(self, guideline: Dict[str, Any]) -> str:
        """Extract normalized rule_text from a guideline document."""
        rule_text = guideline.get("rule_text") or ""
        if not isinstance(rule_text, str):
            rule_text = str(rule_text)
        return " ".join(rule_text.split()).strip()

    def _extract_guideline_passage(self, guideline: Dict[str, Any]) -> str:
        """Use guideline rule_text itself as the grounding passage."""
        rule_text = self._extract_guideline_rule_text(guideline)
        return rule_text[:_TIP_PASSAGE_MAX_CHARS].strip()

    def _guideline_source_urn(self, guideline: Dict[str, Any]) -> str:
        """Return the best stable identifier available for a guideline source."""
        for key in ("guide_urn", "urn", "id", "_id"):
            value = guideline.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        rule_text = self._extract_guideline_rule_text(guideline)
        if rule_text:
            return f"guideline:{uuid.uuid5(uuid.NAMESPACE_URL, rule_text)}"
        return "guidelines"

    def _guideline_document_urn(self, guideline: Dict[str, Any]) -> str:
        """Return a stable identifier for an individual guideline rule."""
        for key in ("id", "_id", "urn", "guide_urn"):
            value = guideline.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        rule_text = self._extract_guideline_rule_text(guideline)
        if rule_text:
            return f"guideline:{uuid.uuid5(uuid.NAMESPACE_URL, rule_text)}"
        return "guideline"

    def _guideline_tags(self, guideline: Dict[str, Any]) -> List[str]:
        """Collect guideline keyword metadata into displayable tags."""
        tags: List[str] = []
        for key in ("food_groups", "target_populations"):
            value = guideline.get(key)
            if isinstance(value, list):
                tags.extend(str(item) for item in value if item)
            elif isinstance(value, str) and value.strip():
                tags.append(value.strip())
        region = guideline.get("guide_region")
        if isinstance(region, str) and region.strip():
            tags.append(region.strip())
        return tags

    def _guideline_publication_year(self, guideline: Dict[str, Any]) -> Optional[str]:
        """Best-effort year-like metadata for guideline evidence."""
        for key in ("applicability_start_date", "created_at", "updated_at"):
            value = guideline.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    def _guideline_rule_to_tip(self, rule_text: str, language: str = "en") -> str:
        """Turn a guideline rule into a concise actionable tip.

        The reshaping below is English string surgery: it matches English
        imperatives ("add ", "avoid ", "choose ") and, when none matches,
        prefixes the line with "Keep in mind that ". Text in any other language
        matches none of them, so every Hungarian or Greek tip came back with an
        English sentence welded to the front of it. Outside English the tip is
        left as the model wrote it.
        """
        text = self._clean_guideline_generated_text(rule_text)
        if (language or "en").strip().lower()[:2] != "en":
            return self._shorten_tip_sentence(text, max_words=18)
        lowered = text.lower()
        if lowered.startswith(
            ("people should ", "adults should ", "children should ")
        ):
            text = re.sub(
                r"^(people|adults|children)\s+should\s+",
                "",
                text,
                flags=re.IGNORECASE,
            )
            text = f"Aim to {text[0].lower()}{text[1:]}" if text else ""
        elif lowered.startswith("it is recommended that "):
            text = text[len("it is recommended that "):]
            text = f"Aim to {text[0].lower()}{text[1:]}" if text else ""
        elif not lowered.startswith(
            (
                "add ",
                "aim ",
                "avoid ",
                "choose ",
                "drink ",
                "eat ",
                "have ",
                "include ",
                "keep ",
                "limit ",
                "make ",
                "prefer ",
                "reduce ",
                "replace ",
                "select ",
                "use ",
            )
        ):
            text = f"Keep in mind that {text[0].lower()}{text[1:]}" if text else ""
        return self._shorten_tip_sentence(text, max_words=18)

    def _guideline_rule_to_fact(self, rule_text: str) -> str:
        """Turn a guideline rule into a concise did-you-know style fact."""
        text = self._clean_guideline_generated_text(rule_text)
        return self._shorten_tip_sentence(text, max_words=18)

    def _clean_guideline_generated_text(self, text: str) -> str:
        """Clean source text before deterministic tip/fact formatting."""
        text = " ".join(str(text).split()).strip(" -:;")
        text = re.sub(
            r"^(guideline|recommendation)\s*[:\-]\s*",
            "",
            text,
            flags=re.IGNORECASE,
        )
        return text

    def _shorten_tip_sentence(self, text: str, *, max_words: int) -> str:
        """Limit fallback text to a short, whole single sentence.

        Returns the first sentence verbatim when it fits within ``max_words``.
        If that sentence is longer than the cap, returns "" so the caller drops
        the candidate rather than emitting a clause cut mid-phrase (e.g.
        "... wholemeal cereals and."), which is grammatically broken and
        changes meaning.
        """
        text = " ".join(str(text).split()).strip()
        if not text:
            return ""

        sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()
        if len(sentence.split()) > max_words:
            return ""
        if sentence and sentence[-1] not in ".!?":
            sentence += "."
        return sentence

    def _coerce_source_index(self, value: Any, max_index: int) -> Optional[int]:
        """Coerce model source references like 1 or '1' into a valid index."""
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            idx = value
        elif isinstance(value, str) and value.strip().isdigit():
            idx = int(value.strip())
        else:
            return None
        if 1 <= idx <= max_index:
            return idx
        return None

    def _get_semantic_tip_source_articles(
        self, *, topics: List[str], size: int
    ) -> List[Dict[str, Any]]:
        """kNN article pool matching the member's topics semantically.

        Uses the same MiniLM embedder as QA retrieval, so "fakes" surfaces
        legume/lentil literature even with zero lexical overlap. Best-effort:
        any failure returns [] and the caller's lexical path takes over.
        """
        if not topics:
            return []
        try:
            vector = self._embed_query("; ".join(topics))
            return ELASTIC_CLIENT.knn_search(
                index_name=self.INDEX_NAME,
                query_vector=vector,
                k=size,
                num_candidates=max(size * 10, 100),
                field="embedding",
                filter_query={
                    "bool": {"must_not": [{"term": {"status": "deleted"}}]}
                },
                source_excludes=["embedding"],
            )
        except Exception:
            logger.exception(
                "Semantic tip source retrieval failed; lexical fallback only."
            )
            return []

    def _get_random_tip_source_articles(
        self, *, size: int, seed: int, query: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Fetch a randomized pool of source articles for tips/facts."""
        try:
            articles = self._search_tip_source_articles(
                size=size,
                seed=seed,
                query=query,
            )
        except Exception:
            logger.exception(
                "Topic article fetch failed for tips; falling back to random search."
            )
            try:
                articles = ELASTIC_CLIENT.random_search(
                    index_name=self.INDEX_NAME,
                    size=size,
                    seed=seed,
                    filter_query={
                        "bool": {"must_not": [{"term": {"status": "deleted"}}]}
                    },
                    source_excludes=["embedding"],
                )
            except Exception:
                logger.exception("Random article fetch failed for tips.")
                return []

        cleaned: List[Dict[str, Any]] = []
        for a in articles:
            if not isinstance(a, dict):
                continue
            abstract = a.get("abstract") or a.get("description") or ""
            if not isinstance(abstract, str):
                abstract = str(abstract)
            abstract = abstract.strip()
            if len(abstract) < TIP_SOURCE_ARTICLE_MIN_ABSTRACT_CHARS:
                continue
            if self._mentions_animal_testing(abstract) or self._mentions_animal_testing(
                a.get("title", "") or ""
            ):
                continue
            cleaned.append(a)

        return cleaned[:size]

    def _search_tip_source_articles(
        self,
        *,
        size: int,
        seed: int,
        query: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Search a topical-but-randomized article pool for daily tips."""
        if not query:
            return ELASTIC_CLIENT.random_search(
                index_name=self.INDEX_NAME,
                size=size,
                seed=seed,
                filter_query={
                    "bool": {"must_not": [{"term": {"status": "deleted"}}]}
                },
                source_excludes=["embedding"],
            )

        body = {
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": query,
                            "fields": [
                                "title^3",
                                "abstract^2",
                                "description^2",
                                "tags",
                            ],
                            "type": "best_fields",
                        }
                    }
                ],
                "must_not": [{"term": {"status": "deleted"}}],
            }
        }
        return ELASTIC_CLIENT.random_search(
            index_name=self.INDEX_NAME,
            size=size,
            seed=seed,
            filter_query=body,
            source_excludes=["embedding"],
        )

    def _generate_tip_candidates_from_articles(
        self, *, articles: List[Dict[str, Any]], candidate_count: int,
        language: str = "en"
    ) -> List[Dict[str, Any]]:
        """Generate tip/fact candidates grounded in a randomized article pool."""
        if not articles:
            return []

        article_context = self._prepare_tip_article_context(articles)
        prompt = QA_TIPS_FROM_ARTICLES.compile(
            candidate_count=candidate_count,
            article_context=article_context,
            language=language,
        )
        response = self.simple_question_llm.invoke(
            prompt,
            config=build_trace_config(
                run_name="qa-tips-from-articles",
                tags=["qa", "generated-content", "tips"],
            ),
        )
        parsed = self._parse_tip_candidates_json(response.content)
        items = parsed.get("items", [])
        if not isinstance(items, list):
            return []

        valid: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind", "tip")).strip().lower()
            text = str(item.get("text", "")).strip()
            article_idx = self._coerce_source_index(
                item.get("article", None),
                len(articles),
            )
            if kind not in ("tip", "did_you_know"):
                continue
            if not text:
                continue
            if article_idx is None:
                continue
            if self._mentions_animal_testing(
                text
            ) or self._violates_tip_safety_policy(text):
                continue
            article = articles[article_idx - 1]
            urn = str(article.get("urn", article.get("_id", "")) or "").strip()
            passage = self._extract_tip_passage(article, text)
            if not urn or not passage:
                continue
            valid.append(
                {
                    "kind": kind,
                    "text": text,
                    "urn": urn,
                    "passage": passage,
                    "title": article.get("title", None),
                    "publication_year": article.get("publication_year", None),
                }
            )

        return valid

    def _extract_tip_passage(self, article: Dict[str, Any], tip_text: str) -> str:
        """Extract a short, best-matching passage from an article abstract/description."""
        abstract = article.get("abstract") or article.get("description") or ""
        if not isinstance(abstract, str):
            abstract = str(abstract)
        abstract = " ".join(abstract.split()).strip()
        if not abstract:
            return ""

        # Split into sentence-like chunks.
        chunks = re.split(r"(?<=[.!?])\s+", abstract)
        chunks = [c.strip() for c in chunks if c and c.strip()]
        if not chunks:
            chunks = [abstract]

        # Token overlap scoring (lightweight).
        stop = {
            "the", "and", "with", "from", "that", "this", "these", "those", "into", "onto",
            "are", "was", "were", "been", "being", "for", "to", "of", "in", "on", "at", "as",
            "a", "an", "or", "by", "it", "its", "their", "they", "them", "we", "you", "your",
        }

        def tokens(s: str) -> set[str]:
            return {
                t
                for t in re.findall(r"[a-zA-Z]{3,}", s.lower())
                if t not in stop
            }

        tip_tokens = tokens(tip_text)
        best = chunks[0]
        best_score = -1
        for c in chunks:
            c_tokens = tokens(c)
            if not c_tokens:
                continue
            score = len(tip_tokens & c_tokens) if tip_tokens else 0
            if score > best_score:
                best_score = score
                best = c

        passage = best
        if len(passage) < _TIP_PASSAGE_MIN_CHARS:
            passage = abstract[:_TIP_PASSAGE_MAX_CHARS]
        passage = passage[:_TIP_PASSAGE_MAX_CHARS].strip()
        return passage

    def _ground_tip_candidates(
        self, candidates: List[Dict[str, Any]], count: int
    ) -> List[str]:
        """Retrieve evidence per candidate and produce grounded safe tips."""
        grounded: List[str] = []
        seen = set()

        for candidate in candidates:
            if len(grounded) >= count:
                break

            if not isinstance(candidate, dict):
                continue

            kind = str(candidate.get("kind", "tip")).strip().lower()
            text = str(candidate.get("text", "")).strip()
            if not text:
                continue

            articles, _ = self._retrieve_articles(text, TIP_GROUNDING_TOP_K)
            if not articles:
                continue

            human_articles = self._filter_human_relevant_articles(articles)
            if not human_articles:
                continue

            grounded_text = self._ground_single_tip(
                kind=kind,
                text=text,
                articles=human_articles,
            )
            if not grounded_text:
                continue

            if self._violates_tip_safety_policy(grounded_text):
                continue
            if self._mentions_animal_testing(grounded_text):
                continue

            key = grounded_text.lower()
            if key in seen:
                continue

            grounded.append(grounded_text)
            seen.add(key)

        return grounded

    def _ground_single_tip(
        self, kind: str, text: str, articles: List[Dict[str, Any]]
    ) -> Optional[str]:
        """Ground a single tip/fact using retrieved article evidence."""
        style = "Did you know?" if kind == "did_you_know" else "Tip:"
        article_context = self._prepare_tip_article_context(articles)
        prompt = QA_TIP_REWRITE.compile(text=text, style=style, article_context=article_context)
        try:
            response = self.simple_question_llm.invoke(
                prompt,
                config=build_trace_config(
                    run_name="qa-tip-rewrite",
                    tags=["qa", "generated-content", "tips"],
                ),
            )
            # Free text straight to the user: reasoning that leaked into
            # content would be rendered as the tip itself.
            output = normalize_model_text(response.content)
            if "insufficient_evidence" in output.lower():
                return None

            if "```" in output:
                output = output.replace("```", "").strip()

            # Force single-line output.
            output = " ".join(output.split())

            if style == "Did you know?" and not output.lower().startswith("did you know?"):
                output = f"Did you know? {output.lstrip(':').strip()}"
            if style == "Tip:" and not output.lower().startswith("tip:"):
                output = f"Tip: {output.lstrip(':').strip()}"

            return output
        except Exception as e:
            logger.error("Error grounding tip candidate: %s", e, exc_info=True)
            return None

    def _prepare_tip_article_context(self, articles: List[Dict[str, Any]]) -> str:
        """Prepare compact article abstract context for tip grounding."""
        snippets = []
        for idx, article in enumerate(articles, 1):
            abstract = (
                article.get("abstract")
                or article.get("description")
                or "No abstract available"
            )
            snippet = (
                f"Article {idx}:\n"
                f"- Title: {article.get('title', 'N/A')}\n"
                f"- Year: {article.get('publication_year', 'N/A')}\n"
                f"- Abstract: {abstract[:700]}"
            )
            snippets.append(snippet)
        return "\n\n".join(snippets)

    def _filter_human_relevant_articles(
        self, articles: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Keep articles that indicate human evidence and exclude animal-only evidence."""
        return [a for a in articles if self._is_human_relevant_article(a)]

    def _is_human_relevant_article(self, article: Dict[str, Any]) -> bool:
        """Heuristic check for human-focused evidence."""
        text_parts = [
            article.get("title", ""),
            article.get("abstract", ""),
            article.get("description", ""),
            article.get("ai_category", ""),
            " ".join(article.get("tags", []) or []),
        ]
        text = " ".join(str(p) for p in text_parts if p).lower()
        if not text:
            return False

        has_human = any(p.search(text) for p in _HUMAN_TERM_PATTERNS)
        has_animal = any(p.search(text) for p in _ANIMAL_TERM_PATTERNS)

        if has_animal:
            return False
        return has_human

    def _mentions_animal_testing(self, text: str) -> bool:
        """Guardrail for animal-testing phrasing in output."""
        normalized = str(text).lower()
        return any(p.search(normalized) for p in _ANIMAL_TERM_PATTERNS)

    def _violates_tip_safety_policy(self, text: str) -> bool:
        """Basic guardrail against medical advice in tips."""
        normalized = text.lower()
        blocked_terms = [
            "diagnose",
            "diagnosis",
            "treat",
            "treatment",
            "cure",
            "prevent disease",
            "medication",
            "prescription",
            "dose",
            "dosage",
            "mg ",
            "iu ",
            "hypertension",
            "diabetes management",
            "cancer",
        ]
        if any(term in normalized for term in blocked_terms):
            return True

        # Catch explicit supplement-dose patterns (e.g. "take 500mg") without
        # blocking common food/nutrition quantities in general tips.
        has_dose_unit = re.search(r"\b\d+\s?(mg|mcg|μg|iu)\b", normalized) is not None
        mentions_supplement = any(
            term in normalized
            for term in ("supplement", "capsule", "pill", "tablet", "take ")
        )
        if has_dose_unit and mentions_supplement:
            return True

        return False

    def _format_tips_payload(
        self,
        items: List[str],
        tips_count: int,
        did_you_know_count: int,
    ) -> Dict[str, List[str]]:
        """Split mixed lines into did_you_know and tips lists."""
        did_you_know, tips = self._split_tip_items(
            items,
            tips_count=tips_count,
            did_you_know_count=did_you_know_count,
        )
        return {"did_you_know": did_you_know, "tips": tips}

    def _is_tips_payload_appropriate(
        self,
        payload: Dict[str, Any],
        tips_count: int,
        did_you_know_count: int,
    ) -> bool:
        """Validate final tip payload before returning/caching it."""
        did_you_know = payload.get("did_you_know", [])
        tips = payload.get("tips", [])

        if not isinstance(did_you_know, list) or not isinstance(tips, list):
            return False

        if len(did_you_know) < did_you_know_count or len(tips) < tips_count:
            return False

        for item in did_you_know + tips:
            if not self._is_tip_line_appropriate(item):
                return False

        return True

    def _is_tip_line_appropriate(self, text: str) -> bool:
        """Validate one line against animal and medical guardrails."""
        if not isinstance(text, str):
            return False
        normalized = text.strip()
        if not normalized:
            return False
        if self._mentions_animal_testing(normalized):
            return False
        if self._violates_tip_safety_policy(normalized):
            return False
        return True

    def _normalize_tips_payload(
        self,
        payload: Dict[str, Any],
        tips_count: int,
        did_you_know_count: int,
        *,
        fill_with_fallback: bool = True,
        language: str = "en",
    ) -> Dict[str, Any]:
        """Normalize cached/new payloads to did_you_know + tips shape."""
        # If detailed items exist, prefer them as the source of truth.
        details_dyk = payload.get("did_you_know_detail", [])
        details_tips = payload.get("tips_detail", [])
        if isinstance(details_dyk, list) and isinstance(details_tips, list) and (
            details_dyk or details_tips
        ):
            did_you_know = []
            tips = []
            for item in details_dyk:
                if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                    item["text"] = self._naturalize_tip_detail_text(
                        kind="did_you_know",
                        text=item["text"],
                        evidence=item.get("evidence"),
                        language=language,
                    )
                    did_you_know.append(item["text"].strip())
            for item in details_tips:
                if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                    item["text"] = self._naturalize_tip_detail_text(
                        kind="tip",
                        text=item["text"],
                        evidence=item.get("evidence"),
                        language=language,
                    )
                    tips.append(item["text"].strip())
            payload["did_you_know"] = did_you_know[:did_you_know_count]
            payload["tips"] = tips[:tips_count]
            return payload

        payload["did_you_know_detail"] = details_dyk
        payload["tips_detail"] = details_tips

        raw_did_you_know = payload.get("did_you_know", [])
        raw_tips = payload.get("tips", [])

        if not isinstance(raw_did_you_know, list):
            raw_did_you_know = []
        if not isinstance(raw_tips, list):
            raw_tips = []

        combined_items: List[str] = []
        for item in raw_did_you_know:
            if isinstance(item, str) and item.strip():
                combined_items.append(f"Did you know? {item.strip()}")
        for item in raw_tips:
            if isinstance(item, str) and item.strip():
                combined_items.append(item.strip())

        did_you_know, tips = self._split_tip_items(
            combined_items,
            tips_count=tips_count,
            did_you_know_count=did_you_know_count,
            fill_with_fallback=fill_with_fallback,
        )
        payload["did_you_know"] = did_you_know
        payload["tips"] = tips
        return payload

    def _naturalize_tip_detail_text(
        self,
        *,
        kind: str,
        text: str,
        evidence: Any,
        language: str = "en",
    ) -> str:
        """Clean old mechanical tip/fact wording while leaving evidence intact."""
        source_text = str(text or "").strip()
        passage = None
        if isinstance(evidence, dict):
            raw_passage = evidence.get("passage")
            if isinstance(raw_passage, str) and raw_passage.strip():
                passage = raw_passage.strip()

        lowered = source_text.lower()
        mechanical_prefixes = (
            "dietary guides advise:",
            "use dietary guide advice:",
            "did you know?",
            "tip:",
        )
        if passage and lowered.startswith(mechanical_prefixes):
            source_text = passage
        else:
            for prefix in mechanical_prefixes:
                if lowered.startswith(prefix):
                    source_text = source_text[len(prefix):].strip(" :")
                    break

        if kind == "did_you_know":
            return self._guideline_rule_to_fact(source_text)
        return self._guideline_rule_to_tip(source_text, language=language)

    def _normalize_tip_details(
        self,
        payload: Dict[str, Any],
        *,
        tips_count: int,
        did_you_know_count: int,
        language: str = "en",
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Normalize `*_detail` arrays, and synthesize them for fallback-only payloads."""
        did_you_know_detail = payload.get("did_you_know_detail", [])
        tips_detail = payload.get("tips_detail", [])

        def _coerce(items: Any, max_count: int) -> List[Dict[str, Any]]:
            if not isinstance(items, list):
                return []
            out: List[Dict[str, Any]] = []
            for it in items:
                if not isinstance(it, dict):
                    continue
                text = it.get("text")
                evidence = it.get("evidence", None)
                if not isinstance(text, str) or not text.strip():
                    continue
                if evidence is not None and not isinstance(evidence, dict):
                    evidence = None
                out.append({"text": text.strip(), "evidence": evidence})
                if len(out) >= max_count:
                    break
            return out

        did_you_know_detail = _coerce(did_you_know_detail, did_you_know_count)
        tips_detail = _coerce(tips_detail, tips_count)

        # If we don't have detailed evidence (e.g. fallback tips), synthesize entries
        # with `evidence=None` so clients have a consistent shape.
        if len(did_you_know_detail) < did_you_know_count:
            for text in payload.get("did_you_know", [])[:did_you_know_count]:
                if len(did_you_know_detail) >= did_you_know_count:
                    break
                if isinstance(text, str) and text.strip():
                    did_you_know_detail.append({"text": text.strip(), "evidence": None})
        if len(tips_detail) < tips_count:
            for text in payload.get("tips", [])[:tips_count]:
                if len(tips_detail) >= tips_count:
                    break
                if isinstance(text, str) and text.strip():
                    tips_detail.append({"text": text.strip(), "evidence": None})

        return did_you_know_detail[:did_you_know_count], tips_detail[:tips_count]

    def _split_tip_items(
        self,
        items: List[str],
        tips_count: int,
        did_you_know_count: int,
        *,
        fill_with_fallback: bool = True,
    ) -> Tuple[List[str], List[str]]:
        """Classify mixed tip strings into fact and tip arrays."""
        did_you_know: List[str] = []
        tips: List[str] = []
        seen = set()

        for item in items:
            if not isinstance(item, str):
                continue
            text = " ".join(item.split()).strip()
            if not text:
                continue

            lower_text = text.lower()
            if lower_text.startswith("did you know?"):
                kind = "did_you_know"
                value = text[len("did you know?"):].strip(" :")
            elif lower_text.startswith("tip:"):
                kind = "tip"
                value = text[len("tip:"):].strip(" :")
            else:
                kind = "tip"
                value = text

            if not value:
                continue
            if not self._is_tip_line_appropriate(value):
                continue

            key = f"{kind}:{value.lower()}"
            if key in seen:
                continue
            seen.add(key)

            if kind == "did_you_know" and len(did_you_know) < did_you_know_count:
                did_you_know.append(value)
            elif kind == "tip" and len(tips) < tips_count:
                tips.append(value)

            if (
                len(did_you_know) >= did_you_know_count
                and len(tips) >= tips_count
            ):
                break

        if fill_with_fallback:
            missing_did_you_know = max(did_you_know_count - len(did_you_know), 0)
            missing_tips = max(tips_count - len(tips), 0)
            if missing_did_you_know > 0 or missing_tips > 0:
                fallback_items = self._generate_fallback_tips(
                    tips_count=missing_tips,
                    did_you_know_count=missing_did_you_know,
                )
                for fallback_item in fallback_items:
                    if not isinstance(fallback_item, str):
                        continue
                    text = " ".join(fallback_item.split()).strip()
                    if not text:
                        continue
                    lower_text = text.lower()
                    if lower_text.startswith("did you know?"):
                        value = text[len("did you know?"):].strip(" :")
                        key = f"did_you_know:{value.lower()}"
                        if (
                            value
                            and key not in seen
                            and len(did_you_know) < did_you_know_count
                        ):
                            did_you_know.append(value)
                            seen.add(key)
                    elif lower_text.startswith("tip:"):
                        value = text[len("tip:"):].strip(" :")
                        key = f"tip:{value.lower()}"
                        if value and key not in seen and len(tips) < tips_count:
                            tips.append(value)
                            seen.add(key)
                    if (
                        len(did_you_know) >= did_you_know_count
                        and len(tips) >= tips_count
                    ):
                        break

        return did_you_know, tips

    def _parse_questions_json(self, content: Any) -> Dict[str, Any]:
        """Parse JSON question payload from model output."""
        text = normalize_model_text(content)

        if "```json" in text:
            text = text.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in text:
            text = text.split("```", 1)[1].split("```", 1)[0].strip()

        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        try:
            return json.loads(text)
        except Exception:
            # Common model failure mode: trailing commas.
            fixed = re.sub(r",\s*([}\]])", r"\1", text)
            if fixed != text:
                return json.loads(fixed)
            if json5 is None:
                raise
            return json5.loads(text)

    def _parse_tip_candidates_json(self, content: Any) -> Dict[str, Any]:
        """Parse JSON tip candidate payload from model output."""
        text = normalize_model_text(content)
        if not text:
            return {"items": []}

        if "```json" in text:
            text = text.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in text:
            text = text.split("```", 1)[1].split("```", 1)[0].strip()

        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        candidates = [text]
        extracted = self._extract_first_json_object(text)
        if extracted and extracted != text:
            candidates.append(extracted)

        last_error: Optional[Exception] = None
        for candidate in candidates:
            if not candidate.strip():
                continue
            fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
            for variant in (candidate, fixed):
                try:
                    return json.loads(variant)
                except Exception as e:
                    last_error = e
                if json5 is not None:
                    try:
                        return json5.loads(variant)
                    except Exception as e:
                        last_error = e

        logger.warning(
            "Unable to parse tip candidate JSON; using empty candidates: %s",
            last_error,
        )
        return {"items": []}

    def _extract_first_json_object(self, text: str) -> str:
        """Extract the first balanced JSON object from text when possible."""
        start = text.find("{")
        if start < 0:
            return text

        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(text)):
            char = text[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]

        return text[start:]

    # Emergency starter pools per language: the LLM path localizes via the
    # prompt, but the static fallback must not answer a Slovene UI in English.
    # Everyday, household-friendly phrasing (RCSI/Claire feedback), including
    # the food-safety/food-waste angle. Unlisted languages fall back to "en".
    FALLBACK_STARTER_QUESTIONS: Dict[str, List[str]] = {
        "en": [
            "Are frozen vegetables as healthy as fresh ones?",
            "Is brown bread really better than white bread?",
            "What foods are high in fibre?",
            "Does drinking coffee count toward my daily water?",
            "Are eggs good or bad for you?",
            "Is it better to eat fruit or drink fruit juice?",
            "What are some good sources of protein?",
            "How much salt is too much in a day?",
            "Are all fats bad for you?",
            "Is honey healthier than sugar?",
            "How long can I keep chicken in the fridge?",
            "How can I reduce food waste at home?",
            "Can I refreeze food after it has thawed?",
            "How long are leftovers safe to eat?",
        ],
        "sl": [
            "Ali je zamrznjena zelenjava enako zdrava kot sveža?",
            "Ali je črn kruh res boljši od belega?",
            "Katera živila vsebujejo veliko vlaknin?",
            "Ali kava šteje k dnevnemu vnosu vode?",
            "So jajca dobra ali slaba za zdravje?",
            "Je bolje jesti sadje ali piti sadni sok?",
            "Kateri so dobri viri beljakovin?",
            "Koliko soli na dan je preveč?",
            "So vse maščobe škodljive?",
            "Je med bolj zdrav od sladkorja?",
            "Kako dolgo lahko hranim piščanca v hladilniku?",
            "Kako lahko doma zmanjšam zavržke hrane?",
            "Ali lahko odtajano hrano ponovno zamrznem?",
            "Kako dolgo so ostanki hrane še varni za uživanje?",
        ],
        "hu": [
            "A fagyasztott zöldség ugyanolyan egészséges, mint a friss?",
            "A barna kenyér tényleg jobb, mint a fehér?",
            "Milyen ételekben van sok rost?",
            "A kávé beleszámít a napi folyadékbevitelbe?",
            "A tojás jó vagy rossz az egészségnek?",
            "Jobb gyümölcsöt enni vagy gyümölcslevet inni?",
            "Mik a jó fehérjeforrások?",
            "Mennyi só számít túl soknak naponta?",
            "Minden zsír káros?",
            "A méz egészségesebb, mint a cukor?",
            "Meddig tartható a csirkehús a hűtőben?",
            "Hogyan csökkenthetem otthon az ételpazarlást?",
            "Újrafagyaszthatom a kiolvasztott ételt?",
            "Meddig ehetők biztonságosan a maradékok?",
        ],
    }

    def _generate_fallback_questions(
        self, count: int, language: str = "en"
    ) -> List[str]:
        """Emergency fallback without an LLM, localized to the UI language."""
        lang = (language or "en").strip().lower().split("-")[0]
        pool = list(
            self.FALLBACK_STARTER_QUESTIONS.get(
                lang, self.FALLBACK_STARTER_QUESTIONS["en"]
            )
        )
        random.shuffle(pool)
        selected = self._normalize_simple_questions(pool, count=count)

        while len(selected) < count:
            idx = len(selected) + 1
            selected.append(f"What are some everyday healthy snacks? ({idx})")

        return selected[:count]

    def _generate_fallback_tips(
        self, tips_count: int, did_you_know_count: int
    ) -> List[str]:
        """Emergency fallback tip generator."""
        tip_actions = [
            "Tip: Make vegetables or fruit a visible part of meals.",
            "Tip: Choose whole-grain breads, rice, or pasta more often.",
            "Tip: Make water your usual drink with meals.",
            "Tip: Include beans, lentils, fish, eggs, or lean meats for protein.",
        ]
        did_you_know_facts = [
            "Did you know? Dietary guides commonly emphasize vegetables, fruit, grains, and protein foods.",
            "Did you know? Many food guides recommend choosing mostly unsaturated oils and spreads.",
            "Did you know? Whole-grain foods are a recurring theme across dietary guides.",
            "Did you know? Food guides often recommend limiting sugary drinks.",
        ]

        random.shuffle(tip_actions)
        random.shuffle(did_you_know_facts)

        selected_tips = tip_actions[:tips_count]
        while len(selected_tips) < tips_count:
            idx = len(selected_tips) + 1
            selected_tips.append(
                f"Tip: Build one balanced plate with protein, fiber, and color. ({idx})"
            )

        selected_did_you_know = did_you_know_facts[:did_you_know_count]
        while len(selected_did_you_know) < did_you_know_count:
            idx = len(selected_did_you_know) + 1
            selected_did_you_know.append(
                f"Did you know? Whole foods often deliver multiple nutrients together. ({idx})"
            )

        mixed = selected_tips + selected_did_you_know
        random.shuffle(mixed)
        return mixed

    def _validate_request(self, request: QARequest) -> None:
        """Validate request parameters."""
        if request.mode == "advanced" and request.model:
            if request.model not in AVAILABLE_GROQ_MODELS:
                raise InvalidError(
                    detail=f"Model '{request.model}' is not available. "
                    f"Choose from: {AVAILABLE_GROQ_MODELS}",
                    extra={"available_models": AVAILABLE_GROQ_MODELS},
                )

    def _resolve_model(self, request: QARequest) -> str:
        """Determine the effective model to use."""
        if request.mode == "advanced" and request.model:
            return request.model
        # The configured default; an ablation request may swap it.
        return config.settings.get("QA_DEFAULT_MODEL") or DEFAULT_GROQ_MODEL

    def _build_cache_key(
        self,
        request: QARequest,
        *,
        question: Optional[str] = None,
        effective_retriever: Optional[str] = None,
        user_context: Optional[QAUserContext] = None,
    ) -> str:
        """Generate cache key from question + effective settings."""
        from services.qa_pipeline.ranking import ranking_config

        effective_question = question or request.question
        retriever = effective_retriever or self._resolve_retriever(request)
        context = user_context.model_dump(exclude_none=True) if user_context else {}
        data: Dict[str, Any] = {
            # v5: entries no longer carry the asker's thread, summary or
            # context, and failures are not cached. A v4 entry may hold both.
            "version": 5,
            "question": effective_question.strip().lower(),
            "mode": request.mode,
            "model": self._resolve_model(request),
            "rag_enabled": retriever != "no_rag",
            "retriever": retriever,
            "top_k": request.top_k,
            "expertise_level": request.expertise_level,
            "experience_group": request.experience_group,
            "language": request.language,
            "user_context": context,
            # A pipeline switch or ranking retune must miss the old cache:
            # the same question now legitimately produces a different answer.
            "pipeline": config.settings.get("QA_PIPELINE_MODE", "agentic"),
            "ranking": ranking_config(),
        }
        # A claim and a question with the same words are different requests
        # (the claim's answer carries a verdict). Only added for non-default
        # intents, so every existing cache entry keeps its key.
        intent = getattr(request, "intent", "answer") or "answer"
        if intent != "answer":
            data["intent"] = intent
        # An ablated answer must never be served to anyone else. Only added
        # when present, so every existing cache entry keeps its key.
        from services.qa_pipeline.ablation import current as ablation_overlay

        overlay = ablation_overlay()
        if overlay:
            data["ablation"] = overlay
        return self.cache_manager.generate_cache_key(prefix="qa", data=data)

    def _should_generate_dual_answer(self, question: str) -> bool:
        """Decide whether to generate a dual answer for A/B testing."""
        question_lower = question.lower()

        ambiguity_matches = sum(
            1 for kw in AMBIGUITY_KEYWORDS if kw in question_lower
        )

        if ambiguity_matches >= 2:
            probability = 0.25
        elif ambiguity_matches >= 1:
            probability = 0.20
        else:
            probability = 0.15

        return random.random() < probability

    def _select_dual_strategy(self) -> Tuple[str, Dict, Dict]:
        """Select a random A/B testing strategy."""
        return random.choice(DUAL_ANSWER_STRATEGIES)

    def _generate_secondary_answer(
        self,
        request: QARequest,
        articles: List[Dict[str, Any]],
        request_id: str,
        *,
        question: Optional[str] = None,
        retriever: str = "rag",
        user_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[QAAnswer, DualAnswerFeedback, str]:
        """Generate a secondary answer using a different configuration.

        Returns:
            Tuple of (secondary_answer, dual_feedback, strategy_name)
        """
        strategy_name, primary_cfg, secondary_cfg = self._select_dual_strategy()

        secondary_model = secondary_cfg.get("model", DEFAULT_GROQ_MODEL)
        secondary_temp = secondary_cfg.get("temperature", 0.3)
        secondary_top_k = secondary_cfg.get("top_k", request.top_k)
        answer_question = question or request.question
        retrieval_user_context = (
            QAUserContext(**user_context) if isinstance(user_context, dict) else None
        )

        logger.info(
            "Generating dual answer (strategy=%s) for request %s",
            strategy_name, request_id,
        )

        from agents.qa_agent import QAAgent

        secondary_agent = QAAgent(
            model=secondary_model,
            temperature=secondary_temp,
            trace_context=_request_trace_context(request),
        )

        # If strategy varies top_k, re-retrieve articles
        secondary_articles = articles
        if (
            retriever != "no_rag"
            and "top_k" in secondary_cfg
            and secondary_cfg["top_k"] != request.top_k
        ):
            secondary_articles, _ = self._retrieve_articles(
                answer_question,
                secondary_cfg["top_k"],
                retriever=retriever,
                user_context=retrieval_user_context,
            )

        if secondary_articles:
            secondary_answer, _ = secondary_agent.generate_answer_with_rag(
                question=answer_question,
                articles=secondary_articles,
                expertise_level=request.expertise_level,
                language=request.language,
                retriever=retriever,
                user_context=user_context,
            )
        else:
            secondary_answer, _ = secondary_agent.generate_answer_without_rag(
                question=answer_question,
                expertise_level=request.expertise_level,
                language=request.language,
                user_context=user_context,
            )

        primary_label = (
            f"model:{DEFAULT_GROQ_MODEL}, temp:0.3, top_k:{request.top_k}"
        )
        secondary_label = (
            f"model:{secondary_model}, temp:{secondary_temp}, "
            f"top_k:{secondary_top_k}"
        )

        feedback = DualAnswerFeedback(
            request_id=request_id,
            answer_a_label=primary_label,
            answer_b_label=secondary_label,
        )

        return secondary_answer, feedback, strategy_name

    async def submit_feedback(
        self, feedback: QAFeedbackRequest
    ) -> QAFeedbackResponse:
        """Store user feedback to PostgreSQL."""
        from backend.postgres import POSTGRES_ASYNC_SESSION_FACTORY
        from models.db import QAFeedbackRecord

        feedback_mode = (
            "ab_preference" if feedback.preferred_answer is not None else "general"
        )
        try:
            factory = POSTGRES_ASYNC_SESSION_FACTORY()
            async with factory() as session:
                record = QAFeedbackRecord(
                    request_id=uuid.UUID(feedback.request_id),
                    preferred_answer=feedback.preferred_answer,
                    helpfulness=feedback.helpfulness,
                    target_answer=feedback.target_answer,
                    feedback_mode=feedback_mode,
                    reason=feedback.reason,
                    user_id=feedback.user_id,
                    member_id=feedback.member_id,
                    correlation_id=obs_context.get_request_id(),
                )
                session.add(record)
                await session.commit()
                # Mirrored to the gateway so an expert sees this alongside
                # FoodChat's thumbs and the platform widget, instead of in a
                # third table nothing joins.
                wf_telemetry.TELEMETRY.feedback(
                    target_type="qa_answer",
                    target_id=str(feedback.request_id),
                    rating_kind="ab" if feedback.preferred_answer else "helpful",
                    rating_value=(
                        feedback.preferred_answer or feedback.helpfulness
                    ),
                    reason=feedback.reason,
                    user_id=feedback.user_id,
                    member_id=feedback.member_id,
                    app=APP_NAME,
                )
                logger.info(
                    "Recorded QA feedback for request %s: mode=%s, preference=%s, helpfulness=%s, target=%s",
                    feedback.request_id,
                    feedback_mode,
                    feedback.preferred_answer,
                    feedback.helpfulness,
                    feedback.target_answer,
                )
        except Exception as e:
            logger.error(
                "Failed to persist QA feedback for request %s: %s",
                feedback.request_id, e, exc_info=True,
            )

        return QAFeedbackResponse(
            request_id=feedback.request_id,
            status="recorded",
            message="Thank you for your feedback.",
        )
