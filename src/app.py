"""FoodScholar API - Main Application."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import logging
import access
import identity
import logsys
import obs_context
import wf_telemetry
import threading
import uvicorn
from contextlib import asynccontextmanager
from sqlalchemy import text

from routers.generic import install_error_handler
from api.v1 import search, sessions, enrich, qa, guidelines, integrator, graph, privacy
from backend.db_init import init_db
from workers.enrichment_worker import (
    start_background_worker,
    stop_background_worker,
    get_worker,
)
from workers.enrichment_job_worker import (
    start_enrichment_job_worker,
    stop_enrichment_job_worker,
    get_enrichment_job_worker,
)
from workers.guideline_extraction_worker import (
    start_guideline_worker,
    stop_guideline_worker,
    get_guideline_worker,
)
from workers.guideline_enrichment_worker import (
    start_guideline_enrichment_worker,
    stop_guideline_enrichment_worker,
)
from workers.guide_export_worker import (
    start_guide_export_worker,
    stop_guide_export_worker,
    get_guide_export_worker,
)
from config import config

# Initialize logger
logger = logging.getLogger(__name__)

# Set when startup has finished (database reachable, workers started); read by
# the readiness probe.
_STARTUP = {"done": False}
logsys.configure()
# Every log line carries the gateway's correlation id for the request that
# caused it, so one user action can be followed across services.
obs_context.install_log_filter()
# Report answered questions and model spend back to the gateway, which
# owns the analytics store. No-op unless ANALYTICS_ENABLED and an ingest
# secret are both set.
wf_telemetry.TELEMETRY.start(app="foodscholar")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    # Startup
    identity.log_startup_mode()
    # A larger pool for asyncio.to_thread (blocking ES, Redis, embedder and
    # platform calls on the request path). The default, cpu+4, is a handful of
    # threads that a few slow upstream calls could pin.
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(
            max_workers=max(int(config.settings.get("API_THREADPOOL_WORKERS", 64)), 4),
            thread_name_prefix="api",
        )
    )
    init_db()

    # Open the knowledge graph stores, if this deployment serves the graph.
    # Deliberately not a reindex: the browse index is built by an explicit
    # POST /graph/reindex after an offline graph build, so a rolling restart
    # cannot kick off one projection per replica. A missing index is logged
    # here and reported by /health rather than discovered by a user.
    if config.settings["KG_ENABLED"]:
        try:
            from services import kg_projector, kg_service

            logger.info("Knowledge graph: %s", kg_service.info())
            kg_status = kg_projector.status()
            if kg_status.get("built"):
                logger.info(
                    "Knowledge graph browse index ready: %s documents, build %s",
                    kg_status.get("documents"), kg_status.get("graph_version"),
                )
            else:
                logger.warning(
                    "Knowledge graph browse index is missing - browse routes will "
                    "answer 503 until POST /api/v1/graph/reindex runs."
                )
        except Exception as exc:
            # The graph is one feature among many; it must not stop the rest
            # of the service from starting.
            logger.error("Knowledge graph unavailable at startup: %s", exc)
    
    from backend.postgres import POSTGRES_ASYNC_ENGINE
    eng = POSTGRES_ASYNC_ENGINE()
    async with eng.connect() as conn:
        await conn.execute(text("SELECT 1"))
    logger.info("Database connection OK")

    if config.settings["ENABLE_BACKGROUND_WORKER"]:
        logger.info("Starting background enrichment worker...")
        start_background_worker()
    if config.settings["ENABLE_ENRICHMENT_JOB_WORKER"]:
        logger.info("Starting selective enrichment job worker...")
        start_enrichment_job_worker()
    if config.settings["ENABLE_GUIDELINE_EXTRACTION_WORKER"]:
        logger.info("Starting guideline extraction worker...")
        start_guideline_worker()
    if config.settings.get("ENABLE_GUIDELINE_ENRICHMENT_WORKER", True):
        logger.info("Starting guideline enrichment worker...")
        start_guideline_enrichment_worker()
    if config.settings.get("ENABLE_GUIDE_EXPORT_WORKER", True):
        logger.info("Starting guide export worker...")
        start_guide_export_worker()

    # Idempotently sync prompts to Langfuse in the background. Non-blocking:
    # app startup never waits on (or fails due to) Langfuse availability.
    # No-op when Langfuse is disabled. Safe to run on every pod start.
    def _seed_prompts() -> None:
        try:
            from backend.prompts import sync_prompts
            result = sync_prompts()
            if any(result.values()):
                logger.info("Langfuse prompt sync: %s", result)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Langfuse prompt sync failed: %s", exc)

    threading.Thread(
        target=_seed_prompts, name="langfuse-prompt-sync", daemon=True
    ).start()

    _STARTUP["done"] = True
    yield
    _STARTUP["done"] = False

    # Shutdown
    if config.settings["ENABLE_BACKGROUND_WORKER"]:
        logger.info("Stopping background enrichment worker...")
        stop_background_worker()
    if config.settings["ENABLE_ENRICHMENT_JOB_WORKER"]:
        logger.info("Stopping selective enrichment job worker...")
        stop_enrichment_job_worker()
    if config.settings["ENABLE_GUIDELINE_EXTRACTION_WORKER"]:
        logger.info("Stopping guideline extraction worker...")
        stop_guideline_worker()
    if config.settings.get("ENABLE_GUIDELINE_ENRICHMENT_WORKER", True):
        logger.info("Stopping guideline enrichment worker...")
        stop_guideline_enrichment_worker()
    if config.settings.get("ENABLE_GUIDE_EXPORT_WORKER", True):
        logger.info("Stopping guide export worker...")
        stop_guide_export_worker()

    if config.settings["KG_ENABLED"]:
        from services import kg_service
        kg_service.shutdown()

    logger.info("App shutdown: closing DB connections")
    from backend.postgres import PostgresConnectionSingleton
    await PostgresConnectionSingleton.close()
    logger.info("DB connections closed")

    # Flush any buffered Langfuse traces (no-op when observability is disabled)
    from backend.langfuse import flush_langfuse
    flush_langfuse()


# Initialize FastAPI app
app = FastAPI(
    lifespan=lifespan,
    title="FoodScholar API",
    description="""
FoodScholar: AI-powered scientific literature assistant for food science.

## Features

### Search Summaries
- Multi-document synthesis of scientific articles
- Citation-backed findings with confidence levels
- Expertise-level adjusted summaries (beginner/intermediate/expert)
- Intelligent caching for performance

### Question Answering
- Non-contextual Q&A with semantic article retrieval
- Simple mode (automatic RAG) and advanced mode (custom model/RAG selection)
- A/B testing with dual-answer feedback

### Chat Sessions
- Conversational interface for food and nutrition questions
- Context-aware responses with memory
- Structured fact extraction with references

## API Organization

- `/api/v1/search` - Search summarization endpoints
- `/api/v1/qa` - Question answering endpoints
- `/api/v1/sessions` - Chat session management
    - `/api/v1/guidelines` - Guideline extraction from downloaded artifact PDFs
    """,
    version="1.0.0",
    debug=config.settings["DEBUG"],
    # Every route's declared access policy (access.py), applied once the
    # gateway's identity assertions are switched on.
    dependencies=[Depends(access.enforce_route_policy)],
)

# Cross-origin access only for origins listed in CORS_ALLOW_ORIGINS. The UI
# reaches FoodScholar through the gateway, never from the browser, so the
# default is none. ("*" with credentials, as before, let any web page drive
# this API from a visitor's browser.)
_cors_origins = config.settings.get("CORS_ALLOW_ORIGINS") or []
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials="*" not in _cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

# Verify the gateway's signed identity once per request (identity.py). A
# no-op until FOODSCHOLAR_ASSERTION_SECRET is set.
app.add_middleware(identity.IdentityMiddleware)

# Adopt the gateway's X-Request-Id (or mint one for a direct caller). Added
# last, so it sits outermost and the id exists before anything else can log.
app.add_middleware(obs_context.RequestContextMiddleware)

# Install error handlers
install_error_handler(app)

# Include routers
app.include_router(search.router, prefix="/api/v1")
app.include_router(sessions.router, prefix="/api/v1")
app.include_router(enrich.router, prefix="/api/v1")
app.include_router(qa.router, prefix="/api/v1")
app.include_router(guidelines.router, prefix="/api/v1")
app.include_router(integrator.router, prefix="/api/v1")
app.include_router(graph.router, prefix="/api/v1")
app.include_router(privacy.router, prefix="/api/v1")


@app.get("/")
async def root():
    """Root endpoint - API information."""
    return {
        "service": "FoodScholar API",
        "version": "1.0.0",
        "description": "AI-powered scientific literature assistant for food science",
        "endpoints": {
            "search_summaries": "/api/v1/search/summarize",
            "enrich_article": "/api/v1/enrich/article",
            "enrich_catalog_article": "/api/v1/enrich/articles/{urn}",
            "enrich_catalog_articles_batch": "/api/v1/enrich/articles",
            "enrich_job_statuses": "/api/v1/enrich/jobs",
            "enrich_worker_status": "/api/v1/enrich/worker",
            "enrich_worker_pause": "/api/v1/enrich/worker/pause",
            "qa_ask": "/api/v1/qa/ask",
            "qa_feedback": "/api/v1/qa/feedback",
            "qa_models": "/api/v1/qa/models",
            "qa_questions": "/api/v1/qa/questions",
            "qa_tips_of_the_day": "/api/v1/qa/tips",
            "guideline_extract": "/api/v1/guidelines/extract/{artifact_uuid}",
            "guideline_extract_status": "/api/v1/guidelines/extract/{artifact_uuid}",
            "guideline_import": "/api/v1/guidelines/import/{artifact_uuid}",
            "guideline_storage": "/api/v1/guidelines/storage/{artifact_uuid}",
            "guideline_worker_status": "/api/v1/guidelines/worker/status",
            "trending": "/api/v1/search/trending",
            "chat": "/api/v1/sessions/chat",
            "graph_summary": "/api/v1/graph/summary",
            "graph_facets": "/api/v1/graph/facets",
            "graph_node": "/api/v1/graph/nodes/{node_id}",
            "graph_search": "/api/v1/graph/search",
            "graph_suggest": "/api/v1/graph/suggest",
            "graph_stream": "/api/v1/graph/stream",
            "graph_stream_expand": "/api/v1/graph/stream/expand",
            "graph_entities": "/api/v1/graph/entities",
            "graph_reindex": "/api/v1/graph/reindex",
            "docs": "/docs",
            "health": "/health",
        },
    }


@app.get("/health/live")
async def health_live():
    """Liveness probe: the process and its event loop answer. No I/O.

    Point the liveness probe here, not at /health: a slow dependency must not
    get the pod restarted, only a wedged process.
    """
    return {"status": "alive"}


async def _check(name: str, fn, timeout: float = 2.0) -> dict:
    try:
        await asyncio.wait_for(asyncio.to_thread(fn), timeout=timeout)
        return {"ok": True}
    except Exception as exc:  # reported, never raised
        return {"ok": False, "error": exc.__class__.__name__}


def _redis_ping() -> None:
    from backend.redis import RedisClientSingleton

    RedisClientSingleton().client.ping()


def _postgres_ping() -> None:
    from backend.postgres import POSTGRES_SYNC_ENGINE

    with POSTGRES_SYNC_ENGINE().connect() as conn:
        conn.execute(text("SELECT 1"))


@app.get("/health/ready")
async def health_ready():
    """Readiness probe: startup finished; dependency checks reported.

    503 until startup has completed. Redis and Postgres are checked with a
    2-second bound each and reported, but they do not fail readiness: the
    service still answers questions without either (thread memory and
    persistence degrade), and taking the only replica out of the Service
    would turn a degraded answer into no answer.
    """
    checks = {
        "redis": await _check("redis", _redis_ping),
        "postgres": await _check("postgres", _postgres_ping),
    }
    body = {"status": "ready" if _STARTUP["done"] else "starting", "checks": checks}
    return JSONResponse(body, status_code=200 if _STARTUP["done"] else 503)


@app.get("/health")
async def health_check():
    """Health check endpoint (informational; probes use /health/live and /health/ready)."""
    health_data = {
        "status": "healthy",
        "service": "FoodScholar",
        "version": "1.0.0",
        "cache_enabled": config.settings["CACHE_ENABLED"],
        "elasticsearch_host": config.settings["ELASTIC_HOST"],
    }

    if config.settings["KG_ENABLED"]:
        from services import kg_projector

        # An Elasticsearch call: off the event loop and bounded.
        try:
            health_data["knowledge_graph"] = await asyncio.wait_for(
                asyncio.to_thread(kg_projector.status), timeout=5
            )
        except Exception as exc:
            health_data["knowledge_graph"] = {"error": exc.__class__.__name__}

    # Add worker status if enabled
    if config.settings["ENABLE_BACKGROUND_WORKER"]:
        worker = get_worker()
        health_data["background_worker"] = worker.get_stats()
    if config.settings["ENABLE_ENRICHMENT_JOB_WORKER"]:
        health_data["enrichment_job_worker"] = get_enrichment_job_worker().get_stats()
    if config.settings["ENABLE_GUIDELINE_EXTRACTION_WORKER"]:
        guideline_worker = get_guideline_worker()
        health_data["guideline_worker"] = guideline_worker.get_stats()
    if config.settings.get("ENABLE_GUIDE_EXPORT_WORKER", True):
        health_data["guide_export_worker"] = get_guide_export_worker().get_stats()

    return health_data


@app.get("/api/v1/worker/status")
async def worker_status():
    """Get background worker status and statistics."""
    if not config.settings["ENABLE_BACKGROUND_WORKER"]:
        return {"enabled": False, "message": "Background worker is disabled"}

    worker = get_worker()
    return {"enabled": True, **worker.get_stats()}


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=config.settings["HOST"],
        port=config.settings["PORT"],
        log_level="info",
    )
