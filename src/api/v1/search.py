"""Search summary API endpoints."""
import asyncio
import logging
from fastapi import APIRouter, Query
from typing import Optional
from models.search import SearchSummaryRequest, SearchSummaryResponse
from services.search_summarizer import SearchSummarizer
from config import config
from exceptions import InternalError, InvalidError
import access

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/search", tags=["Search"])

# Initialize search summarizer
search_summarizer = SearchSummarizer(
    cache_enabled=bool(config.settings["CACHE_ENABLED"])
)


@router.post("/summarize", response_model=SearchSummaryResponse)
async def summarize_search(request: SearchSummaryRequest):
    """
    Synthesize pre-fetched search results into a comprehensive summary.

    This endpoint accepts article search results and:
    1. Analyzes and synthesizes findings from multiple articles
    2. Generates citations linking claims to specific articles
    3. Returns a comprehensive summary with evidence
    4. Caches results for faster subsequent requests

    **Example Request:**
    ```json
    {
        "query": "effects of omega-3 fatty acids on cardiovascular health",
        "results": [
            {
                "urn": "urn:article:12345",
                "title": "Omega-3 and Heart Health",
                "abstract": "Study findings...",
                "authors": ["Smith J", "Doe A"],
                "venue": "Journal of Nutrition",
                "publication_year": "2020-01-01",
                "category": "meta-analysis",
                "_score": 0.95
            }
        ],
        "expertise_level": "intermediate",
        "language": "en"
    }
    ```

    **Note:** The `_score` field can be passed as either `_score` or `score` - both are accepted.

    **Returns:**
    - Synthesized summary in markdown format
    - Key findings with citations to specific articles and sections
    - Follow-up question suggestions
    - Metadata about the synthesis
    """
    request.user_id = access.bind_user(request.user_id)
    try:
        logger.info(
            "Search summary request: query_chars=%d, articles=%d",
            len(request.query), len(request.results),
        )
        # The summarizer's model and cache calls are synchronous: run them in a
        # worker thread (with its own event loop for the coroutine wrapper)
        # instead of on the server's event loop.
        result = await asyncio.to_thread(
            lambda: asyncio.run(search_summarizer.summarize_search(request))
        )
        return result

    except Exception as e:
        # The exception text stays in the log: provider errors name orgs,
        # limits, models and hosts, none of which is the caller's business.
        logger.error("Error in summarize_search: %s", e, exc_info=True)
        raise InternalError(
            detail="Error generating search summary. Please try again.",
            extra={"cause": e.__class__.__name__},
        )


@router.delete("/cache/clear")
async def clear_search_cache(
    pattern: Optional[str] = Query(
        default="search_summary:*",
        description="Cache key pattern to clear (e.g., 'search_summary:*')"
    )
):
    """
    Clear cached search summaries.

    **Admin endpoint** - Use to invalidate cache when:
    - Article metadata is updated
    - Synthesis algorithm changes
    - Manual cache refresh is needed

    **Parameters:**
    - pattern: Redis key pattern (default: clears all search summaries)

    **Returns:**
    Number of cache entries cleared
    """
    from utilities.cache import is_safe_cache_pattern

    if not is_safe_cache_pattern(pattern, "search_summary:"):
        raise InvalidError(
            detail="pattern must be 'search_summary:*' or 'search_summary:<hash>'"
        )
    try:
        cleared = await asyncio.to_thread(
            search_summarizer.cache_manager.clear_pattern,
            pattern,
            prefix="search_summary:",
        )
        return {
            "message": f"Cache cleared successfully",
            "pattern": pattern,
            "entries_cleared": cleared,
        }

    except Exception as e:
        logger.error("Error clearing cache: %s", e, exc_info=True)
        raise InternalError(
            detail="Error clearing cache.", extra={"cause": e.__class__.__name__}
        )


@router.get("/health")
async def search_health_check():
    """
    Health check for search summarization service.

    Returns service status and configuration.
    """
    return {
        "status": "healthy",
        "service": "search_summarizer",
        "cache_enabled": bool(config.settings["CACHE_ENABLED"]),
    }
