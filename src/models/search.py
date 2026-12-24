"""Search summary models and schemas."""
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Literal, Dict, Any
from datetime import datetime


class Citation(BaseModel):
    """Citation reference to a specific article and section."""

    article_urn: str = Field(description="Unique identifier for the article")
    article_title: str = Field(description="Title of the cited article")
    authors: Optional[List[str]] = Field(
        default=None, description="List of article authors"
    )
    year: Optional[int] = Field(default=None, description="Publication year")
    journal: Optional[str] = Field(default=None, description="Journal name")
    section: str = Field(
        description="Section of the article cited (e.g., 'abstract', 'methods', 'results', 'discussion')"
    )
    quote: Optional[str] = Field(
        default=None, description="Direct quote from the article if applicable"
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence level in this citation"
    )
    relevance_score: Optional[float] = Field(
        default=None, description="Relevance score from search (0-1)"
    )


class SynthesizedFinding(BaseModel):
    """A synthesized finding from multiple articles."""

    finding: str = Field(description="The synthesized finding or insight")
    supporting_citations: List[Citation] = Field(
        description="Citations supporting this finding"
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Overall confidence in this finding"
    )
    category: str = Field(
        description="Category of finding (e.g., 'nutrition', 'health outcomes', 'methodology', 'safety')"
    )


class SearchSummaryResponse(BaseModel):
    """Response model for search result summarization."""

    query: str = Field(description="Original search query")
    summary: str = Field(
        description="Natural language summary of search results in markdown format"
    )
    key_findings: List[SynthesizedFinding] = Field(
        description="List of key findings synthesized from articles"
    )
    total_articles_analyzed: int = Field(
        description="Number of articles analyzed for the summary"
    )
    all_citations: List[Citation] = Field(
        description="Complete list of all citations used in the summary"
    )
    search_metadata: Dict[str, Any] = Field(
        description="Metadata about the search (facets used, filters, etc.)"
    )
    generated_at: str = Field(
        description="ISO timestamp when summary was generated"
    )
    cache_hit: bool = Field(
        default=False, description="Whether this result came from cache"
    )
    follow_up_suggestions: Optional[List[str]] = Field(
        default=None,
        description="Suggested follow-up searches or questions based on findings",
    )


class ArticleResult(BaseModel):
    """Article result from search."""

    urn: str = Field(description="Article URN")
    title: str = Field(description="Article title")
    description: Optional[str] = Field(default=None, description="Article description")
    abstract: Optional[str] = Field(default=None, description="Article abstract")
    tags: Optional[List[str]] = Field(default=None, description="Article tags")
    category: Optional[str] = Field(default=None, description="Article category")
    authors: Optional[List[str]] = Field(default=None, description="List of authors")
    venue: Optional[str] = Field(
        default=None, description="Publication venue (journal/conference)"
    )
    publication_year: Optional[str] = Field(
        default=None, description="Publication year"
    )
    score: Optional[float] = Field(
        default=None,
        description="Relevance score from search",
        alias="_score"
    )

    class Config:
        populate_by_name = True  # Allows using either 'score' or '_score'


#: Results a summary is written from (FS-10). More were accepted without
#: limit, and every one went into the prompt; extra ones are dropped (in the
#: order given, i.e. by relevance) rather than refused, so a client sending a
#: long page still gets its summary.
MAX_SUMMARY_RESULTS = 20
MAX_RESULT_TITLE_CHARS = 300


class SearchSummaryRequest(BaseModel):
    """Request model for search summarization."""

    query: str = Field(max_length=1000, description="Original search query string")
    results: List[ArticleResult] = Field(
        description="List of article search results to summarize (first 20 used)"
    )
    language: str = Field(
        default="en", description="Language for the summary (en, el, hu or sl)"
    )
    user_id: Optional[str] = Field(
        default=None, max_length=255, description="User ID for tracking and personalization"
    )

    @field_validator("results")
    @classmethod
    def _bounded_results(cls, results: List["ArticleResult"]) -> List["ArticleResult"]:
        results = list(results)[:MAX_SUMMARY_RESULTS]
        for result in results:
            if isinstance(result.title, str) and len(result.title) > MAX_RESULT_TITLE_CHARS:
                result.title = result.title[:MAX_RESULT_TITLE_CHARS]
        return results

    @field_validator("language", mode="before")
    @classmethod
    def _supported_language(cls, value):
        from utilities.languages import normalize_language

        return normalize_language(value)
    expertise_level: Literal["beginner", "intermediate", "expert"] = Field(
        default="intermediate",
        description="User expertise level to adjust summary complexity",
    )


class ArticleMetadata(BaseModel):
    """Metadata for a scientific article."""

    urn: str = Field(description="Article URN")
    title: str = Field(description="Article title")
    authors: Optional[List[str]] = Field(default=None)
    abstract: Optional[str] = Field(default=None)
    year: Optional[int] = Field(default=None)
    journal: Optional[str] = Field(default=None)
    doi: Optional[str] = Field(default=None)
    keywords: Optional[List[str]] = Field(default=None)
    tags: Optional[List[str]] = Field(default=None)
    category: Optional[str] = Field(default=None)
    relevance_score: Optional[float] = Field(default=None)


class ArticleChunk(BaseModel):
    """A chunk of article content with metadata."""

    article_urn: str = Field(description="Article URN this chunk belongs to")
    section: str = Field(description="Section name (e.g., 'introduction', 'methods')")
    content: str = Field(description="Text content of the chunk")
    chunk_index: int = Field(description="Index of this chunk in the article")
    metadata: ArticleMetadata = Field(description="Article metadata")
