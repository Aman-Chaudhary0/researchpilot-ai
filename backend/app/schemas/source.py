
from pydantic import BaseModel, Field, HttpUrl


class ResearchSource(BaseModel):
    source_id: str

    title: str

    url: HttpUrl

    domain: str

    content: str = ""

    search_query: str

    relevance_score: float = Field(
        ge=0,
        le=1
    )

    published_date: str | None = None


class SearchBatch(BaseModel):
    sources: list[ResearchSource] = Field(
        default_factory=list
    )

    successful_queries: list[str] = Field(
        default_factory=list
    )

    failed_queries: list[str] = Field(
        default_factory=list
    )

    total_sources: int = 0
