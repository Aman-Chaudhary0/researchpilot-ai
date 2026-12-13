
from hashlib import sha256
from urllib.parse import urlsplit, urlunsplit

from tavily import TavilyClient

from app.core.config import TAVILY_API_KEY
from app.schemas.research import ResearchPlan
from app.schemas.source import ResearchSource, SearchBatch


class WebResearchAgent:

    def __init__(self):

        if not TAVILY_API_KEY:
            raise ValueError(
                "TAVILY_API_KEY is missing from .env"
            )

        self.client = TavilyClient(
            api_key=TAVILY_API_KEY
        )

        self.depth_settings = {
            "quick": {
                "max_queries": 3,
                "max_results": 3,
                "search_depth": "basic"
            },
            "standard": {
                "max_queries": 5,
                "max_results": 5,
                "search_depth": "basic"
            },
            "deep": {
                "max_queries": 8,
                "max_results": 5,
                "search_depth": "advanced"
            }
        }

    @staticmethod
    def normalize_url(url: str) -> str:
        """
        Normalize a URL for duplicate detection.
        """

        parts = urlsplit(url.strip())

        if parts.scheme not in ("http", "https"):
            raise ValueError("Unsupported URL scheme")

        if not parts.hostname:
            raise ValueError("Invalid URL")

        # Remove fragments and common tracking parameters.
        tracking_parameters = {
            "utm_source",
            "utm_medium",
            "utm_campaign",
            "utm_term",
            "utm_content",
            "fbclid",
            "gclid"
        }

        query_parts = [
            item for item in parts.query.split("&")
            if item and item.split("=")[0].lower()
            not in tracking_parameters
        ]

        normalized = urlunsplit((
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path.rstrip("/") or "/",
            "&".join(query_parts),
            ""
        ))

        return normalized

    @staticmethod
    def create_source_id(url: str) -> str:
        return sha256(
            url.encode("utf-8")
        ).hexdigest()[:16]

    def search_research_plan(
        self,
        plan: ResearchPlan,
        depth: str = "standard"
    ) -> SearchBatch:

        if depth not in self.depth_settings:
            raise ValueError(
                "Depth must be quick, standard or deep"
            )

        settings = self.depth_settings[depth]

        queries = plan.search_queries[
            :settings["max_queries"]
        ]

        sources = []
        successful_queries = []
        failed_queries = []

        seen_urls = set()

        for query in queries:

            try:

                response = self.client.search(
                    query=query,
                    search_depth=settings["search_depth"],
                    topic="general",
                    max_results=settings["max_results"],
                    include_answer=False,
                    include_raw_content=False
                )

                results = response.get("results", [])

                successful_queries.append(query)

                for result in results:

                    try:

                        raw_url = result.get("url", "")

                        normalized_url = self.normalize_url(
                            raw_url
                        )

                        if normalized_url in seen_urls:
                            continue

                        title = result.get("title", "").strip()

                        content = result.get("content", "").strip()

                        if not title or not content:
                            continue

                        score = float(
                            result.get("score", 0)
                        )

                        score = max(0.0, min(1.0, score))

                        domain = urlsplit(
                            normalized_url
                        ).hostname

                        source = ResearchSource(
                            source_id=self.create_source_id(
                                normalized_url
                            ),
                            title=title,
                            url=normalized_url,
                            domain=domain,
                            content=content,
                            search_query=query,
                            relevance_score=score,
                            published_date=result.get(
                                "published_date"
                            )
                        )

                        sources.append(source)
                        seen_urls.add(normalized_url)

                    except (ValueError, TypeError):
                        # Skip malformed individual results.
                        continue

            except Exception:
                # Keep other queries running if one fails.
                failed_queries.append(query)

        return SearchBatch(
            sources=sources,
            successful_queries=successful_queries,
            failed_queries=failed_queries,
            total_sources=len(sources)
        )
