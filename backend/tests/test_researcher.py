
from unittest.mock import Mock

import pytest

from app.agents.researcher import WebResearchAgent
from app.schemas.research import ResearchPlan


@pytest.fixture
def researcher():
    agent = WebResearchAgent.__new__(WebResearchAgent)

    agent.client = Mock()

    agent.depth_settings = {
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

    return agent


@pytest.fixture
def sample_plan():

    return ResearchPlan(
        main_topic="AI agents in software development",
        research_objective="Understand their impact",
        research_scope="2023-2026",
        sub_questions=[
            "What are AI agents?",
            "How do they help developers?",
            "What are their limitations?"
        ],
        search_queries=[
            "AI agents software development",
            "AI coding agent productivity",
            "AI agent limitations"
        ],
        research_areas=[
            "Productivity",
            "Automation"
        ],
        exclusions=[]
    )


def test_search_returns_sources(
    researcher,
    sample_plan
):

    researcher.client.search.return_value = {
        "results": [
            {
                "title": "AI Research",
                "url": "https://example.com/article",
                "content": "AI agents can automate coding tasks.",
                "score": 0.95
            }
        ]
    }

    result = researcher.search_research_plan(
        sample_plan,
        "quick"
    )

    assert result.total_sources == 1

    assert result.sources[0].title == "AI Research"


def test_duplicate_urls_are_removed(
    researcher,
    sample_plan
):

    researcher.client.search.return_value = {
        "results": [
            {
                "title": "Article",
                "url": "https://example.com/article?utm_source=google",
                "content": "Research content",
                "score": 0.9
            },
            {
                "title": "Article",
                "url": "https://example.com/article?utm_source=bing",
                "content": "Research content",
                "score": 0.9
            }
        ]
    }

    result = researcher.search_research_plan(
        sample_plan,
        "quick"
    )

    assert result.total_sources == 1


def test_failed_query_does_not_stop_pipeline(
    researcher,
    sample_plan
):
    researcher.client.search.side_effect = [
        Exception("Search API unavailable"),

        {
            "results": [
                {
                    "title": "Second result",
                    "url": "https://example.com/second",
                    "content": "Useful content",
                    "score": 0.8
                }
            ]
        },

        {
            "results": []
        }
    ]

    result = researcher.search_research_plan(
        sample_plan,
        "quick"
    )

    assert len(result.failed_queries) == 1
    assert result.total_sources == 1
    assert len(result.successful_queries) == 2


def test_invalid_depth_is_rejected(
    researcher,
    sample_plan
):

    with pytest.raises(ValueError):

        researcher.search_research_plan(
            sample_plan,
            "invalid"
        )
