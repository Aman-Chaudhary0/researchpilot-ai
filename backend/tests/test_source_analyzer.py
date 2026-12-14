
import pytest

from app.schemas.analysis import SourceAnalysis


@pytest.mark.parametrize(
    "input_score, expected_score",
    [
        (0.95, 0.95),
        (9.5, 0.95),
        (75, 0.75),
        (60, 0.60),
        (5, 0.50),
        (100, 1.0),
    ],
)
def test_relevance_score_normalization(
    input_score,
    expected_score
):
    analysis = SourceAnalysis(
        summary="Test summary",
        key_findings=["Finding one"],
        evidence_claims=[],
        limitations=[],
        source_relevance="Relevant to the research topic",
        relevance_score=input_score
    )

    assert analysis.relevance_score == pytest.approx(
        expected_score
    )


def test_relevance_score_rejects_invalid_value():
    with pytest.raises(ValueError):
        SourceAnalysis(
            summary="Test summary",
            key_findings=["Finding one"],
            evidence_claims=[],
            limitations=[],
            source_relevance="Test relevance",
            relevance_score=150
        )


from app.agents.source_analyzer import SourceAnalysisAgent
from app.schemas.analysis import EvidenceClaim
from app.schemas.source import ResearchSource


class FailingExtractor:
    def fetch(self, url):
        raise ValueError("HTTP 403 Forbidden")


class WorkingExtractor:
    def fetch(self, url):
        return "Python is a popular programming language."


def make_source(content=""):
    return ResearchSource(
        source_id="test_001",
        title="Test source",
        url="https://example.com/article",
        domain="example.com",
        content=content,
        search_query="Python research",
        relevance_score=0.9
    )


def make_analysis(claims):
    from app.schemas.analysis import SourceAnalysis

    return SourceAnalysis(
        summary="Python is widely used.",
        key_findings=["Python is popular."],
        evidence_claims=claims,
        limitations=[],
        source_relevance="Relevant to Python research.",
        relevance_score=0.9
    )


def test_quote_validation_keeps_exact_quotes():
    agent = SourceAnalysisAgent.__new__(SourceAnalysisAgent)

    analysis = make_analysis([
        EvidenceClaim(
            claim="Python is popular.",
            supporting_quote="Python is a popular programming language.",
            evidence_type="fact"
        )
    ])

    updated, rejected = agent.validate_evidence_quotes(
        analysis,
        "Python is a popular programming language."
    )

    assert len(updated.evidence_claims) == 1
    assert rejected == 0


def test_quote_validation_rejects_only_invalid_quotes():
    agent = SourceAnalysisAgent.__new__(SourceAnalysisAgent)

    analysis = make_analysis([
        EvidenceClaim(
            claim="Python is popular.",
            supporting_quote="Python is a popular programming language.",
            evidence_type="fact"
        ),
        EvidenceClaim(
            claim="Python was invented in 1990.",
            supporting_quote="Python was invented in 1990.",
            evidence_type="fact"
        )
    ])

    updated, rejected = agent.validate_evidence_quotes(
        analysis,
        "Python is a popular programming language."
    )

    assert len(updated.evidence_claims) == 1
    assert updated.evidence_claims[0].claim == "Python is popular."
    assert rejected == 1


def test_quote_validation_rejects_all_invalid_quotes():
    agent = SourceAnalysisAgent.__new__(SourceAnalysisAgent)

    analysis = make_analysis([
        EvidenceClaim(
            claim="Unsupported claim",
            supporting_quote="This text does not exist in the source.",
            evidence_type="fact"
        )
    ])

    updated, rejected = agent.validate_evidence_quotes(
        analysis,
        "Actual source content."
    )

    assert updated.evidence_claims == []
    assert rejected == 1


def test_retrieval_uses_direct_extraction_first():
    agent = SourceAnalysisAgent.__new__(SourceAnalysisAgent)
    agent.extractor = WorkingExtractor()

    content, origin, status = agent.retrieve_content(
        make_source("Fallback snippet")
    )

    assert content == "Python is a popular programming language."
    assert origin == "direct_extraction"
    assert status == "success"


def test_retrieval_falls_back_to_search_snippet():
    agent = SourceAnalysisAgent.__new__(SourceAnalysisAgent)
    agent.extractor = FailingExtractor()

    content, origin, status = agent.retrieve_content(
        make_source("Python is used for data science.")
    )

    assert content == "Python is used for data science."
    assert origin == "search_snippet"
    assert status == "snippet_only"


def test_retrieval_fails_when_no_content_is_available():
    agent = SourceAnalysisAgent.__new__(SourceAnalysisAgent)
    agent.extractor = FailingExtractor()

    with pytest.raises(RuntimeError):
        agent.retrieve_content(make_source())
