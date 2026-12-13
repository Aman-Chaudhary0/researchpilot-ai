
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
