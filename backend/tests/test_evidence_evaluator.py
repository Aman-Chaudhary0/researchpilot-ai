
import pytest

from app.agents.evidence_evaluator import EvidenceEvaluatorAgent
from app.schemas.analysis import AnalyzedSource
from app.schemas.evidence import (
    EvidenceReference,
    ClaimEvaluation,
    EvidenceReport,
)


@pytest.fixture
def source():

    return AnalyzedSource.model_validate({
        "source_id": "source_001",
        "title": "AI Productivity Research",
        "url": "https://example.com/research",
        "domain": "example.com",
        "extracted_content": (
            "Artificial intelligence can improve "
            "developer productivity in certain tasks."
        ),
        "analysis": {
            "summary": "Research about AI productivity.",
            "key_findings": [
                "AI can improve productivity in certain tasks."
            ],
            "evidence_claims": [],
            "limitations": [
                "Results may vary by task."
            ],
            "source_relevance": "high",
            "relevance_score": 0.9,
        },
    })


@pytest.fixture
def valid_report():

    return EvidenceReport(
        topic="AI productivity",
        overall_synthesis="Some evidence supports productivity gains.",
        claim_evaluations=[
            ClaimEvaluation(
                claim="AI can improve developer productivity.",
                assessment="supported",
                evidence_strength="moderate",
                strength_rationale="A relevant source supports this claim.",
                references=[
                    EvidenceReference(
                        source_id="source_001",
                        relationship="supports",
                        supporting_quote=(
                            "Artificial intelligence can improve "
                            "developer productivity in certain tasks."
                        ),
                        evidence_type="research finding",
                    )
                ],
            )
        ],
        contradictions=[],
        research_gaps=[],
        source_limitations=[],
    )


def test_normalize_text():

    text = "AI   improves\n developer productivity."

    assert EvidenceEvaluatorAgent.normalize_text(text) == (
        "AI improves developer productivity."
    )


def test_valid_report_passes_validation(source, valid_report):

    evaluator = EvidenceEvaluatorAgent()

    evaluator.validate_report(
        valid_report,
        [source],
    )


def test_unknown_source_is_rejected(valid_report):

    evaluator = EvidenceEvaluatorAgent()

    with pytest.raises(ValueError, match="Unknown source ID"):

        evaluator.validate_report(
            valid_report,
            [],
        )


def test_invented_quote_is_rejected(source, valid_report):

    evaluator = EvidenceEvaluatorAgent()

    valid_report.claim_evaluations[0].references[0].supporting_quote = (
        "AI always doubles developer productivity."
    )

    with pytest.raises(
        ValueError,
        match="Quotation could not be verified",
    ):

        evaluator.validate_report(
            valid_report,
            [source],
        )


def test_unknown_limitation_source_is_rejected(source):

    evaluator = EvidenceEvaluatorAgent()

    report = EvidenceReport(
        topic="AI productivity",
        overall_synthesis="Insufficient evidence.",
        claim_evaluations=[],
        contradictions=[],
        research_gaps=[],
        source_limitations=[
            {
                "source_id": "fake_source",
                "limitation": "Unknown source",
            }
        ],
    )

    with pytest.raises(ValueError, match="Unknown source ID"):

        evaluator.validate_report(
            report,
            [source],
        )
