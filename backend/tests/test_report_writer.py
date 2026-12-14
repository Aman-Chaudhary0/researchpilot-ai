
import pytest

from app.agents.report_writer import ReportWriterAgent

from app.schemas.analysis import AnalyzedSource
from app.schemas.evidence import (
    EvidenceReport,
    ClaimEvaluation,
    EvidenceReference,
)

from app.schemas.report import (
    ResearchReport,
    ReportParagraph,
    ReportCitation,
    ReportSection,
)


SOURCE_QUOTE = (
    "Artificial intelligence can improve "
    "developer productivity in certain tasks."
)

SOURCE_EVIDENCE_ID = "source_001_evidence_1"


@pytest.fixture
def source():

    return AnalyzedSource.model_validate({
        "source_id": "source_001",
        "title": "AI Productivity Research",
        "url": "https://example.com/research",
        "domain": "example.com",

        "extracted_content": SOURCE_QUOTE,

        "analysis": {
            "summary": "Research about AI productivity.",

            "key_findings": [
                "AI can improve productivity in certain tasks."
            ],

            "evidence_claims": [
                {
                    "claim": (
                        "AI can improve developer productivity."
                    ),
                    "supporting_quote": SOURCE_QUOTE,
                    "evidence_type": "fact",
                }
            ],

            "limitations": [],

            "source_relevance": (
                "Relevant to AI and developer productivity."
            ),

            "relevance_score": 0.9,
        },
    })


@pytest.fixture
def evidence_report():

    return EvidenceReport(
        topic="AI productivity",

        overall_synthesis=(
            "Some evidence supports productivity gains."
        ),

        claim_evaluations=[
            ClaimEvaluation(
                claim=(
                    "AI can improve developer productivity."
                ),

                assessment="supported",

                evidence_strength="moderate",

                strength_rationale=(
                    "A source supports this finding."
                ),

                references=[
                    EvidenceReference(
                        source_id="source_001",
                        evidence_id=SOURCE_EVIDENCE_ID,
                        relationship="supports",
                    )
                ],
            )
        ],

        contradictions=[],
        research_gaps=[],
        source_limitations=[],
    )


@pytest.fixture
def valid_report():

    def paragraph(text, claim_supported):

        return ReportParagraph(
            text=text,
            citations=[
                ReportCitation(
                    source_id="source_001",
                    evidence_id=SOURCE_EVIDENCE_ID,
                    supporting_quote=SOURCE_QUOTE,
                    claim_supported=claim_supported,
                )
            ],
        )

    return ResearchReport(
        title="AI and Developer Productivity",

        abstract=[
            paragraph(
                "AI can improve developer productivity in certain tasks.",
                "AI can improve productivity.",
            )
        ],

        introduction=[
            paragraph(
                "This report examines AI and software development.",
                "AI productivity is relevant.",
            )
        ],

        methodology=(
            "Sources were evaluated and compared."
        ),

        sections=[
            ReportSection(
                title="Main Findings",
                paragraphs=[
                    paragraph(
                        "AI can improve productivity in some tasks.",
                        "AI can improve productivity.",
                    )
                ],
            ),

            ReportSection(
                title="Evidence Discussion",
                paragraphs=[
                    paragraph(
                        "The available evidence suggests potential benefits.",
                        "AI may provide productivity benefits.",
                    )
                ],
            ),
        ],

        conclusion=[
            paragraph(
                "Available evidence suggests potential productivity gains.",
                "AI may improve productivity.",
            )
        ],

        future_research=[
            "More research is needed across different development tasks."
        ],
    )


# =============================================
# CITATION VALIDATION TESTS
# =============================================

def test_valid_report_passes(
    source,
    evidence_report,
    valid_report,
):

    writer = ReportWriterAgent.__new__(ReportWriterAgent)

    writer.validate_report(
        valid_report,
        evidence_report,
        [source],
    )


def test_unknown_source_is_rejected(
    source,
    evidence_report,
    valid_report,
):

    writer = ReportWriterAgent.__new__(ReportWriterAgent)

    valid_report.abstract[0].citations[0].source_id = (
        "fake_source"
    )

    with pytest.raises(
        ValueError,
        match="Unknown citation source",
    ):

        writer.validate_report(
            valid_report,
            evidence_report,
            [source],
        )


def test_unapproved_evidence_id_is_rejected(
    source,
    evidence_report,
    valid_report,
):

    writer = ReportWriterAgent.__new__(ReportWriterAgent)

    valid_report.abstract[0].citations[0].evidence_id = (
        "source_001_evidence_99"
    )

    with pytest.raises(
        ValueError,
        match="not approved",
    ):

        writer.validate_report(
            valid_report,
            evidence_report,
            [source],
        )


def test_modified_quote_is_rejected(
    source,
    evidence_report,
    valid_report,
):

    writer = ReportWriterAgent.__new__(ReportWriterAgent)

    valid_report.abstract[0].citations[0].supporting_quote = (
        "AI always doubles developer productivity."
    )

    with pytest.raises(
        ValueError,
        match="does not match",
    ):

        writer.validate_report(
            valid_report,
            evidence_report,
            [source],
        )


def test_bibliography_contains_only_used_sources(
    source,
    valid_report,
):

    bibliography = ReportWriterAgent.generate_bibliography(
        valid_report,
        [source],
    )

    assert len(bibliography) == 1

    assert bibliography[0]["source_id"] == "source_001"


def test_bibliography_omits_unused_sources(
    source,
    valid_report,
):

    valid_report.abstract = []
    valid_report.introduction = []
    valid_report.sections = []
    valid_report.conclusion = []

    bibliography = ReportWriterAgent.generate_bibliography(
        valid_report,
        [source],
    )

    assert bibliography == []
