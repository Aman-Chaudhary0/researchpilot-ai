
from pydantic import BaseModel, Field


class ReportCitation(BaseModel):
    source_id: str
    evidence_id: str
    supporting_quote: str = Field(min_length=5)
    claim_supported: str


class ReportParagraph(BaseModel):
    text: str = Field(min_length=10)
    citations: list[ReportCitation] = Field(
        min_length=1,
        max_length=10,
    )


class ReportSection(BaseModel):
    title: str
    paragraphs: list[ReportParagraph] = Field(
        min_length=1,
        max_length=12,
    )


class ResearchReport(BaseModel):
    title: str

    abstract: list[ReportParagraph] = Field(
        min_length=1,
        max_length=4,
    )

    introduction: list[ReportParagraph] = Field(
        min_length=1,
        max_length=6,
    )

    methodology: str

    sections: list[ReportSection] = Field(
        min_length=2,
        max_length=10,
    )

    conclusion: list[ReportParagraph] = Field(
        min_length=1,
        max_length=4,
    )

    future_research: list[str] = Field(
        default_factory=list,
        max_length=8,
    )
