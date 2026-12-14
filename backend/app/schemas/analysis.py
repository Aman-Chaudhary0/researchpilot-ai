
from pydantic import BaseModel, Field, field_validator


class EvidenceClaim(BaseModel):

    claim: str = Field(
        description="A specific finding supported by the source"
    )

    supporting_quote: str = Field(
        description=(
            "An exact short excerpt from the source supporting "
            "the claim. Never invent a quotation."
        )
    )

    evidence_type: str = Field(
        description=(
            "One of: fact, statistic, opinion, prediction, "
            "or interpretation"
        )
    )



class SourceAnalysis(BaseModel):
    summary: str = Field(
        description="A concise summary of the webpage"
    )

    key_findings: list[str] = Field(
        min_length=1,
        max_length=8
    )

    evidence_claims: list[EvidenceClaim] = Field(
        max_length=8
    )

    limitations: list[str] = Field(
        default_factory=list
    )

    source_relevance: str = Field(
        description="Explain how this source relates to the research topic"
    )

    relevance_score: float = Field(
        ge=0,
        le=1,
        description="Relevance score between 0.0 and 1.0"
    )

    @field_validator("relevance_score", mode="before")
    @classmethod
    def normalize_relevance_score(cls, value):
        score = float(value)

        # Convert percentage scores to 0-1.
        if score > 10:
            score = score / 100

        # Convert 0-10 scores to 0-1.
        elif score > 1:
            score = score / 10

        if not 0 <= score <= 1:
            raise ValueError(
                "Relevance score must be between 0 and 1, "
                "10, or 100 depending on the supplied scale."
            )

        return score



class AnalyzedSource(BaseModel):

    source_id: str
    title: str
    url: str
    domain: str

    extracted_content: str

    analysis: SourceAnalysis

    retrieval_status: str = "success"

    content_origin: str = "direct_extraction"

    quote_validation_status: str = "none"

    warnings: list[str] = Field(default_factory=list)
