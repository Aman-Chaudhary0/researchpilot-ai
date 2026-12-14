
from typing import Literal

from pydantic import BaseModel, Field


class EvidenceReference(BaseModel):
    source_id: str
    evidence_id: str

    relationship: Literal[
        "supports",
        "contradicts",
        "qualifies",
    ]


class ClaimEvaluation(BaseModel):
    claim: str

    assessment: Literal[
        "supported",
        "contradicted",
        "mixed",
        "insufficient",
    ]

    evidence_strength: Literal[
        "low",
        "moderate",
        "high",
    ]

    strength_rationale: str

    references: list[EvidenceReference] = Field(
        min_length=1,
        max_length=20,
    )


class EvidenceConflict(BaseModel):
    topic: str
    explanation: str

    references: list[EvidenceReference] = Field(
        min_length=2,
        max_length=10,
    )


class ResearchGap(BaseModel):
    missing_question: str
    importance: str


class SourceLimitation(BaseModel):
    source_id: str
    limitation: str


class EvidenceReport(BaseModel):
    topic: str
    overall_synthesis: str

    claim_evaluations: list[ClaimEvaluation]

    contradictions: list[EvidenceConflict]

    research_gaps: list[ResearchGap]

    source_limitations: list[SourceLimitation]

    unresolved_questions: list[str] = Field(
        default_factory=list
    )
