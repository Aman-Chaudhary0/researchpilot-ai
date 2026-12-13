from pydantic import BaseModel, Field


class ResearchPlan(BaseModel):

    main_topic: str = Field(
        description="The central topic of the research"
    )

    research_objective: str = Field(
        description="What the research aims to discover"
    )

    research_scope: str = Field(
        description="The boundaries and time period of research"
    )

    sub_questions: list[str] = Field(
        min_length=3,
        max_length=8,
        description="Specific questions that need investigation"
    )

    search_queries: list[str] = Field(
        min_length=3,
        max_length=15,
        description="Search engine queries for collecting evidence"
    )

    research_areas: list[str] = Field(
        min_length=2,
        max_length=8,
        description="Important areas that should be investigated"
    )

    exclusions: list[str] = Field(
        default_factory=list,
        description="Topics that should be excluded from this research"
    )