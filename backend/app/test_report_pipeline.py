
import json
from pathlib import Path

from app.agents.report_writer import ReportWriterAgent

from app.schemas.analysis import AnalyzedSource
from app.schemas.evidence import EvidenceReport


def load_json_file(file_path: Path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"{file_path.name} not found."
        )

    try:
        return json.loads(
            file_path.read_text(encoding="utf-8")
        )

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {file_path.name}: {error}"
        ) from error


def extract_analyzed_sources(source_data) -> list:

    # Support a top-level list of analyzed sources.
    if isinstance(source_data, list):
        raw_sources = source_data

    elif isinstance(source_data, dict):

        # Agent 3's actual output uses analyzed_sources.
        # successful_analyses may be an integer count.
        possible_keys = [
            "analyzed_sources",
            "successful_sources",
            "sources",
            "successful_analyses",
        ]

        raw_sources = None

        for key in possible_keys:

            candidate = source_data.get(key)

            if isinstance(candidate, list):
                raw_sources = candidate
                break

        if raw_sources is None:
            raise ValueError(
                "Could not find a list of analyzed sources "
                "in analyzed_sources.json. Expected one of: "
                "analyzed_sources, successful_sources, "
                "sources, successful_analyses."
            )

    else:
        raise ValueError(
            "Agent 3 output must be a JSON object or a list."
        )

    if not raw_sources:
        raise ValueError(
            "No analyzed sources available."
        )

    return raw_sources


def main():

    evidence_file = Path("evidence_report.json")
    sources_file = Path("analyzed_sources.json")

    # =============================================
    # LOAD AGENT 4 OUTPUT
    # =============================================

    evidence_data = load_json_file(evidence_file)

    evidence_report = EvidenceReport.model_validate(
        evidence_data
    )

    # =============================================
    # LOAD AGENT 3 OUTPUT
    # =============================================

    source_data = load_json_file(sources_file)

    raw_sources = extract_analyzed_sources(
        source_data
    )

    sources = [
        AnalyzedSource.model_validate(item)
        for item in raw_sources
    ]

    print(
        f"\nLoaded {len(sources)} analyzed sources."
    )

    # =============================================
    # GET RESEARCH TOPIC
    # =============================================

    print(
        f"\nAgent 4 research topic: {evidence_report.topic}"
    )

    topic = input(
        "Enter your original research topic "
        "(press Enter to use Agent 4 topic): "
    ).strip()

    if not topic:
        topic = evidence_report.topic

    if topic.strip() != evidence_report.topic.strip():
        raise ValueError(
            "The entered research topic does not match "
            "the topic in evidence_report.json. "
            "Use the same research topic used in Agent 3 "
            "and Agent 4."
        )

    # =============================================
    # INITIALIZE AGENT 5
    # =============================================

    writer = ReportWriterAgent()

    print(
        "\nGenerating research report...\n"
    )

    # =============================================
    # GENERATE REPORT
    # =============================================

    report = writer.write_report(
        topic=topic,
        evidence_report=evidence_report,
        sources=sources,
    )

    # =============================================
    # GENERATE BIBLIOGRAPHY
    # =============================================

    bibliography = writer.generate_bibliography(
        report,
        sources,
    )

    # =============================================
    # PREPARE OUTPUT
    # =============================================

    output = {
        "report": report.model_dump(),

        "bibliography": bibliography,

        "metadata": {
            "topic": topic,
            "sources_analyzed": len(sources),
            "sources_used": len(bibliography),
            "sections": len(report.sections),
        },
    }

    output_file = Path("research_report.json")

    output_file.write_text(
        json.dumps(
            output,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # =============================================
    # DISPLAY RESULTS
    # =============================================

    print(
        "\nResearch report generated successfully!"
    )

    print(
        f"Title: {report.title}"
    )

    print(
        f"Sections: {len(report.sections)}"
    )

    print(
        f"Sources analyzed: {len(sources)}"
    )

    print(
        f"Sources cited: {len(bibliography)}"
    )

    print(
        f"Saved to: {output_file.resolve()}"
    )


if __name__ == "__main__":
    main()
