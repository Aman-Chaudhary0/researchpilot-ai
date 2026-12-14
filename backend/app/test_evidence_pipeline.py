
import json
from pathlib import Path

from app.agents.evidence_evaluator import EvidenceEvaluatorAgent
from app.schemas.analysis import AnalyzedSource


def main():

    input_file = Path("analyzed_sources.json")
    output_file = Path("evidence_report.json")

    if not input_file.exists():
        raise FileNotFoundError(
            "analyzed_sources.json not found. Run Agent 3 first."
        )

    data = json.loads(
        input_file.read_text(encoding="utf-8")
    )

    raw_sources = data.get("analyzed_sources", [])

    if not isinstance(raw_sources, list):
        raise ValueError("'analyzed_sources' must be a list.")

    if not raw_sources:
        raise ValueError("No analyzed sources found.")

    sources = [
        AnalyzedSource.model_validate(item)
        for item in raw_sources
    ]

    topic = data.get("topic", "").strip()

    if not topic:
        topic = input(
            "Enter your original research topic: "
        ).strip()

    if not topic:
        raise ValueError("Research topic cannot be empty.")

    # Keep batches small for local Ollama models.
    BATCH_SIZE = 5

    evaluator = EvidenceEvaluatorAgent()

    # Store complete batch reports for global synthesis.
    batch_reports = []

    total_batches = (
        len(sources) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    print(f"\nTotal sources: {len(sources)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Total batches: {total_batches}")

    # -----------------------------------------
    # STAGE 1: BATCH EVALUATION
    # -----------------------------------------

    for batch_index in range(total_batches):

        start = batch_index * BATCH_SIZE
        end = start + BATCH_SIZE

        batch_sources = sources[start:end]

        print(
            f"\nEvaluating batch {batch_index + 1}/{total_batches} "
            f"({len(batch_sources)} sources)..."
        )

        report = evaluator.evaluate(
            topic=topic,
            sources=batch_sources,
        )

        batch_reports.append(report)

        print(
            f"Batch completed: "
            f"{len(report.claim_evaluations)} claims evaluated."
        )

    # -----------------------------------------
    # STAGE 2: GLOBAL EVIDENCE SYNTHESIS
    # -----------------------------------------

    print("\n========== GLOBAL SYNTHESIS ==========")

    print(
        f"Combining {len(batch_reports)} batch reports..."
    )

    final_report = evaluator.synthesize_batch_reports(
        topic=topic,
        batch_reports=batch_reports,
        all_sources=sources,
    )

    # -----------------------------------------
    # SAVE FINAL EVIDENCE REPORT
    # -----------------------------------------

    output_file.write_text(
        final_report.model_dump_json(
            indent=2
        ),
        encoding="utf-8",
    )

    # -----------------------------------------
    # FINAL STATISTICS
    # -----------------------------------------

    print("\n========== FINAL EVIDENCE REPORT ==========")

    print(f"Sources processed: {len(sources)}")
    print(f"Batches evaluated: {len(batch_reports)}")

    print(
        f"Claims evaluated: "
        f"{len(final_report.claim_evaluations)}"
    )

    print(
        f"Contradictions: "
        f"{len(final_report.contradictions)}"
    )

    print(
        f"Research gaps: "
        f"{len(final_report.research_gaps)}"
    )

    print(
        f"Source limitations: "
        f"{len(final_report.source_limitations)}"
    )

    print(
        f"\nSaved final report: {output_file}"
    )


if __name__ == "__main__":
    main()
