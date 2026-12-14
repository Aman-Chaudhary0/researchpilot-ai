
import json
from collections import Counter
from pathlib import Path

from app.agents.source_analyzer import SourceAnalysisAgent
from app.schemas.source import SearchBatch


def main():
    input_file = Path("research_sources.json")

    if not input_file.exists():
        print("Run Agent 2 first to generate research_sources.json.")
        return

    topic = input("Enter the original research topic: ").strip()

    if not topic:
        print("Research topic cannot be empty.")
        return

    try:
        with input_file.open("r", encoding="utf-8") as file:
            search_batch = SearchBatch.model_validate_json(file.read())

        analyzer = SourceAnalysisAgent()

        analyzed_sources = []
        failed_sources = []

        for index, source in enumerate(search_batch.sources, start=1):
            print(
                f"\nAnalyzing source {index}/"
                f"{search_batch.total_sources}"
            )
            print(source.title)

            try:
                result = analyzer.analyze_source(
                    source=source,
                    topic=topic
                )

                analyzed_sources.append(
                    result.model_dump(mode="json")
                )

                print("Source analyzed successfully.")

            except Exception as error:
                failed_sources.append({
                    "source_id": source.source_id,
                    "url": str(source.url),
                    "error": str(error)
                })

                print(f"Source failed: {error}")

        # Calculate retrieval quality.
        retrieval_counts = Counter(
            source.get("retrieval_status", "missing")
            for source in analyzed_sources
        )

        content_origin_counts = Counter(
            source.get("content_origin", "missing")
            for source in analyzed_sources
        )

        # Calculate evidence quality.
        quote_counts = Counter(
            source.get("quote_validation_status", "missing")
            for source in analyzed_sources
        )

        sources_with_warnings = sum(
            bool(source.get("warnings"))
            for source in analyzed_sources
        )

        verified_evidence_claims = sum(
            len(source.get("analysis", {}).get("evidence_claims", []))
            for source in analyzed_sources
        )

        quality_summary = {
            "full_page_extractions": retrieval_counts.get("success", 0),
            "snippet_only_sources": retrieval_counts.get("snippet_only", 0),
            "retrieval_status": dict(retrieval_counts),
            "content_origins": dict(content_origin_counts),
            "quote_validation": dict(quote_counts),
            "fully_verified_sources": quote_counts.get("passed", 0),
            "partially_verified_sources": quote_counts.get("partial", 0),
            "sources_without_verified_quotes": quote_counts.get("none", 0),
            "sources_with_warnings": sources_with_warnings,
            "verified_evidence_claims": verified_evidence_claims
        }

        output = {
            "topic": topic,
            "total_sources": search_batch.total_sources,
            "successful_analyses": len(analyzed_sources),
            "failed_analyses": len(failed_sources),
            "quality_summary": quality_summary,
            "analyzed_sources": analyzed_sources,
            "failed_sources": failed_sources
        }

        with open(
            "analyzed_sources.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                output,
                file,
                indent=2,
                ensure_ascii=False
            )

        # Print final report.
        print("\n========== ANALYSIS COMPLETE ==========")

        print("\n--- Analysis Results ---")
        print("Total sources:", search_batch.total_sources)
        print("Successful analyses:", len(analyzed_sources))
        print("Failed analyses:", len(failed_sources))

        print("\n--- Retrieval Quality ---")
        print(
            "Full-page extractions:",
            quality_summary["full_page_extractions"]
        )
        print(
            "Snippet-only sources:",
            quality_summary["snippet_only_sources"]
        )

        print("\n--- Evidence Quality ---")
        print(
            "Fully verified:",
            quality_summary["fully_verified_sources"]
        )
        print(
            "Partially verified:",
            quality_summary["partially_verified_sources"]
        )
        print(
            "No verified quotations:",
            quality_summary["sources_without_verified_quotes"]
        )
        print(
            "Verified evidence claims:",
            verified_evidence_claims
        )

        print("\n--- Warnings ---")
        print("Sources with warnings:", sources_with_warnings)

        print("\nSaved to analyzed_sources.json")

    except Exception as error:
        print(f"Pipeline failed: {error}")


if __name__ == "__main__":
    main()
