
import json

from pathlib import Path

from app.agents.source_analyzer import SourceAnalysisAgent
from app.schemas.source import SearchBatch


def main():

    input_file = Path("research_sources.json")

    if not input_file.exists():
        print("Run Agent 2 first to generate research_sources.json.")
        return

    topic = input(
        "Enter the original research topic: "
    ).strip()

    if not topic:
        print("Research topic cannot be empty.")
        return

    try:

        with input_file.open(
            "r",
            encoding="utf-8"
        ) as file:

            search_batch = SearchBatch.model_validate_json(
                file.read()
            )

        analyzer = SourceAnalysisAgent()

        analyzed_sources = []
        failed_sources = []

        for index, source in enumerate(
            search_batch.sources,
            start=1
        ):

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

        output = {
            "topic": topic,
            "total_sources": search_batch.total_sources,
            "successful_analyses": len(analyzed_sources),
            "failed_analyses": len(failed_sources),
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

        print("\n========== ANALYSIS COMPLETE ==========")

        print("Successful:", len(analyzed_sources))
        print("Failed:", len(failed_sources))

        print("\nSaved to analyzed_sources.json")

    except Exception as error:

        print(f"Pipeline failed: {error}")


if __name__ == "__main__":
    main()
