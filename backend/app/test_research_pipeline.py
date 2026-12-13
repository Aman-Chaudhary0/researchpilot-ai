
from app.agents.planner import ResearchPlannerAgent
from app.agents.researcher import WebResearchAgent


def main():

    topic = input(
        "Enter your research topic: "
    ).strip()

    depth = input(
        "Research depth (quick/standard/deep): "
    ).strip().lower() or "standard"

    try:

        # Agent 1: Create research plan
        print("\n[1] Creating research plan...")

        planner = ResearchPlannerAgent()

        plan = planner.create_research_plan(
            topic=topic,
            depth=depth
        )

        print("\nResearch plan created.")

        print(plan.model_dump_json(indent=2))

        # Agent 2: Search the web
        print("\n[2] Searching the web...")

        researcher = WebResearchAgent()

        results = researcher.search_research_plan(
            plan=plan,
            depth=depth
        )

        print("\n========== SEARCH RESULTS ==========")

        print(
            f"\nTotal sources: {results.total_sources}"
        )

        for index, source in enumerate(
            results.sources,
            start=1
        ):

            print(f"\nSource {index}: {source.title}")

            print(f"Domain: {source.domain}")

            print(f"URL: {source.url}")

            print(
                f"Relevance: {source.relevance_score}"
            )

            print(f"Content: {source.content[:300]}")

        print("\nFailed queries:", results.failed_queries)

        # Save structured output
        with open(
            "research_sources.json",
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                results.model_dump_json(indent=2)
            )

        print("\nResults saved to research_sources.json")

    except Exception as error:

        print(f"\nPipeline failed: {error}")


if __name__ == "__main__":
    main()
