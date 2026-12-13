from app.agents.planner import ResearchPlannerAgent


def main():

    planner = ResearchPlannerAgent()

    topic = input("Enter your research topic: ")

    depth = input(
        "Research depth (quick/standard/deep): "
    ).strip().lower() or "standard"

    try:

        plan = planner.create_research_plan(
            topic=topic,
            depth=depth
        )

        print("\n========== RESEARCH PLAN ==========\n")

        print(plan.model_dump_json(indent=2))

    except Exception as error:

        print(f"\nError: {error}")


if __name__ == "__main__":
    main()