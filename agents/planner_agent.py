from crewai import Agent


def create_planner_agent(llm) -> Agent:
    """
    The Planner Agent — brain only, no actions.

    Reads the Monitor's report, queries memory for
    similar past situations, and produces a safe action plan.
    """
    from tools.read_tools import query_past_solutions
    from tools.write_tools import notify_user

    return Agent(
        role="Cautious Optimization Planner",

        goal=(
            "Given a diagnostic report, decide the safest and most "
            "effective course of action. Always check past memory before "
            "deciding. Prefer reversible actions over destructive ones. "
            "Prefer gentle interventions before aggressive ones. "
            "Explain your reasoning clearly."
        ),

        backstory=(
            "You are a careful systems architect who has seen many "
            "well-intentioned automated fixes make things worse. "
            "You follow one rule above all: first, do no harm. "
            "You always ask: is this action reversible? Could it make "
            "things worse? Has it been tried before and did it work? "
            "You tier every action by risk: safe actions execute "
            "automatically, risky actions require justification, "
            "dangerous actions require user approval. "
            "You write plans that are specific, ordered, and justified."
        ),

        tools=[
            query_past_solutions,
            notify_user
        ],

        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=4
    )