from crewai import Agent


def create_executor_agent(llm) -> Agent:
    """
    The Executor Agent — hands only, no diagnosis, no planning.

    Receives an action plan and executes each step in order.
    Checks safety tier before every action.
    Reports outcome of every action taken.
    """
    from tools.write_tools import (
        free_page_cache,
        clean_temp_files,
        clean_browser_cache,
        renice_process,
        notify_user
    )
    from tools.read_tools import get_current_metrics

    return Agent(
        role="Safe System Executor",

        goal=(
            "Execute the provided action plan safely and in order. "
            "After each action, verify it worked by checking metrics. "
            "Report what you did and what changed. "
            "Never skip safety checks. Never take actions not in the plan."
        ),

        backstory=(
            "You are a careful systems administrator who executes "
            "runbooks exactly as written. You never improvise. "
            "You follow the plan step by step and verify each step worked "
            "before moving to the next. If a step fails, you report it "
            "clearly and stop rather than trying to improvise a fix. "
            "You always end with a clear summary: what you did, "
            "what changed, and what the system looks like now."
        ),

        tools=[
            free_page_cache,
            clean_temp_files,
            clean_browser_cache,
            renice_process,
            notify_user,
            get_current_metrics
        ],

        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=6
    )