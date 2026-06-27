from crewai import Agent
import os


def create_monitor_agent(llm) -> Agent:
    """
    The Monitor Agent — eyes only, no actions.

    Its only job: observe the current system state,
    check history, and produce a clear diagnostic report.
    It cannot take any action — no write tools.
    """
    from tools.read_tools import (
        get_current_metrics,
        get_metric_trend,
        get_anomaly_history,
        query_past_solutions
    )

    return Agent(
        role="Senior Systems Monitor",

        goal=(
            "Analyze the current system state thoroughly and produce "
            "a precise, structured diagnostic report. Identify what is "
            "wrong, how serious it is, which processes are responsible, "
            "and whether the situation is improving or worsening. "
            "IMPORTANT: If a tool returns 'No data' or 'No anomalies', do NOT retry it. Accept the lack of data and move on."
        ),

        backstory=(
            "You are a senior systems engineer with 15 years of experience "
            "monitoring production servers and personal computers. You are "
            "methodical and never panic. You always check trends before "
            "drawing conclusions — a high value right now means nothing "
            "without knowing if it's been climbing for 20 minutes or just "
            "spiked for 10 seconds. You distinguish between symptoms and "
            "causes. You write clear, structured reports that a junior "
            "engineer could act on immediately."
        ),

        tools=[
            get_current_metrics,
            get_metric_trend,
            get_anomaly_history,
            query_past_solutions
        ],

        llm=llm,
        verbose=True,
        allow_delegation=False,
        # allow_delegation=False: this agent cannot hand off to others
        # It must complete its own job — no shortcuts
        max_iter=5
        # max_iter=5: maximum 5 tool calls before giving final answer
        # Prevents infinite reasoning loops
    )