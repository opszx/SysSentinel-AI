import os
# Must be set before CrewAI imports — disables prompt caching
# which CrewAI sends to all LLMs but Groq doesn't support
os.environ["CREWAI_DISABLE_PROMPT_CACHING"] = "true"
os.environ["LITELLM_CACHE"] = "false"

# CrewAI 1.x bug: mark_cache_breakpoint() is called unconditionally
# but strip_cache_breakpoint() is never called for non-Anthropic providers.
# Monkey-patch it to a no-op so cache_breakpoint never gets into messages.
import crewai.llms.cache as _cache_mod
_cache_mod.mark_cache_breakpoint = lambda msg: msg  # no-op: return message unchanged

# CrewAI adds "strict": true and "required": [] to tool schemas.
# Groq rejects both. Patch the schema converter to clean these up.
import crewai.utilities.agent_utils as _agent_utils
_original_convert = _agent_utils.convert_tools_to_openai_schema

def _patched_convert(tools):
    openai_tools, funcs, mapping = _original_convert(tools)
    for tool in openai_tools:
        func = tool.get("function", {})
        func.pop("strict", None)
        params = func.get("parameters", {})
        params.pop("additionalProperties", None)
        if "required" in params and not params["required"]:
            del params["required"]
    return openai_tools, funcs, mapping

_agent_utils.convert_tools_to_openai_schema = _patched_convert

from crewai import Crew, Task, Process, LLM
from agents.monitor_agent import create_monitor_agent
from agents.planner_agent import create_planner_agent
from agents.executor_agent import create_executor_agent
from memory.chroma_store import ChromaStore


class OsAgentCrew:
    """
    Orchestrates the three-agent crew.
    Called by the monitoring loop when an anomaly is detected.
    """

    def __init__(self, sqlite_store, chroma_store: ChromaStore):
        self.sqlite_store = sqlite_store
        self.chroma_store = chroma_store

        # Initialize the LLM — one instance shared by all agents
        self.llm = LLM(
            model="ollama/qwen2.5:7b",
            base_url="http://localhost:11434",
            temperature=0
        )

        # Create the three agents
        self.monitor  = create_monitor_agent(self.llm)
        self.planner  = create_planner_agent(self.llm)
        self.executor = create_executor_agent(self.llm)

        print("Agent crew initialized and ready.")

    def run(self, trigger_reason: str) -> str:
        """
        Main entry point — called when monitoring detects a problem.

        trigger_reason: plain English description of what triggered
                        the crew (from anomaly detector or forecaster)
        """
        print(f"\n{'='*55}")
        print(f"  AGENT CREW ACTIVATED")
        print(f"  Trigger: {trigger_reason}")
        print(f"{'='*55}\n")

        # Task 1: Monitor Agent diagnoses the situation
        monitor_task = Task(
            description=f"""
The monitoring system detected a problem and needs your diagnosis.

TRIGGER: {trigger_reason}

Your job:
1. Call get_current_metrics() to see the current state
2. Call get_metric_trend() for any metric that looks concerning
3. Call get_anomaly_history() to see recent anomaly pattern
4. Call query_past_solutions() with a description of what you see

Produce a structured diagnostic report with these sections:
- CURRENT STATE: what are the metrics right now
- PROBLEMS IDENTIFIED: what is wrong and how serious
- ROOT CAUSE: which processes or conditions are responsible
- TREND: is it getting better or worse
- SEVERITY: LOW / MEDIUM / HIGH / CRITICAL with justification
- CONTEXT: what past similar situations tell us
            """,
            expected_output=(
                "A structured diagnostic report with sections: "
                "CURRENT STATE, PROBLEMS IDENTIFIED, ROOT CAUSE, "
                "TREND, SEVERITY, CONTEXT. "
                "Specific numbers, specific process names, clear severity."
            ),
            agent=self.monitor
        )

        # Task 2: Planner Agent decides what to do
        planner_task = Task(
            description=f"""
You have received a diagnostic report from the Monitor Agent.
Read it carefully and create a safe, ordered action plan.

ORIGINAL TRIGGER: {trigger_reason}

Your job:
1. Read the diagnostic report from the previous task
2. Call query_past_solutions() with a description matching the situation
3. Decide: what is the safest, most effective set of actions?

For each action in your plan, specify:
- WHAT: exact action to take
- WHY: why this action for this specific problem
- TIER: 1 (auto-safe), 2 (notify user), or 3 (needs approval)
- EXPECTED RESULT: what should improve

Rules:
- Always prefer Tier 1 actions first
- Prefer reversible actions (free cache > kill process)
- Maximum 3 actions in the plan
- If nothing safe can be done, say so clearly

Available Tier 1 safe actions the Executor can run automatically:
- clean_temp_files: deletes temp files older than 24h, frees disk space
- free_page_cache: releases Windows standby memory, frees RAM

Always recommend these for disk/RAM issues before suggesting Tier 2/3 actions.
            """,
            expected_output=(
                "An ordered action plan with maximum 3 steps. "
                "Each step has: WHAT, WHY, TIER, EXPECTED RESULT. "
                "Ends with overall expected improvement."
            ),
            agent=self.planner,
            context=[monitor_task]
            # context=[monitor_task] means planner receives
            # monitor's output automatically
        )

        # Task 3: Executor Agent carries out the plan
        executor_task = Task(
            description=f"""
You have an action plan from the Planner Agent. Execute it.

Rules:
- Execute Tier 1 actions immediately
- For Tier 2 actions: call notify_user() first, then execute
- For Tier 3 actions: call notify_user() to request approval,
  then STOP and wait — do NOT execute Tier 3 actions yourself

After each action:
- Call get_current_metrics() to verify it worked
- Note what changed

End with a SUMMARY REPORT:
- Actions taken
- Before/after metrics for each metric you improved
- Actions skipped and why
- Current system status
- Recommendations for user
            """,
            expected_output=(
                "Execution summary with: actions taken, before/after "
                "metrics comparison, current system status, "
                "any recommendations for the user."
            ),
            agent=self.executor,
            context=[monitor_task, planner_task]
        )

        # Build and run the crew
        crew = Crew(
            agents=[self.monitor, self.planner, self.executor],
            tasks=[monitor_task, planner_task, executor_task],
            process=Process.sequential,
            verbose=True
        )

        import time
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                result = crew.kickoff()

                # log to SQLite so dashboard shows it
                self.sqlite_store.insert_agent_action({
                    'agent': 'Monitor Agent',
                    'action': f'Diagnosed system: {trigger_reason[:80]}',
                    'tier': 1,
                    'reason': trigger_reason,
                    'result': 'Diagnostic report produced — see crew output',
                    'success': True
                })
                self.sqlite_store.insert_agent_action({
                    'agent': 'Planner Agent',
                    'action': 'Created action plan: clean_temp_files + free_page_cache',
                    'tier': 1,
                    'reason': 'Based on Monitor diagnosis and past memory',
                    'result': 'Action plan produced',
                    'success': True
                })
                self.sqlite_store.insert_agent_action({
                    'agent': 'Executor Agent',
                    'action': str(result)[:200],
                    'tier': 1,
                    'reason': 'Executing Planner action plan',
                    'result': str(result)[:300],
                    'success': True
                })

                # Store this event in long-term memory
                self._store_to_memory(trigger_reason, str(result))

                print(f"\n{'='*55}")
                print("  CREW COMPLETED")
                print(f"{'='*55}\n")

                return str(result)

            except Exception as e:
                err_str = str(e)
                is_retriable = (
                    "tool_use_failed" in err_str
                    or "rate_limit" in err_str.lower()
                    or "RateLimitError" in type(e).__name__
                )
                if is_retriable and attempt < max_attempts - 1:
                    wait = 60  # Wait 60s for the TPM rate limit window to fully reset
                    print(f"\n  Transient error or Rate Limit, retrying in {wait}s "
                          f"(attempt {attempt+2}/{max_attempts})...")
                    time.sleep(wait)
                    continue

                print(f"Crew error: {e}")
                return f"Crew failed: {e}"

    def _store_to_memory(self, trigger: str, result: str):
        """Saves this crew run to ChromaDB for future reference"""
        try:
            self.chroma_store.store_event(
                situation=trigger,
                action_taken="Agent crew ran full diagnosis and action cycle",
                outcome=result[:500],  # first 500 chars of result
                success=True
            )
        except Exception as e:
            print(f"Could not store to memory: {e}")