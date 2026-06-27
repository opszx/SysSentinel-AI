import psutil
import time
import sqlite3
import numpy as np
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type, Optional


# ── Input schemas ─────────────────────────────────────
# CrewAI needs to know what arguments each tool accepts
# These Pydantic models define the arguments

class EmptyInput(BaseModel):
    """No input required"""
    model_config = {"json_schema_extra": {"properties": {}}}


class MetricTrendInput(BaseModel):
    metric: str = Field(
        description="Metric to analyze. Must be one of: "
                    "cpu_percent, ram_percent, disk_percent"
    )
    minutes: int = Field(
        default=30,
        description="How many minutes of history to analyze"
    )


class AnomalyHistoryInput(BaseModel):
    hours: int = Field(
        default=24,
        description="How many hours back to look for anomalies"
    )


class PastSolutionsInput(BaseModel):
    situation: str = Field(
        description="Describe the current problem in plain English "
                    "to find similar past situations"
    )


# ── Tool implementations ───────────────────────────────

class GetCurrentMetricsTool(BaseTool):
    name: str = "get_current_metrics"
    description: str = (
        "Get real-time system metrics right now. "
        "Returns CPU%, RAM%, Disk%, and top 5 processes. "
        "Always call this first when starting a diagnosis."
    )
    args_schema: Type[BaseModel] = EmptyInput

    def _run(self, **kwargs) -> str:
        cpu  = psutil.cpu_percent(interval=1)
        ram  = psutil.virtual_memory()
        disk = psutil.disk_usage('/')

        processes = []
        for proc in psutil.process_iter(
            ['pid', 'name', 'cpu_percent', 'memory_info']
        ):
            try:
                if proc.info['memory_info']:
                    ram_mb = proc.info['memory_info'].rss / (1024**2)
                    if ram_mb > 50:
                        processes.append({
                            'name':   proc.info['name'],
                            'pid':    proc.info['pid'],
                            'cpu':    proc.info['cpu_percent'] or 0,
                            'ram_mb': round(ram_mb, 1)
                        })
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        top5 = sorted(processes, key=lambda p: p['ram_mb'], reverse=True)[:5]
        proc_lines = "\n".join([
            f"  - {p['name']} (PID {p['pid']}): "
            f"CPU {p['cpu']:.1f}%, RAM {p['ram_mb']}MB"
            for p in top5
        ])

        return f"""CURRENT SYSTEM STATE:
CPU:  {cpu:.1f}%
RAM:  {ram.percent:.1f}% (Used: {ram.used/(1024**3):.1f}GB / Total: {ram.total/(1024**3):.1f}GB)
Disk: {disk.percent:.1f}% (Free: {disk.free/(1024**3):.1f}GB)

Top 5 processes by RAM:
{proc_lines}"""


class GetMetricTrendTool(BaseTool):
    name: str = "get_metric_trend"
    description: str = (
        "Get trend of a metric over the last N minutes. "
        "Use to understand if a problem is improving or worsening. "
        "metric must be: cpu_percent, ram_percent, or disk_percent"
    )
    args_schema: Type[BaseModel] = MetricTrendInput

    def _run(self, metric: str, minutes: int = 30) -> str:
        valid = ['cpu_percent', 'ram_percent', 'disk_percent']
        if metric not in valid:
            return f"Invalid metric. Choose from: {valid}"

        conn  = sqlite3.connect('os_agent.db')
        since = time.time() - (minutes * 60)

        cursor = conn.execute(f"""
            SELECT timestamp, {metric} FROM metrics
            WHERE timestamp > ? ORDER BY timestamp ASC
        """, (since,))
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            return f"No data for {metric} in last {minutes} minutes. Do NOT retry this metric."

        values = [r[1] for r in rows if r[1] is not None]
        if not values:
            return f"No valid readings for {metric}."

        arr         = np.array(values)
        first_half  = np.mean(arr[:len(arr)//2])
        second_half = np.mean(arr[len(arr)//2:])
        diff        = second_half - first_half

        trend = ("RISING (getting worse)" if diff > 3
                 else "FALLING (improving)" if diff < -3
                 else "STABLE")

        return f"""TREND: {metric} (last {minutes} mins)
Direction: {trend}
Average:   {np.mean(arr):.1f}%
Min/Max:   {np.min(arr):.1f}% / {np.max(arr):.1f}%
Change:    {diff:+.1f}% (first half vs second half)
Recent:    {[round(v,1) for v in values[-5:]]}
Samples:   {len(values)}"""


class GetAnomalyHistoryTool(BaseTool):
    name: str = "get_anomaly_history"
    description: str = (
        "Get recent anomalies detected by the system. "
        "Use to understand what problems have been occurring."
    )
    args_schema: Type[BaseModel] = AnomalyHistoryInput

    def _run(self, hours: int = 24) -> str:
        conn  = sqlite3.connect('os_agent.db')
        since = time.time() - (hours * 3600)

        cursor = conn.execute("""
            SELECT timestamp, metric_name, value, severity, z_score
            FROM anomalies WHERE timestamp > ?
            ORDER BY timestamp DESC LIMIT 20
        """, (since,))
        rows = cursor.fetchall()
        conn.close()

        if not rows:
            return f"No anomalies in last {hours} hours. Do NOT retry this tool."

        from datetime import datetime
        lines = [f"ANOMALIES last {hours}h ({len(rows)} total):\n"]
        for row in rows:
            dt = datetime.fromtimestamp(row[0]).strftime('%H:%M')
            lines.append(
                f"  [{dt}] {row[1]}: {row[2]:.1f}% "
                f"(severity={row[3]}, z={row[4]:.1f})"
            )
        return "\n".join(lines)


class QueryPastSolutionsTool(BaseTool):
    name: str = "query_past_solutions"
    description: str = (
        "Search memory for similar past situations and what worked. "
        "Always call this before deciding on an action plan. "
        "Pass a plain English description of the current problem."
    )
    args_schema: Type[BaseModel] = PastSolutionsInput

    def _run(self, situation: str) -> str:
        from memory.chroma_store import ChromaStore
        store  = ChromaStore()
        events = store.query_similar_events(situation, n_results=3)

        if not events:
            return ("No similar past situations in memory. "
                    "This appears to be a new type of problem.")

        lines = [f"SIMILAR PAST EVENTS ({len(events)} found):\n"]
        for i, e in enumerate(events, 1):
            lines.append(
                f"--- Event {i} (similarity: {e['similarity']}) ---"
            )
            lines.append(e['content'])
            lines.append("")
        return "\n".join(lines)


# Instantiate tools — agents import these instances
get_current_metrics   = GetCurrentMetricsTool()
get_metric_trend      = GetMetricTrendTool()
get_anomaly_history   = GetAnomalyHistoryTool()
query_past_solutions  = QueryPastSolutionsTool()