import os
import time
import sqlite3
import subprocess
import tempfile
import psutil
from pathlib import Path
from datetime import datetime
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="OS Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "os_agent.db"


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── Serve dashboard ────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    html_path = Path("dashboard/index.html")
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>dashboard/index.html not found</h1>", status_code=404)


# ── API endpoints ──────────────────────────────────────

@app.get("/api/status")
def get_status():
    """Current metrics + live psutil snapshot + db stats"""
    conn = get_db()

    # Latest from DB
    row = conn.execute(
        "SELECT * FROM metrics ORDER BY timestamp DESC LIMIT 1"
    ).fetchone()

    # Anomaly count last 24h
    since_24h = time.time() - 86400
    anomaly_count = conn.execute(
        "SELECT COUNT(*) FROM anomalies WHERE timestamp > ?", (since_24h,)
    ).fetchone()[0]

    # Total snapshots
    total = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
    db_size = round(Path(DB_PATH).stat().st_size / (1024**2), 2) if Path(DB_PATH).exists() else 0

    conn.close()

    # Live psutil
    ram = psutil.virtual_memory()
    disk = psutil.disk_usage("/")

    snapshot = dict(row) if row else {}

    return {
        "timestamp": time.time(),
        "cpu":  round(snapshot.get("cpu_percent", 0), 1),
        "ram":  round(snapshot.get("ram_percent", 0), 1),
        "disk": round(snapshot.get("disk_percent", 0), 1),
        "swap": round(snapshot.get("swap_percent", 0), 1),
        "ram_available_gb": round(ram.available / (1024**3), 1),
        "disk_free_gb": round(disk.free / (1024**3), 1),
        "anomalies_24h": anomaly_count,
        "total_snapshots": total,
        "db_size_mb": db_size,
        "last_updated": datetime.fromtimestamp(
            snapshot.get("timestamp", time.time())
        ).strftime("%H:%M:%S") if snapshot else "--",
    }


@app.get("/api/history")
def get_history(minutes: int = 120):
    """Time series data for charts"""
    conn = get_db()
    since = time.time() - (minutes * 60)
    rows = conn.execute("""
        SELECT timestamp, cpu_percent, ram_percent,
               disk_percent, swap_percent
        FROM metrics
        WHERE timestamp > ?
        ORDER BY timestamp ASC
    """, (since,)).fetchall()
    conn.close()

    return {
        "points": [
            {
                "t": datetime.fromtimestamp(r["timestamp"]).strftime("%H:%M:%S"),
                "ts": r["timestamp"],
                "cpu":  round(r["cpu_percent"] or 0, 1),
                "ram":  round(r["ram_percent"] or 0, 1),
                "disk": round(r["disk_percent"] or 0, 1),
                "swap": round(r["swap_percent"] or 0, 1),
            }
            for r in rows
        ]
    }


@app.get("/api/anomalies")
def get_anomalies(hours: int = 24):
    """Recent anomalies"""
    conn = get_db()
    since = time.time() - (hours * 3600)
    rows = conn.execute("""
        SELECT timestamp, metric_name, value, severity, z_score
        FROM anomalies
        WHERE timestamp > ?
        ORDER BY timestamp DESC
        LIMIT 30
    """, (since,)).fetchall()
    conn.close()

    return {
        "anomalies": [
            {
                "time": datetime.fromtimestamp(r["timestamp"]).strftime("%H:%M"),
                "metric": r["metric_name"],
                "value": round(r["value"] or 0, 1),
                "severity": r["severity"],
                "zscore": round(r["z_score"] or 0, 1),
            }
            for r in rows
        ]
    }


@app.get("/api/forecasts")
def get_forecasts():
    """Latest forecasts from DB"""
    conn = get_db()
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()]

    if "forecasts" not in tables:
        conn.close()
        return {"forecasts": [], "available": False}

    rows = conn.execute("""
        SELECT f1.*
        FROM forecasts f1
        INNER JOIN (
            SELECT metric, MAX(timestamp) as max_ts
            FROM forecasts
            GROUP BY metric
        ) f2 ON f1.metric = f2.metric AND f1.timestamp = f2.max_ts
        ORDER BY f1.metric
    """).fetchall()
    conn.close()

    return {
        "available": True,
        "forecasts": [
            {
                "metric": r["metric"].replace("_percent", "").upper(),
                "alert_level": r["alert_level"] or "normal",
                "trend": r["trend"] or "stable",
                "in_15min": round(r["predicted_in_15min"] or 0, 0),
                "in_30min": round(r["predicted_in_30min"] or 0, 0),
                "mins_to_critical": r["mins_to_critical_breach"],
                "mins_to_warning": r["mins_to_warning_breach"],
                "peak": round(r["peak_value"] or 0, 1),
            }
            for r in rows
        ]
    }


@app.get("/api/actions")
def get_actions(hours: int = 48):
    """Agent action log"""
    conn = get_db()
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()]

    if "agent_actions" not in tables:
        conn.close()
        return {"actions": []}

    since = time.time() - (hours * 3600)
    rows = conn.execute("""
        SELECT timestamp, agent_name, action, tier, reason, result, success
        FROM agent_actions
        WHERE timestamp > ?
        ORDER BY timestamp DESC
        LIMIT 20
    """, (since,)).fetchall()
    conn.close()

    return {
        "actions": [
            {
                "time": datetime.fromtimestamp(r["timestamp"]).strftime("%H:%M:%S"),
                "agent": r["agent_name"] or "Agent",
                "action": r["action"] or "",
                "tier": r["tier"] or 1,
                "reason": r["reason"] or "",
                "result": r["result"] or "",
                "success": bool(r["success"]),
            }
            for r in rows
        ]
    }


@app.get("/api/processes")
def get_processes():
    """Top processes right now"""
    procs = []
    for p in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info"]):
        try:
            info = p.info
            if info["memory_info"]:
                ram_mb = info["memory_info"].rss / (1024**2)
                if ram_mb > 30:
                    procs.append({
                        "pid":  info["pid"],
                        "name": info["name"],
                        "cpu":  round(info["cpu_percent"] or 0, 1),
                        "ram":  round(ram_mb, 1),
                    })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    top = sorted(procs, key=lambda x: x["ram"], reverse=True)[:8]
    return {"processes": top}


# ── Action endpoints ───────────────────────────────────

@app.post("/api/clean-temp")
def clean_temp():
    freed = 0
    deleted = 0
    for temp_dir in [Path(tempfile.gettempdir()), Path("C:/Windows/Temp")]:
        if not temp_dir.exists():
            continue
        for f in temp_dir.rglob("*"):
            try:
                if f.is_file():
                    age_h = (time.time() - f.stat().st_mtime) / 3600
                    if age_h > 24:
                        freed += f.stat().st_size
                        f.unlink()
                        deleted += 1
            except Exception:
                continue

    freed_mb = round(freed / (1024**2), 1)
    disk_now = round(psutil.disk_usage("/").percent, 1)
    return {
        "success": True,
        "freed_mb": freed_mb,
        "files_deleted": deleted,
        "disk_now": disk_now,
        "message": f"Freed {freed_mb}MB ({deleted} files). Disk now: {disk_now}%"
    }


@app.post("/api/free-cache")
def free_cache():
    ram_before = psutil.virtual_memory().percent
    try:
        subprocess.run(
            ["powershell", "-Command", "[System.GC]::Collect()"],
            capture_output=True, timeout=10
        )
    except Exception:
        pass
    ram_after = psutil.virtual_memory().percent
    diff = round(ram_before - ram_after, 1)
    return {
        "success": True,
        "ram_before": ram_before,
        "ram_after": ram_after,
        "freed_percent": diff,
        "message": f"RAM: {ram_before}% → {ram_after}% ({diff:+.1f}%)"
    }