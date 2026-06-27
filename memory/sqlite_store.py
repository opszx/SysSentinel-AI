import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path


class SQLiteStore:
    """
    Manages all short-term memory for the OS Agent.
    Stores raw metrics, anomalies, and agent actions.
    """

    def __init__(self, db_path: str = "os_agent.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        # check_same_thread=False: allows multiple threads to use same connection
        # We need this because monitoring runs in a background thread
        
        self.conn.row_factory = sqlite3.Row
        # row_factory=sqlite3.Row: makes query results behave like dictionaries
        # Instead of result[0], result[1] — you can do result['cpu_percent']
        # Much more readable code
        
        self._create_tables()
        print(f"SQLite database initialized at: {Path(db_path).absolute()}")

    def _create_tables(self):
        """
        Creates all tables if they don't exist yet.
        Called every time we start — safe to call multiple times.
        'IF NOT EXISTS' means it won't recreate if already there.
        """
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS metrics (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   REAL NOT NULL,
                cpu_percent REAL,
                cpu_per_core TEXT,
                ram_percent REAL,
                ram_available_gb REAL,
                swap_percent REAL,
                disk_percent REAL,
                disk_free_gb REAL,
                disk_read_mb REAL,
                disk_write_mb REAL
            );

            CREATE TABLE IF NOT EXISTS top_processes (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                metric_id   INTEGER,
                timestamp   REAL NOT NULL,
                pid         INTEGER,
                name        TEXT,
                cpu_percent REAL,
                ram_mb      REAL,
                FOREIGN KEY (metric_id) REFERENCES metrics(id)
            );

            CREATE TABLE IF NOT EXISTS anomalies (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   REAL NOT NULL,
                metric_name TEXT,
                value       REAL,
                z_score     REAL,
                severity    TEXT,
                resolved    INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS agent_actions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   REAL NOT NULL,
                agent_name  TEXT,
                action      TEXT,
                tier        INTEGER,
                reason      TEXT,
                result      TEXT,
                success     INTEGER
            );

            CREATE INDEX IF NOT EXISTS idx_metrics_timestamp
            ON metrics(timestamp);

            CREATE INDEX IF NOT EXISTS idx_anomalies_timestamp
            ON anomalies(timestamp);

            CREATE TABLE IF NOT EXISTS forecasts (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp       REAL NOT NULL,
                metric          TEXT,
                alert_level     TEXT,
                trend           TEXT,
                predicted_in_15min REAL,
                predicted_in_30min REAL,
                mins_to_warning_breach REAL,
                mins_to_critical_breach REAL,
                peak_value      REAL
            );

            CREATE INDEX IF NOT EXISTS idx_forecasts_timestamp
            ON forecasts(timestamp);
        """)
        # The INDEX lines are important
        # Without indexes, "get last 30 minutes of data" scans EVERY row
        # With an index on timestamp, it jumps directly to recent rows
        # 1000x faster on large datasets
        
        self.conn.commit()

    def insert_metrics(self, snapshot: dict) -> int:
        """
        Saves one 5-second snapshot to the database.
        Returns the id of the inserted row.
        """
        cursor = self.conn.execute("""
            INSERT INTO metrics (
                timestamp, cpu_percent, cpu_per_core,
                ram_percent, ram_available_gb, swap_percent,
                disk_percent, disk_free_gb,
                disk_read_mb, disk_write_mb
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            snapshot['timestamp'],
            snapshot['cpu_percent'],
            str(snapshot['cpu_per_core']),  # list → string for storage
            snapshot['ram_percent'],
            snapshot['ram_available_gb'],
            snapshot['swap_percent'],
            snapshot['disk_percent'],
            snapshot['disk_free_gb'],
            snapshot['disk_read_mb'],
            snapshot['disk_write_mb']
        ))
        # Why '?' instead of f-string?
        # NEVER do: f"INSERT INTO metrics VALUES ({value})"
        # That's called SQL injection — dangerous security vulnerability
        # '?' is a parameterized query — SQLite handles escaping safely
        
        metric_id = cursor.lastrowid  # get the auto-generated id

        # Insert top processes linked to this metric snapshot
        for proc in snapshot.get('top_processes', []):
            self.conn.execute("""
                INSERT INTO top_processes 
                (metric_id, timestamp, pid, name, cpu_percent, ram_mb)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                metric_id,
                snapshot['timestamp'],
                proc['pid'],
                proc['name'],
                proc['cpu_percent'],
                proc['ram_mb']
            ))

        self.conn.commit()
        return metric_id

    def get_recent_metrics(self, minutes: int = 30) -> list:
        """
        Returns all snapshots from the last N minutes.
        This is what the agent reads for trend analysis.
        """
        since = time.time() - (minutes * 60)
        cursor = self.conn.execute("""
            SELECT * FROM metrics
            WHERE timestamp > ?
            ORDER BY timestamp ASC
        """, (since,))
        return [dict(row) for row in cursor.fetchall()]

    def get_metric_history(self, metric_name: str, minutes: int = 60) -> list:
        """
        Returns just one metric's values for the last N minutes.
        Used by anomaly detector for Z-score calculation.
        
        metric_name: 'cpu_percent', 'ram_percent', or 'disk_percent'
        """
        since = time.time() - (minutes * 60)

        # Validate metric name to prevent SQL injection
        # (even though we wrote this code ourselves — good habit)
        allowed = ['cpu_percent', 'ram_percent', 'disk_percent', 'swap_percent']
        if metric_name not in allowed:
            raise ValueError(f"Invalid metric: {metric_name}")

        cursor = self.conn.execute(f"""
            SELECT timestamp, {metric_name} as value
            FROM metrics
            WHERE timestamp > ?
            ORDER BY timestamp ASC
        """, (since,))
        return [dict(row) for row in cursor.fetchall()]

    def get_latest_snapshot(self) -> dict:
        """Returns the most recent single snapshot"""
        cursor = self.conn.execute("""
            SELECT * FROM metrics
            ORDER BY timestamp DESC
            LIMIT 1
        """)
        row = cursor.fetchone()
        return dict(row) if row else None

    def insert_anomaly(self, anomaly: dict):
        """Records a detected anomaly"""
        self.conn.execute("""
            INSERT INTO anomalies 
            (timestamp, metric_name, value, z_score, severity)
            VALUES (?, ?, ?, ?, ?)
        """, (
            time.time(),
            anomaly['metric'],
            anomaly.get('current_value', anomaly.get('value', 0)),
            anomaly.get('z_score', 0),
            anomaly['severity']
        ))
        self.conn.commit()

    def insert_agent_action(self, action: dict):
        """Records every action the agent takes — full audit trail"""
        self.conn.execute("""
            INSERT INTO agent_actions
            (timestamp, agent_name, action, tier, reason, result, success)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            time.time(),
            action['agent'],
            action['action'],
            action['tier'],
            action['reason'],
            action['result'],
            1 if action['success'] else 0
        ))
        self.conn.commit()

    def clean_old_data(self, keep_hours: int = 48):
        """
        Deletes data older than keep_hours.
        Run this daily to keep the database small.
        
        Why 48 hours? Enough history for trend analysis
        and anomaly detection baselines without bloating disk.
        """
        cutoff = time.time() - (keep_hours * 3600)
        self.conn.execute(
            "DELETE FROM metrics WHERE timestamp < ?", (cutoff,)
        )
        self.conn.execute(
            "DELETE FROM top_processes WHERE timestamp < ?", (cutoff,)
        )
        # Keep anomalies longer — they're important history
        anomaly_cutoff = time.time() - (7 * 24 * 3600)  # 7 days
        self.conn.execute(
            "DELETE FROM anomalies WHERE timestamp < ?", (anomaly_cutoff,)
        )
        self.conn.commit()
        print(f"Cleaned data older than {keep_hours} hours")

    def get_stats(self) -> dict:
        """Returns database statistics — useful for debugging"""
        metrics_count = self.conn.execute(
            "SELECT COUNT(*) FROM metrics"
        ).fetchone()[0]
        
        oldest = self.conn.execute(
            "SELECT MIN(timestamp) FROM metrics"
        ).fetchone()[0]
        
        return {
            'total_snapshots': metrics_count,
            'oldest_data': datetime.fromtimestamp(oldest).strftime('%Y-%m-%d %H:%M') if oldest else None,
            'db_size_mb': Path(self.db_path).stat().st_size / (1024**2) if Path(self.db_path).exists() else 0
        }

    def insert_forecast(self, forecast: dict):
        """Save latest forecast to database for dashboard"""
        self.conn.execute("""
            INSERT INTO forecasts (
                timestamp, metric, alert_level, trend,
                predicted_in_15min, predicted_in_30min,
                mins_to_warning_breach, mins_to_critical_breach,
                peak_value
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            time.time(),
            forecast.get('metric'),
            forecast.get('alert_level'),
            forecast.get('trend'),
            forecast.get('predicted_in_15min', 0),
            forecast.get('predicted_in_30min', 0),
            forecast.get('mins_to_warning_breach'),
            forecast.get('mins_to_critical_breach'),
            forecast.get('peak_value', 0)
        ))
        self.conn.commit()