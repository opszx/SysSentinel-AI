import numpy as np
import time
from collections import deque


class BaselineManager:
    """
    Manages the personal baseline for this specific machine.
    
    A baseline is simply: what do metrics normally look like here?
    We track the mean and standard deviation for each metric
    over a rolling window of recent history.
    
    Why rolling window and not all-time history?
    Because your usage patterns change. Starting a new job,
    new software, seasonal changes — the baseline should
    reflect RECENT normal, not historical normal from months ago.
    """

    # Minimum snapshots before we trust the baseline
    # 360 snapshots × 5 seconds = 30 minutes
    MIN_SAMPLES_REQUIRED = 360

    # How many recent snapshots to use for baseline calculation
    # 2016 snapshots × 5 seconds = ~2.8 hours of recent history
    # Why 2.8 hours? Captures enough variation to know your patterns
    # without being so long that a long session skews the baseline
    BASELINE_WINDOW = 2016

    def __init__(self):
        # deque with maxlen automatically removes old items
        # when you append past the limit — perfect rolling window
        self.cpu_history = deque(maxlen=self.BASELINE_WINDOW)
        self.ram_history = deque(maxlen=self.BASELINE_WINDOW)
        self.disk_history = deque(maxlen=self.BASELINE_WINDOW)
        self.swap_history = deque(maxlen=self.BASELINE_WINDOW)
        
        # For Isolation Forest — stores full feature vectors
        # Each entry = [cpu, ram, disk, swap] combined
        self.combined_history = deque(maxlen=self.BASELINE_WINDOW)
        
        self.sample_count = 0

    def add_snapshot(self, snapshot: dict):
        """
        Feed a new snapshot into the baseline.
        Called every 5 seconds after each collection.
        """
        self.cpu_history.append(snapshot['cpu_percent'])
        self.ram_history.append(snapshot['ram_percent'])
        self.disk_history.append(snapshot['disk_percent'])
        self.swap_history.append(snapshot['swap_percent'])
        
        # Combined feature vector for Isolation Forest
        self.combined_history.append([
            snapshot['cpu_percent'],
            snapshot['ram_percent'],
            snapshot['disk_percent'],
            snapshot['swap_percent'],
            snapshot['disk_read_mb'],
            snapshot['disk_write_mb']
        ])
        
        self.sample_count += 1

    def is_ready(self) -> bool:
        """
        Returns True only when we have enough history
        to make meaningful anomaly decisions.
        
        Before this point, we collect but never alert.
        """
        return self.sample_count >= self.MIN_SAMPLES_REQUIRED

    def get_stats(self, metric: str) -> dict:
        """
        Returns mean and standard deviation for a metric.
        These two numbers define what 'normal' looks like.
        
        Mean: the average value
        Std: how much values typically vary from the average
        
        Example:
        CPU mean=35%, std=12% means:
        - Usually around 35%
        - Normally varies by ±12%
        - 87% is (87-35)/12 = 4.3 standard deviations away — very unusual
        """
        history_map = {
            'cpu_percent': self.cpu_history,
            'ram_percent': self.ram_history,
            'disk_percent': self.disk_history,
            'swap_percent': self.swap_history
        }
        
        if metric not in history_map:
            raise ValueError(f"Unknown metric: {metric}")
        
        history = list(history_map[metric])
        
        if len(history) < 10:
            return {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'samples': 0}
        
        arr = np.array(history)
        return {
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
            'p95': float(np.percentile(arr, 95)),
            # p95 = 95th percentile = value that 95% of readings are below
            # Useful for understanding "typical high" vs "extreme"
            'samples': len(history)
        }

    def get_combined_history(self) -> np.ndarray:
        """Returns the combined feature matrix for Isolation Forest"""
        return np.array(list(self.combined_history))

    def get_summary(self) -> dict:
        """Human-readable summary of your machine's baseline"""
        if not self.is_ready():
            remaining = self.MIN_SAMPLES_REQUIRED - self.sample_count
            return {
                'ready': False,
                'message': f"Building baseline... {remaining} more snapshots needed "
                          f"({remaining * 5 // 60} minutes)"
            }
        
        return {
            'ready': True,
            'samples_collected': self.sample_count,
            'cpu': self.get_stats('cpu_percent'),
            'ram': self.get_stats('ram_percent'),
            'disk': self.get_stats('disk_percent'),
            'swap': self.get_stats('swap_percent')
        }
    def load_from_sqlite(self, sqlite_store):
        """
        Loads historical snapshots from SQLite into the baseline
        on startup — so we never wait 30 minutes after a restart.
        """
        # Get last 3 hours of data from SQLite
        rows = sqlite_store.get_recent_metrics(minutes=180)

        if not rows:
            print("  No historical data found — building fresh baseline.")
            return

        for row in rows:
            # Reconstruct snapshot dict from database row
            snapshot = {
                'cpu_percent':  row['cpu_percent']  or 0,
                'ram_percent':  row['ram_percent']  or 0,
                'disk_percent': row['disk_percent'] or 0,
                'swap_percent': row['swap_percent'] or 0,
                'disk_read_mb': row['disk_read_mb'] or 0,
                'disk_write_mb':row['disk_write_mb']or 0,
            }
            self.add_snapshot(snapshot)

        print(f"  Loaded {len(rows)} historical snapshots from database.")
        print(f"  Baseline ready: {self.sample_count} samples loaded.\n")    