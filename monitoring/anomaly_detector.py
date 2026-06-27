import numpy as np
import time
from sklearn.ensemble import IsolationForest
from monitoring.baseline import BaselineManager


class AnomalyDetector:

    ZSCORE_THRESHOLD = 3.0
    RETRAIN_EVERY_N_SAMPLES = 2016
    ALERT_COOLDOWN_SECONDS = 300

    def __init__(self, baseline: BaselineManager):
        self.baseline = baseline
        self.isolation_forest = None
        self.samples_since_last_train = 0
        self.is_trained = False
        self.last_alert_time = {}

    def calculate_z_score(self, metric: str, current_value: float) -> float:
        stats = self.baseline.get_stats(metric)
        if stats['std'] == 0:
            return 0.0
        return (current_value - stats['mean']) / stats['std']

    def check_absolute_thresholds(self, snapshot: dict) -> list:
        anomalies = []
        checks = [
            ('disk_percent',  99.0, 'critical', 'Disk Usage',
             'Disk is essentially full. OS cannot write temp files or updates.'),
            ('disk_percent',  95.0, 'high',     'Disk Usage',
             'Disk critically low on space. Applications may start failing.'),
            ('ram_percent',   95.0, 'critical', 'RAM Usage',
             'RAM at critical level. System crash imminent.'),
            ('ram_percent',   90.0, 'high',     'RAM Usage',
             'RAM very high. Performance severely degraded.'),
            ('swap_percent',  80.0, 'critical', 'Swap Usage',
             'Swap nearly full. System is out of both RAM and virtual memory.'),
            ('swap_percent',  50.0, 'high',     'Swap Usage',
             'Heavy swap usage indicates serious RAM pressure.'),
        ]

        for metric_key, threshold, severity, metric_name, explanation in checks:
            current_value = snapshot.get(metric_key, 0)
            if current_value >= threshold:
                cooldown_key = f"absolute_{metric_key}"
                if self._is_on_cooldown(cooldown_key):
                    continue
                anomalies.append({
                    'type': 'absolute_threshold',
                    'metric': metric_key,
                    'metric_name': metric_name,
                    'current_value': current_value,
                    'threshold': threshold,
                    'z_score': 0,
                    'severity': severity,
                    'explanation': (
                        f"{metric_name} is {current_value:.1f}% — "
                        f"exceeds absolute danger threshold of {threshold}%. "
                        f"{explanation}"
                    )
                })
                self._set_cooldown(cooldown_key)
                break
        return anomalies

    def check_zscore_anomalies(self, snapshot: dict) -> list:
        anomalies = []
        metrics_to_check = [
            ('cpu_percent',  'CPU Usage'),
            ('ram_percent',  'RAM Usage'),
            ('disk_percent', 'Disk Usage'),
            ('swap_percent', 'Swap Usage'),
        ]

        for metric_key, metric_name in metrics_to_check:
            current_value = snapshot.get(metric_key, 0)
            z = self.calculate_z_score(metric_key, current_value)
            stats = self.baseline.get_stats(metric_key)

            if abs(z) > self.ZSCORE_THRESHOLD:
                if self._is_on_cooldown(metric_key):
                    continue
                severity = self._calculate_severity(abs(z), current_value, metric_key)
                anomalies.append({
                    'type': 'z_score',
                    'metric': metric_key,
                    'metric_name': metric_name,
                    'current_value': current_value,
                    'z_score': round(z, 2),
                    'baseline_mean': round(stats['mean'], 1),
                    'baseline_std': round(stats['std'], 1),
                    'severity': severity,
                    'explanation': (
                        f"{metric_name} is {current_value:.1f}% — "
                        f"{abs(z):.1f} standard deviations "
                        f"{'above' if z > 0 else 'below'} your normal "
                        f"baseline of {stats['mean']:.1f}%"
                    )
                })
                self._set_cooldown(metric_key)
        return anomalies

    def train_isolation_forest(self):
        history = self.baseline.get_combined_history()
        if len(history) < 100:
            return
        print(f"Training Isolation Forest on {len(history)} samples...")
        self.isolation_forest = IsolationForest(
            n_estimators=100,
            contamination=0.01,
            max_samples='auto',
            random_state=42
        )
        self.isolation_forest.fit(history)
        self.is_trained = True
        self.samples_since_last_train = 0
        print("Isolation Forest trained successfully.")

    def check_isolation_forest(self, snapshot: dict) -> list:
        if not self.is_trained:
            return []
        features = np.array([[
            snapshot['cpu_percent'],
            snapshot['ram_percent'],
            snapshot['disk_percent'],
            snapshot['swap_percent'],
            snapshot['disk_read_mb'],
            snapshot['disk_write_mb']
        ]])
        prediction = self.isolation_forest.predict(features)[0]
        if prediction == 1:
            return []
        score = self.isolation_forest.score_samples(features)[0]
        if self._is_on_cooldown('multivariate'):
            return []
        severity = 'critical' if score < -0.4 else 'high'
        self._set_cooldown('multivariate')
        return [{
            'type': 'isolation_forest',
            'metric': 'multivariate',
            'metric_name': 'Combined Metrics',
            'current_value': 0,
            'anomaly_score': round(score, 3),
            'z_score': 0,
            'severity': severity,
            'explanation': (
                f"Unusual combination of metrics detected "
                f"(score: {score:.3f}). "
                f"CPU: {snapshot['cpu_percent']:.1f}%, "
                f"RAM: {snapshot['ram_percent']:.1f}%, "
                f"Disk: {snapshot['disk_percent']:.1f}%"
            )
        }]

    def detect(self, snapshot: dict) -> list:
        self.baseline.add_snapshot(snapshot)
        self.samples_since_last_train += 1

        # Absolute checks always run — even before baseline is ready
        all_anomalies = self.check_absolute_thresholds(snapshot)

        if not self.baseline.is_ready():
            remaining = self.baseline.MIN_SAMPLES_REQUIRED - self.baseline.sample_count
            if self.baseline.sample_count % 60 == 0:
                mins = remaining * 5 // 60
                print(f"  [Building baseline... {mins} min remaining]")
            return all_anomalies

        if not self.is_trained or \
           self.samples_since_last_train >= self.RETRAIN_EVERY_N_SAMPLES:
            self.train_isolation_forest()

        all_anomalies.extend(self.check_zscore_anomalies(snapshot))
        all_anomalies.extend(self.check_isolation_forest(snapshot))
        return all_anomalies

    def _calculate_severity(self, abs_z, current_value, metric):
        danger = {
            'cpu_percent':  {'critical': 95, 'high': 85, 'medium': 75},
            'ram_percent':  {'critical': 95, 'high': 88, 'medium': 80},
            'disk_percent': {'critical': 95, 'high': 90, 'medium': 85},
            'swap_percent': {'critical': 80, 'high': 60, 'medium': 40},
        }
        t = danger.get(metric, {})
        if current_value >= t.get('critical', 999): return 'critical'
        if current_value >= t.get('high', 999):     return 'high'
        if abs_z >= 5.0: return 'high'
        if abs_z >= 4.0: return 'medium'
        return 'low'

    def _is_on_cooldown(self, metric):
        return (time.time() - self.last_alert_time.get(metric, 0)) \
               < self.ALERT_COOLDOWN_SECONDS

    def _set_cooldown(self, metric):
        self.last_alert_time[metric] = time.time()

    def get_baseline_report(self):
        summary = self.baseline.get_summary()
        if not summary['ready']:
            return summary['message']
        lines = [
            "=== Your Machine's Baseline ===",
            f"Samples collected: {summary['samples_collected']}\n",
            "What 'normal' looks like for this machine:",
        ]
        for metric in ['cpu', 'ram', 'disk', 'swap']:
            stats = summary[metric]
            lines.append(
                f"  {metric.upper():6s}: avg={stats['mean']:.1f}%  "
                f"std={stats['std']:.1f}%  "
                f"typical_high={stats['p95']:.1f}%"
            )
        return "\n".join(lines)