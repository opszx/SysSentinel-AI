import pandas as pd
import numpy as np
import time
import warnings
import logging
from datetime import datetime, timedelta

# Silence all Prophet/Stan noise
warnings.filterwarnings('ignore')
logging.getLogger('prophet').setLevel(logging.ERROR)
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
logging.getLogger('plotly').setLevel(logging.ERROR)

class ProphetForecaster:
    """
    Forecasts system metrics 30 minutes into the future
    using Facebook's Prophet time-series model.

    Prophet works by decomposing your time series into:
    - Trend: is the metric generally going up or down over days/weeks?
    - Seasonality: does it follow daily patterns? (high at 9am, low at 3am)
    - Residuals: random variation that can't be explained by trend or pattern

    It then projects each component forward and adds them back together
    to produce a forecast with confidence intervals.
    """

    # How many minutes of history to train on
    # More history = better seasonality detection but slower training
    # 3 hours gives enough data to detect within-session patterns
    TRAINING_WINDOW_MINUTES = 180

    # How far ahead to forecast (in minutes)
    FORECAST_HORIZON_MINUTES = 30

    # Minimum rows needed before we can train meaningfully
    # 5-second intervals × 36 = 3 minutes minimum
    MIN_ROWS_TO_TRAIN = 36

    # How often to retrain (in new snapshots)
    # 120 snapshots × 5 seconds = retrain every 10 minutes
    RETRAIN_INTERVAL = 120

    # Alert thresholds for each metric
    THRESHOLDS = {
        'cpu_percent':  {'warning': 75,  'critical': 90},
        'ram_percent':  {'warning': 87,  'critical': 92},
        'disk_percent': {'warning': 99,  'critical': 99.5},
        'swap_percent': {'warning': 50,  'critical': 75},
    }

    def __init__(self, sqlite_store):
        self.store = sqlite_store
        self.models = {}          # metric_name → trained Prophet model
        self.last_forecasts = {}  # metric_name → last forecast result
        self.snapshots_since_retrain = 0
        self.is_trained = False

    def train(self):
        """
        Trains one Prophet model per metric on recent history.
        Called automatically when enough new data arrives.
        """
        # Import here to avoid slow startup time
        # Prophet takes ~1 second to import
        from prophet import Prophet

        rows = self.store.get_recent_metrics(
            minutes=self.TRAINING_WINDOW_MINUTES
        )

        if len(rows) < self.MIN_ROWS_TO_TRAIN:
            return False

        print(f"Training Prophet on {len(rows)} snapshots "
              f"({len(rows) * 5 // 60} minutes of data)...")

        metrics_to_forecast = [
            'cpu_percent',
            'ram_percent',
            'disk_percent',
            'swap_percent'
        ]

        for metric in metrics_to_forecast:
            try:
                self._train_single_metric(Prophet, rows, metric)
            except Exception as e:
                print(f"  Warning: Could not train {metric}: {e}")
                continue

        self.is_trained = True
        self.snapshots_since_retrain = 0
        print("Prophet training complete.\n")

        self.forecast_all()
        print(self.format_forecast_summary())  # show it immediately
        print()
        return True

    def _train_single_metric(self, Prophet, rows: list, metric: str):
        """
        Trains Prophet on one metric's history.

        Prophet requires a very specific DataFrame format:
        - Column 'ds': datetime timestamps
        - Column 'y': the values to forecast
        That's it. Prophet handles everything else automatically.
        """
        # Build the DataFrame Prophet needs
        df = pd.DataFrame([
            {
                'ds': datetime.fromtimestamp(row['timestamp']),
                'y':  row[metric] if row[metric] is not None else 0
            }
            for row in rows
        ])

        # Remove any rows where y is null or negative
        df = df.dropna(subset=['y'])
        df = df[df['y'] >= 0]

        if len(df) < self.MIN_ROWS_TO_TRAIN:
            return

        # Configure Prophet for system metrics
        model = Prophet(
            daily_seasonality=False,
            # Why False? Our training window is only 3 hours.
            # Daily seasonality needs 2+ full days to detect.
            # Enabling it with insufficient data causes overfitting.

            weekly_seasonality=False,
            # Same reason — we don't have weeks of data yet.
            # Once agent runs for 7+ days, enable this.

            yearly_seasonality=False,
            # Definitely not needed for system metrics.

            changepoint_prior_scale=0.3,
            # How flexible is the trend line?
            # 0.3 = fairly flexible — can follow rapid changes
            # 0.05 = rigid — ignores short-term changes
            # System metrics change quickly, so 0.3 is right.

            interval_width=0.80,
            # Confidence interval width.
            # 0.80 = 80% confidence interval
            # Means: 80% of future values should fall in this range.
            # Narrower = more precise but overconfident.
            # Wider = more honest but less actionable.

            seasonality_mode='additive',
            # Additive: seasonality adds fixed amount to trend
            # Multiplicative: seasonality scales with trend level
            # For system metrics, additive is correct —
            # a daily pattern adds ~10% to CPU regardless of base level.
        )

        # Add a short-term hourly seasonality
        # This captures within-session patterns (work bursts, idle periods)
        # that daily seasonality would miss at our short time scale.
        model.add_seasonality(
            name='hourly',
            period=1/24,        # 1/24 of a day = 1 hour
            fourier_order=3,
            # fourier_order controls how complex the pattern can be.
            # 3 = can represent patterns with up to 3 peaks per hour.
            # Higher = more complex but risks overfitting.
        )

        # Suppress Prophet's verbose output during fit
        import logging
        prophet_logger = logging.getLogger('prophet')
        prophet_logger.setLevel(logging.ERROR)

        model.fit(df)
        self.models[metric] = model

    def forecast(self, metric: str) -> dict:
        """
        Generates a 30-minute forecast for one metric.
        Returns a dictionary with prediction, bounds, and alerts.
        """
        if metric not in self.models:
            return self._empty_forecast(metric)

        model = self.models[metric]

        # Create future timestamps — one per 30 seconds for next 30 minutes
        # Why 30 seconds? Smoother curve for visualization.
        # 30 min × 2 points/min = 60 future points
        future_periods = self.FORECAST_HORIZON_MINUTES * 2

        future = model.make_future_dataframe(
            periods=future_periods,
            freq='30S',          # 30-second intervals
            include_history=False  # only future, not past
        )

        forecast_df = model.predict(future)

        # Extract key values
        predicted_values = forecast_df['yhat'].values
        lower_bounds     = forecast_df['yhat_lower'].values
        upper_bounds     = forecast_df['yhat_upper'].values
        timestamps       = forecast_df['ds'].values

        # Clip predictions to valid range (0-100 for percentages)
        predicted_values = np.clip(predicted_values, 0, 100)
        lower_bounds     = np.clip(lower_bounds, 0, 100)
        upper_bounds     = np.clip(upper_bounds, 0, 100)

        # Check thresholds
        thresholds = self.THRESHOLDS.get(metric, {})
        warning_threshold  = thresholds.get('warning',  85)
        critical_threshold = thresholds.get('critical', 95)

        # Find when (if ever) we'll breach each threshold
        warning_breach  = self._find_breach_time(
            predicted_values, timestamps, warning_threshold
        )
        critical_breach = self._find_breach_time(
            predicted_values, timestamps, critical_threshold
        )

        # Worst case scenario — using upper confidence bound
        worst_case_breach = self._find_breach_time(
            upper_bounds, timestamps, warning_threshold
        )

        # Current trend direction
        trend = self._calculate_trend(predicted_values)

        # Peak value in forecast window
        peak_value = float(np.max(predicted_values))
        peak_idx   = int(np.argmax(predicted_values))
        peak_time  = pd.Timestamp(timestamps[peak_idx])
        mins_to_peak = (peak_time - pd.Timestamp.now()).total_seconds() / 60

        result = {
            'metric': metric,
            'forecast_generated_at': datetime.now().isoformat(),
            'horizon_minutes': self.FORECAST_HORIZON_MINUTES,

            # Core prediction
            'predicted_in_15min': float(predicted_values[min(30, len(predicted_values)-1)]),
            'predicted_in_30min': float(predicted_values[-1]),
            'peak_value': peak_value,
            'mins_to_peak': max(0, mins_to_peak),

            # Confidence bounds
            'lower_bound_30min': float(lower_bounds[-1]),
            'upper_bound_30min': float(upper_bounds[-1]),

            # Trend
            'trend': trend,  # 'rising', 'falling', 'stable'
            'trend_rate_per_min': float(
                (predicted_values[-1] - predicted_values[0]) /
                self.FORECAST_HORIZON_MINUTES
            ),

            # Breach predictions
            'will_breach_warning':  warning_breach is not None,
            'will_breach_critical': critical_breach is not None,
            'mins_to_warning_breach':  warning_breach,
            'mins_to_critical_breach': critical_breach,
            'worst_case_breach_mins':  worst_case_breach,

            # Alert level
            'alert_level': self._determine_alert_level(
                critical_breach, warning_breach, worst_case_breach
            ),

            # Raw arrays for charting (sampled every 5 minutes)
            'chart_times':  [str(t) for t in timestamps[::10]],
            'chart_values': [round(float(v), 1) for v in predicted_values[::10]],
            'chart_upper':  [round(float(v), 1) for v in upper_bounds[::10]],
            'chart_lower':  [round(float(v), 1) for v in lower_bounds[::10]],
        }

        self.last_forecasts[metric] = result
        self.store.insert_forecast(result)
        return result

    def forecast_all(self) -> dict:
        """
        Generates forecasts for all metrics.
        Returns dict of metric → forecast result.
        Called by the monitoring loop and agent crew.
        """
        if not self.is_trained:
            return {}

        results = {}
        for metric in ['cpu_percent', 'ram_percent',
                        'disk_percent', 'swap_percent']:
            results[metric] = self.forecast(metric)
        return results

    def should_retrain(self) -> bool:
        """Returns True when enough new data has arrived to retrain"""
        return (not self.is_trained or
                self.snapshots_since_retrain >= self.RETRAIN_INTERVAL)

    def tick(self):
        self.snapshots_since_retrain += 1
        if self.should_retrain():
            self.train()  # train() now calls forecast_all() internally
        elif self.is_trained:
            # Regenerate forecasts every 24 snapshots (2 mins)
            # even without retraining — metrics change, forecast should update
            if self.snapshots_since_retrain % 24 == 0:
                self.forecast_all()
    def get_urgent_alerts(self) -> list:
        """
        Returns only forecasts that need immediate attention.
        Used to decide whether to wake up the agent crew.
        """
        alerts = []
        for metric, forecast in self.last_forecasts.items():
            if forecast['alert_level'] in ('warning', 'critical'):
                alerts.append(forecast)
        return alerts

    def format_forecast_summary(self) -> str:
        """
        Human-readable forecast summary.
        Printed every 10 minutes in the monitoring loop.
        """
        if not self.last_forecasts:
            return "No forecasts available yet."

        lines = ["\n=== 30-Minute Forecast ==="]

        for metric, f in self.last_forecasts.items():
            name = metric.replace('_percent', '').upper()
            trend_icon = {'rising': '↑', 'falling': '↓', 'stable': '→'}.get(
                f['trend'], '?'
            )
            alert_icon = {'critical': '🔴', 'warning': '🟡',
                          'normal': '🟢'}.get(f['alert_level'], '⚪')

            line = (
                f"  {alert_icon} {name:5s}: "
                f"now→{f['predicted_in_15min']:.0f}% (15min) "
                f"→{f['predicted_in_30min']:.0f}% (30min) "
                f"{trend_icon} trend={f['trend']}"
            )

            if f['will_breach_critical']:
                line += (f"\n         ⚠️  CRITICAL breach in "
                         f"~{f['mins_to_critical_breach']:.0f} mins!")
            elif f['will_breach_warning']:
                line += (f"\n         ⚠️  Warning threshold in "
                         f"~{f['mins_to_warning_breach']:.0f} mins")

            lines.append(line)

        return "\n".join(lines)

    # ─── Private helpers ──────────────────────────────────────

    def _find_breach_time(self, values, timestamps, threshold) -> float:
        """
        Returns minutes until the metric crosses threshold.
        Returns None if threshold is never crossed in forecast window.
        """
        now = pd.Timestamp.now()
        for i, val in enumerate(values):
            if val >= threshold:
                breach_time = pd.Timestamp(timestamps[i])
                mins = (breach_time - now).total_seconds() / 60
                return max(0, round(mins, 1))
        return None

    def _calculate_trend(self, values) -> str:
        """
        Determines if the metric is rising, falling, or stable
        based on the forecast trajectory.
        """
        if len(values) < 2:
            return 'stable'

        # Compare first quarter vs last quarter of forecast
        first_quarter = np.mean(values[:len(values)//4])
        last_quarter  = np.mean(values[3*len(values)//4:])
        diff = last_quarter - first_quarter

        if diff > 2.0:   return 'rising'
        if diff < -2.0:  return 'falling'
        return 'stable'

    def _determine_alert_level(self, critical_breach,
                                warning_breach,
                                worst_case_breach) -> str:
        if critical_breach is not None:
            return 'critical'
        if warning_breach is not None:
            return 'warning'
        if worst_case_breach is not None:
            return 'warning'  # even worst case is concerning
        return 'normal'

    def _empty_forecast(self, metric: str) -> dict:
        """Returns an empty forecast when model isn't ready yet"""
        return {
            'metric': metric,
            'alert_level': 'unknown',
            'trend': 'unknown',
            'will_breach_warning': False,
            'will_breach_critical': False,
            'mins_to_warning_breach': None,
            'mins_to_critical_breach': None,
            'predicted_in_15min': 0,
            'predicted_in_30min': 0,
            'peak_value': 0,
            'forecast_generated_at': datetime.now().isoformat(),
        }