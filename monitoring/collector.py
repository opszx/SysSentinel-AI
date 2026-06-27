import psutil
import time
import json
from datetime import datetime


def collect_snapshot() -> dict:
    """
    Collects one complete system snapshot.
    Called every 5 seconds by the monitoring loop.
    Returns a dictionary of all current metrics.
    """
    timestamp = time.time()
    # time.time() returns Unix timestamp — seconds since Jan 1 1970
    # We use this instead of datetime because:
    # 1. Easy to do math on (subtract two timestamps = seconds between them)
    # 2. No timezone confusion
    # 3. Fast to store and compare in SQLite

    # ── CPU ──────────────────────────────────────
    cpu_percent = psutil.cpu_percent(interval=1)
    cpu_per_core = psutil.cpu_percent(interval=None, percpu=True)
    # interval=None here because we already spent 1 second on the overall measurement
    # Using interval=1 again would add another second — too slow for 5s loop

    # ── Memory ───────────────────────────────────
    ram = psutil.virtual_memory()
    swap = psutil.swap_memory()

    # ── Disk ─────────────────────────────────────
    try:
        disk = psutil.disk_usage('/')
        disk_percent = disk.percent
        disk_free_gb = disk.free / (1024 ** 3)
    except PermissionError:
        # Some systems don't allow reading disk stats
        disk_percent = 0
        disk_free_gb = 0

    # Disk I/O — how fast are we reading/writing right now?
    try:
        io_before = psutil.disk_io_counters()
        time.sleep(0.1)  # wait 100ms
        io_after = psutil.disk_io_counters()
        # Calculate MB/s over that 100ms window
        disk_read_mb = (io_after.read_bytes - io_before.read_bytes) / (1024**2) / 0.1
        disk_write_mb = (io_after.write_bytes - io_before.write_bytes) / (1024**2) / 0.1
    except Exception:
        disk_read_mb = 0
        disk_write_mb = 0

    # ── Top Processes ─────────────────────────────
    top_processes = get_top_processes(n=5)

    return {
        'timestamp': timestamp,
        'datetime': datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S'),

        # CPU
        'cpu_percent': cpu_percent,
        'cpu_per_core': cpu_per_core,

        # RAM
        'ram_percent': ram.percent,
        'ram_available_gb': ram.available / (1024 ** 3),
        'ram_used_gb': ram.used / (1024 ** 3),
        'ram_total_gb': ram.total / (1024 ** 3),

        # Swap
        'swap_percent': swap.percent,
        'swap_used_gb': swap.used / (1024 ** 3),

        # Disk
        'disk_percent': disk_percent,
        'disk_free_gb': disk_free_gb,
        'disk_read_mb': disk_read_mb,
        'disk_write_mb': disk_write_mb,

        # Processes
        'top_processes': top_processes
    }


def get_top_processes(n: int = 5) -> list:
    """
    Returns top N processes sorted by RAM usage.
    Handles all the ways processes can fail gracefully.
    """
    processes = []

    for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_info', 'status']):
        try:
            info = proc.info

            # Skip processes with no memory info
            if info['memory_info'] is None:
                continue

            # Skip zombie processes — they're dead but not cleaned up
            if info['status'] == psutil.STATUS_ZOMBIE:
                continue

            ram_mb = info['memory_info'].rss / (1024 ** 2)

            # Skip tiny processes (less than 10MB) — not interesting
            if ram_mb < 10:
                continue

            processes.append({
                'pid': info['pid'],
                'name': info['name'],
                'cpu_percent': info['cpu_percent'] or 0,
                'ram_mb': round(ram_mb, 1)
            })

        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            # Process died between iteration and info access — completely normal
            # AccessDenied happens for system processes — just skip them
            continue

    # Sort by RAM, return top N
    return sorted(processes, key=lambda p: p['ram_mb'], reverse=True)[:n]


def start_monitoring_loop(sqlite_store,
                           anomaly_detector=None,
                           forecaster=None,
                           on_anomaly_callback=None):

    print("Monitoring loop started. Collecting every 5 seconds.")
    print("Press Ctrl+C to stop.\n")

    snapshot_count = 0
    forecast_alert_cooldowns = {}      # ← ADD THIS
    FORECAST_ALERT_COOLDOWN = 300      # ← 5 minutes between same forecast alert

    while True:
        try:
            snapshot = collect_snapshot()
            snapshot_count += 1
            sqlite_store.insert_metrics(snapshot)

            anomalies = []
            if anomaly_detector:
                anomalies = anomaly_detector.detect(snapshot)

            if forecaster:
                forecaster.tick()

            anomaly_icon = "🚨" if anomalies else "  "
            print(
                f"{anomaly_icon} [{snapshot['datetime']}] "
                f"CPU: {snapshot['cpu_percent']:5.1f}% | "
                f"RAM: {snapshot['ram_percent']:5.1f}% | "
                f"Disk: {snapshot['disk_percent']:5.1f}%"
            )

            if anomalies:
                print()
                for anomaly in anomalies:
                    icon = {
                        'critical': '🔴', 'high': '🟠',
                        'medium':   '🟡', 'low':  '🔵'
                    }.get(anomaly['severity'], '⚪')
                    print(f"  {icon} ANOMALY [{anomaly['severity'].upper()}]")
                    print(f"     {anomaly['explanation']}")
                    sqlite_store.insert_anomaly(anomaly)
                print()

            # Forecast summary every 2 minutes
            if snapshot_count % 24 == 0 and forecaster:
                print(forecaster.format_forecast_summary())
                print()

            # ── Forecast alerts with cooldown ──────────────────
            if forecaster and forecaster.is_trained:
                now = time.time()
                for alert in forecaster.get_urgent_alerts():
                    metric = alert['metric']
                    last_alerted = forecast_alert_cooldowns.get(metric, 0)

                    # Only alert if cooldown has passed
                    if (now - last_alerted) < FORECAST_ALERT_COOLDOWN:
                        continue

                    if alert['will_breach_critical']:
                        mins = alert['mins_to_critical_breach']
                        name = metric.replace('_percent','').upper()
                        print(f"  ⏰ FORECAST [{name}] critical threshold "
                              f"in ~{mins:.0f} mins — acting now is safer "
                              f"than waiting for the crisis.")
                        forecast_alert_cooldowns[metric] = now

                    elif alert['will_breach_warning']:
                        mins = alert['mins_to_warning_breach']
                        name = metric.replace('_percent','').upper()
                        print(f"  ⏰ FORECAST [{name}] warning threshold "
                              f"in ~{mins:.0f} mins.")
                        forecast_alert_cooldowns[metric] = now

            time.sleep(5)

        except KeyboardInterrupt:
            print("\nMonitoring stopped.")
            if anomaly_detector:
                print(anomaly_detector.get_baseline_report())
            break
        except Exception as e:
            print(f"Error: {e}")
            time.sleep(5)

        # After anomaly detection, add this:
    # REPLACE WITH:
    if anomalies and on_anomaly_callback:
        import threading

        def safe_callback(anomalies, snapshot):
            try:
                on_anomaly_callback(anomalies, snapshot)
            except Exception as e:
                print(f"\n  ❌ CREW ERROR: {e}")
                import traceback
                traceback.print_exc()

        threading.Thread(
            target=safe_callback,
            args=(anomalies, snapshot),
            daemon=True
        ).start()   