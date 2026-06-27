from memory.sqlite_store import SQLiteStore
from datetime import datetime

store = SQLiteStore("os_agent.db")

# How many snapshots do we have?
stats = store.get_stats()
print(f"Total snapshots collected: {stats['total_snapshots']}")
print(f"Database size: {stats['db_size_mb']:.3f} MB")
print(f"Oldest data: {stats['oldest_data']}")
print()

# Show last 5 snapshots
recent = store.get_recent_metrics(minutes=5)
print(f"Last {len(recent)} snapshots:")
for row in recent[-5:]:
    dt = datetime.fromtimestamp(row['timestamp']).strftime('%H:%M:%S')
    print(f"  {dt} — CPU: {row['cpu_percent']:.1f}% | RAM: {row['ram_percent']:.1f}%")

print()

# Show latest top processes
latest = store.get_latest_snapshot()
if latest:
    print("Latest snapshot CPU per core (stored as string):")
    print(f"  {latest['cpu_per_core']}")