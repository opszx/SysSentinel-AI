import os
from memory.sqlite_store import SQLiteStore
from memory.chroma_store import ChromaStore
from agents.crew import OsAgentCrew

if not os.environ.get("GROQ_API_KEY"):
    print("Set GROQ_API_KEY first")
    exit()

store  = SQLiteStore("os_agent.db")
chroma = ChromaStore()
crew   = OsAgentCrew(store, chroma)

print("Running test crew activation...")
result = crew.run(
    "TEST: Disk at 99.9% and RAM at 85%. "
    "Diagnose and suggest safe cleanup actions."
)

print("\nFINAL RESULT:")
print(result)