# SysSentinel AI

**SysSentinel AI** is an autonomous, locally-hosted AI agent system that continuously monitors OS performance, detects multivariate anomalies, and predicts system failures. It orchestrates a multi-agent team to automatically diagnose issues and execute safe remediation strategies.

## Features

- **Continuous OS Monitoring:** Tracks CPU, RAM, Swap, Disk I/O, and top memory-consuming processes.
- **Anomaly Detection:** Uses Absolute Thresholds, Z-Score Analysis, and Scikit-Learn's **Isolation Forest** for detecting multivariate anomalies.
- **Time-Series Forecasting:** Utilizes **Facebook Prophet** to predict future system states and provide early warnings before critical thresholds are breached.
- **Agentic Remediation:** Orchestrates a **CrewAI** team (Monitor, Planner, Executor agents) powered by local LLMs (via Ollama) to automatically diagnose issues and execute safe remediation plans.
- **Long-Term Memory:** Implements a RAG system using **ChromaDB** to store past incidents and solutions, allowing agents to learn from historical resolutions.
- **Data Persistence:** Persists telemetry and system snapshots in a lightweight **SQLite** database.

## Architecture Stack
- **Framework:** CrewAI, Python
- **Machine Learning:** Scikit-Learn (Isolation Forest), Prophet
- **Memory & Storage:** ChromaDB (Vector DB), SQLite
- **LLM Engine:** LiteLLM routing to Local LLMs (Ollama)

## Setup and Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the main agent loop:
   ```bash
   python main.py
   ```
