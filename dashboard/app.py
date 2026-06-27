import os
import sys
import time
import sqlite3
import json
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import psutil
from datetime import datetime, timedelta
from pathlib import Path

# Page config — must be first Streamlit call
st.set_page_config(
    page_title="AI OS Agent",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Styling ────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }

    /* Legion Dark Navy Background */
    .stApp {
        background-color: #10151f;
        color: #ffffff;
    }

    .main { padding: 0 0; }
    
    /* Top Cyan Banner */
    .legion-banner {
        background-color: #5dbcd2;
        width: 100%;
        padding: 1rem 2rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.5);
    }
    .legion-banner h1 {
        color: white;
        margin: 0;
        font-weight: 700;
        letter-spacing: 2px;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.3);
    }

    /* Dark Panel Cards */
    .legion-panel {
        background-color: #1c2333;
        border-radius: 8px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: inset 0 0 10px rgba(0,0,0,0.2), 0 4px 6px rgba(0,0,0,0.4);
    }
    
    /* Sleek Anomaly Cards */
    .anomaly-card {
        background: #252e42;
        border-left: 4px solid #ff4757;
        border-radius: 4px;
        padding: 0.8rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.9rem;
    }

    /* Beautiful Buttons for Side Panel */
    .stButton button {
        width: 100%;
        border-radius: 4px;
        background-color: #252e42;
        color: white;
        border: 1px solid #32405c;
        padding: 0.6rem 1rem;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton button:hover {
        background-color: #5dbcd2;
        color: #10151f;
        border-color: #5dbcd2;
    }

    /* Hide standard headers to use our custom ones */
    header {visibility: hidden;}
    
    .panel-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #5dbcd2;
        margin-bottom: 1rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)


# ── Database helpers ───────────────────────────────────

DB_PATH = "os_agent.db"

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_latest_snapshot():
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM metrics ORDER BY timestamp DESC LIMIT 1"
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def get_recent_metrics(minutes=120):
    conn = get_connection()
    since = time.time() - (minutes * 60)
    rows = conn.execute("""
        SELECT timestamp, cpu_percent, ram_percent,
               disk_percent, swap_percent
        FROM metrics
        WHERE timestamp > ?
        ORDER BY timestamp ASC
    """, (since,)).fetchall()
    conn.close()
    return pd.DataFrame([dict(r) for r in rows])


def get_recent_anomalies(hours=24):
    conn = get_connection()
    since = time.time() - (hours * 3600)
    rows = conn.execute("""
        SELECT timestamp, metric_name, value, severity, z_score
        FROM anomalies
        WHERE timestamp > ?
        ORDER BY timestamp DESC
        LIMIT 50
    """, (since,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_agent_actions(hours=24):
    conn = get_connection()
    since = time.time() - (hours * 3600)
    rows = conn.execute("""
        SELECT timestamp, agent_name, action, tier,
               reason, result, success
        FROM agent_actions
        WHERE timestamp > ?
        ORDER BY timestamp DESC
        LIMIT 20
    """, (since,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_db_stats():
    conn = get_connection()
    count = conn.execute(
        "SELECT COUNT(*) FROM metrics"
    ).fetchone()[0]
    anomaly_count = conn.execute(
        "SELECT COUNT(*) FROM anomalies"
    ).fetchone()[0]
    conn.close()
    db_size = Path(DB_PATH).stat().st_size / (1024**2) if Path(DB_PATH).exists() else 0
    return {
        'snapshots': count,
        'anomalies': anomaly_count,
        'db_size_mb': round(db_size, 2)
    }

# ── Header Banner ──────────────────────────────────────
st.markdown('<div class="legion-banner"><h1>OS AGENT</h1></div>', unsafe_allow_html=True)

# Auto-refresh logic (hidden from UI)
st.markdown('<meta http-equiv="refresh" content="5">', unsafe_allow_html=True)

# ── Layout ─────────────────────────────────────────────
# 3/4 left panel (Gauges, Charts), 1/4 right panel (Controls)
col_main, col_edge = st.columns([3, 1], gap="large")

snapshot = get_latest_snapshot()

with col_main:
    # ── Section 1: Gauges Panel
    st.markdown('<div class="legion-panel">', unsafe_allow_html=True)
    
    if snapshot:
        g_col1, g_col2 = st.columns([1, 1])
        
        with g_col1:
            # Large CPU Gauge (Cyan)
            fig_cpu = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = snapshot['cpu_percent'],
                title = {'text': "CPU", 'font': {'color': 'white', 'size': 24}},
                number = {'font': {'color': 'white'}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                    'bar': {'color': "#5dbcd2"},
                    'bgcolor': "#10151f",
                    'borderwidth': 2,
                    'bordercolor': "#32405c",
                    'steps': [
                        {'range': [0, 100], 'color': '#10151f'}
                    ]
                }
            ))
            fig_cpu.update_layout(height=250, margin=dict(l=20, r=20, t=30, b=20), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_cpu, use_container_width=True)
            
        with g_col2:
            # Smaller RAM and Disk Gauges
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                fig_ram = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = snapshot['ram_percent'],
                    title = {'text': "RAM", 'font': {'color': 'white', 'size': 18}},
                    number = {'font': {'color': 'white'}},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "#a55eea"},
                        'bgcolor': "#10151f",
                        'bordercolor': "#32405c"
                    }
                ))
                fig_ram.update_layout(height=180, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_ram, use_container_width=True)
            with s_col2:
                fig_disk = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = snapshot['disk_percent'],
                    title = {'text': "DISK", 'font': {'color': 'white', 'size': 18}},
                    number = {'font': {'color': 'white'}},
                    gauge = {
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "#ff4757"},
                        'bgcolor': "#10151f",
                        'bordercolor': "#32405c"
                    }
                ))
                fig_disk.update_layout(height=180, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_disk, use_container_width=True)
                
    else:
        st.warning("No data yet — start main.py to begin monitoring.")
        
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ── Section 2: Historical Charts Panel
    st.markdown('<div class="legion-panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-header">System History</div>', unsafe_allow_html=True)
    
    df = get_recent_metrics(minutes=120)
    if not df.empty:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=df['datetime'], y=df['cpu_percent'],
            name='CPU', line=dict(color='#5dbcd2', width=2)
        ))

        fig.add_trace(go.Scatter(
            x=df['datetime'], y=df['ram_percent'],
            name='RAM', line=dict(color='#a55eea', width=2)
        ))

        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#a4abb6'),
            legend=dict(orientation='h', y=1.1),
            xaxis=dict(gridcolor='#32405c', showgrid=True),
            yaxis=dict(gridcolor='#32405c', showgrid=True, range=[0, 105], ticksuffix='%'),
            margin=dict(l=0, r=0, t=30, b=0),
            height=250,
            hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough data yet for charts.")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # ── Section 3: Anomaly Feed & Agent Log Panel
    st.markdown('<div class="legion-panel">', unsafe_allow_html=True)
    l_col1, l_col2 = st.columns(2)
    with l_col1:
        st.markdown('<div class="panel-header">Recent Anomalies</div>', unsafe_allow_html=True)
        recent_anomalies = get_recent_anomalies(hours=24)
        if recent_anomalies:
            for a in recent_anomalies[:5]:
                dt = datetime.fromtimestamp(a['timestamp']).strftime('%H:%M')
                st.markdown(f"""
                <div class="anomaly-card">
                    <strong>[{dt}] {a['metric_name']}</strong><br>
                    Value: {a['value']:.1f}% | {a['severity'].upper()}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("✅ No anomalies")

    with l_col2:
        st.markdown('<div class="panel-header">Agent Activity</div>', unsafe_allow_html=True)
        agent_actions = get_agent_actions(hours=24)
        if agent_actions:
            for action in agent_actions[:5]:
                dt = datetime.fromtimestamp(action['timestamp']).strftime('%H:%M')
                success_icon = '✅' if action.get('success') else '❌'
                st.markdown(f"""
                <div class="anomaly-card" style="border-left-color: #5dbcd2;">
                    <strong>{success_icon} [{dt}] {action.get('action')[:40]}...</strong><br>
                    Tier {action.get('tier')} | {action.get('agent_name')}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No agent actions yet.")
    st.markdown('</div>', unsafe_allow_html=True)

with col_edge:
    st.markdown('<div class="legion-panel" style="min-height: 80vh;">', unsafe_allow_html=True)
    st.markdown('<div class="panel-header">AGENT EDGE</div>', unsafe_allow_html=True)
    
    # Forecast Section
    st.markdown('**30-Min Forecast**')
    try:
        conn = get_connection()
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        if 'forecasts' in [t[0] for t in tables]:
            rows = conn.execute("SELECT * FROM forecasts ORDER BY timestamp DESC LIMIT 4").fetchall()
            if rows:
                for row in rows:
                    r = dict(row)
                    metric_name = r['metric'].replace('_percent', '').upper()
                    alert_color = {'critical': '#ff4757', 'warning': '#ffa502', 'normal': '#2ed573'}.get(r.get('alert_level', 'normal'), '#ffffff')
                    st.markdown(f"""
                        <div style="margin-bottom: 8px;">
                            <span style="color: {alert_color}; font-weight: bold;">{metric_name}</span><br>
                            <span style="font-size: 0.9em; color: #a4abb6;">15m: {r.get('predicted_in_15min', 0):.0f}% | 30m: {r.get('predicted_in_30min', 0):.0f}%</span>
                        </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No forecasts yet.")
        conn.close()
    except Exception as e:
        pass
        
    st.markdown('<hr style="border-color: #32405c;">', unsafe_allow_html=True)
    
    # Manual Controls Section
    st.markdown('**Quick Settings**')
    
    if st.button("🧹 Clean Temp Files"):
        with st.spinner("Cleaning..."):
            try:
                import tempfile
                temp_dir = Path(tempfile.gettempdir())
                freed = 0
                for f in temp_dir.rglob('*'):
                    try:
                        if f.is_file() and (time.time() - f.stat().st_mtime) / 3600 > 24:
                            freed += f.stat().st_size
                            f.unlink()
                    except: pass
                st.success(f"Freed {freed / (1024**2):.1f}MB")
            except Exception as e:
                st.error(f"Error: {e}")

    if st.button("💾 Free Page Cache"):
        with st.spinner("Freeing..."):
            try:
                import subprocess
                subprocess.run(['powershell', '-Command', '[System.GC]::Collect()'], capture_output=True)
                st.success("Cache Freed")
            except Exception as e:
                st.error(f"Error: {e}")
                
    st.markdown('</div>', unsafe_allow_html=True)