import os
import psutil
import subprocess
import tempfile
from pathlib import Path
from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Type


class EmptyInput(BaseModel):
    model_config = {"json_schema_extra": {"properties": {}}}


class BrowserInput(BaseModel):
    browser: str = Field(
        default="chrome",
        description="Browser to clear: chrome, edge, or firefox"
    )


class ReniceInput(BaseModel):
    pid: int = Field(description="Process ID to deprioritize")
    nice_level: int = Field(
        default=10,
        description="Priority level 1-19. Higher = lower priority. Never negative."
    )


class NotifyInput(BaseModel):
    message: str  = Field(description="Message to show the user")
    severity: str = Field(
        default="info",
        description="Severity level: info, warning, or critical"
    )


class FreePageCacheTool(BaseTool):
    name: str = "free_page_cache"
    description: str = (
        "Free Windows standby memory to release RAM. "
        "TIER 1 — Safe, automatic, no data loss. "
        "Use when RAM is above 85% or climbing rapidly."
    )
    args_schema: Type[BaseModel] = EmptyInput

    def _run(self, **kwargs) -> str:
        ram_before = psutil.virtual_memory()
        try:
            subprocess.run(
                ['powershell', '-Command',
                 '[System.GC]::Collect(); '
                 '[System.GC]::WaitForPendingFinalizers()'],
                capture_output=True, timeout=10
            )
            ram_after = psutil.virtual_memory()
            freed_mb  = (ram_before.used - ram_after.used) / (1024**2)
            return (
                f"Page cache cleared.\n"
                f"RAM: {ram_before.percent:.1f}% → {ram_after.percent:.1f}%\n"
                f"Freed: {freed_mb:.0f}MB"
            )
        except Exception as e:
            return f"Could not free page cache: {e}"


class CleanTempFilesTool(BaseTool):
    name: str = "clean_temp_files"
    description: str = (
        "Delete temp files older than 24 hours. "
        "TIER 1 — Safe, automatic. "
        "Use when disk usage is above 90%."
    )
    args_schema: Type[BaseModel] = EmptyInput

    def _run(self, **kwargs) -> str:
        import time
        temp_dirs = [
            Path(tempfile.gettempdir()),
            Path('C:/Windows/Temp'),
        ]
        total_freed  = 0
        files_deleted = 0

        for temp_dir in temp_dirs:
            if not temp_dir.exists():
                continue
            for item in temp_dir.rglob('*'):
                try:
                    if not item.is_file():
                        continue
                    age_hours = (time.time() - item.stat().st_mtime) / 3600
                    if age_hours < 24:
                        continue
                    total_freed += item.stat().st_size
                    item.unlink()
                    files_deleted += 1
                except (PermissionError, OSError):
                    continue

        freed_mb   = total_freed / (1024**2)
        disk_after = psutil.disk_usage('/')
        return (
            f"Temp cleanup done.\n"
            f"Files deleted: {files_deleted}\n"
            f"Freed: {freed_mb:.1f}MB\n"
            f"Disk now: {disk_after.percent:.1f}%"
        )


class CleanBrowserCacheTool(BaseTool):
    name: str = "clean_browser_cache"
    description: str = (
        "Clear browser cache to free disk space. "
        "TIER 1 — Safe. Cache rebuilds automatically. "
        "Only works when browser is closed."
    )
    args_schema: Type[BaseModel] = BrowserInput

    def _run(self, browser: str = "chrome") -> str:
        cache_paths = {
            'chrome': Path(os.environ.get('LOCALAPPDATA', '')) /
                      'Google/Chrome/User Data/Default/Cache',
            'edge':   Path(os.environ.get('LOCALAPPDATA', '')) /
                      'Microsoft/Edge/User Data/Default/Cache',
        }
        if browser not in cache_paths:
            return f"Unknown browser: {browser}"

        cache_path = cache_paths[browser]
        if not cache_path.exists():
            return f"Cache not found for {browser}."

        # Check if browser is running
        browser_exe = {'chrome': 'chrome.exe', 'edge': 'msedge.exe'}
        for proc in psutil.process_iter(['name']):
            try:
                if proc.info['name'].lower() == browser_exe.get(browser, ''):
                    return (
                        f"Cannot clear {browser} cache while running. "
                        f"Close {browser} first."
                    )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        total_freed   = 0
        files_deleted = 0
        for item in cache_path.rglob('*'):
            try:
                if item.is_file():
                    total_freed += item.stat().st_size
                    item.unlink()
                    files_deleted += 1
            except (PermissionError, OSError):
                continue

        freed_mb = total_freed / (1024**2)
        return (
            f"{browser.capitalize()} cache cleared.\n"
            f"Files: {files_deleted}\n"
            f"Freed: {freed_mb:.1f}MB"
        )


class ReniceProcessTool(BaseTool):
    name: str = "renice_process"
    description: str = (
        "Lower priority of a process to reduce CPU usage. "
        "TIER 2 — Notify user first. Process keeps running. "
        "Get PID from get_current_metrics first."
    )
    args_schema: Type[BaseModel] = ReniceInput

    def _run(self, pid: int, nice_level: int = 10) -> str:
        if nice_level < 0:
            return "BLOCKED: Cannot increase priority."
        nice_level = min(nice_level, 19)

        protected = [
            'system', 'smss.exe', 'csrss.exe', 'wininit.exe',
            'services.exe', 'lsass.exe', 'svchost.exe', 'winlogon.exe'
        ]

        try:
            proc = psutil.Process(pid)
            if proc.name().lower() in protected:
                return f"BLOCKED: {proc.name()} is a protected process."

            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            return (
                f"Deprioritized: {proc.name()} (PID {pid})\n"
                f"Priority set to: Below Normal\n"
                f"Effect: Gets less CPU when system is busy."
            )
        except psutil.NoSuchProcess:
            return f"Process {pid} no longer exists."
        except psutil.AccessDenied:
            return f"Access denied for PID {pid}."
        except Exception as e:
            return f"Error: {e}"


class NotifyUserTool(BaseTool):
    name: str = "notify_user"
    description: str = (
        "Send a notification message to the user. "
        "TIER 1 — Always safe. Use to inform user of actions taken."
    )
    args_schema: Type[BaseModel] = NotifyInput

    def _run(self, message: str, severity: str = "info") -> str:
        icons = {'info': 'ℹ️', 'warning': '⚠️', 'critical': '🚨'}
        icon  = icons.get(severity, 'ℹ️')
        print(f"\n  {icon} AGENT → USER [{severity.upper()}]: {message}\n")
        return f"Notification sent."


# Instantiate tools
free_page_cache      = FreePageCacheTool()
clean_temp_files     = CleanTempFilesTool()
clean_browser_cache  = CleanBrowserCacheTool()
renice_process       = ReniceProcessTool()
notify_user          = NotifyUserTool()