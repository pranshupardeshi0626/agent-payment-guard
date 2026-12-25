"""One-command launcher for Agent Payment Guard.

Starts BOTH the FastAPI backend and the Streamlit UI, then stops both cleanly
when you press Ctrl+C.

Usage:
    python run.py
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent
API_HOST = "127.0.0.1"
API_PORT = 8000
API_HEALTH_URL = f"http://{API_HOST}:{API_PORT}/api/health"


def _wait_for_api(timeout_seconds: float = 90.0) -> bool:
    """Wait until FastAPI responds on /api/health."""
    start = time.time()
    deadline = start + timeout_seconds
    next_note = start + 10.0
    while time.time() < deadline:
        try:
            resp = httpx.get(API_HEALTH_URL, timeout=1.5)
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        if time.time() >= next_note:
            print(f"Still waiting for FastAPI ({int(time.time() - start)}s) ...", flush=True)
            next_note += 10.0
        time.sleep(0.5)
    return False


def main() -> int:
    print("Starting FastAPI backend on http://127.0.0.1:8000 ...")
    api_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.api.main:app",
            "--host",
            API_HOST,
            "--port",
            str(API_PORT),
        ],
        cwd=str(PROJECT_ROOT),
    )

    ui_proc: subprocess.Popen | None = None
    try:
        if not _wait_for_api():
            print("FastAPI did not start in time. Stopping.")
            api_proc.terminate()
            return 1

        print("FastAPI is ready. Starting Streamlit UI on http://localhost:8501 ...")
        ui_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "src/ui/app.py",
                "--server.port",
                "8501",
            ],
            cwd=str(PROJECT_ROOT),
        )
        return ui_proc.wait()
    except KeyboardInterrupt:
        print("\nStopping Streamlit and FastAPI ...")
        return 0
    finally:
        for proc in (ui_proc, api_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
