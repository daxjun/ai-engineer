"""Launch the integrated local desk. Ctrl+C stops both child processes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
API = "http://127.0.0.1:8010"
UI = "http://127.0.0.1:8510"


def already_running():
    try:
        with urlopen(API+"/openapi.json",timeout=2) as response:
            schema = json.load(response)
        if schema.get("info",{}).get("title") != "IT Ticket Assistant" or "/services" not in schema.get("paths",{}):
            return False
        with urlopen(UI+"/_stcore/health",timeout=2) as response:
            return response.read(16).strip() == b"ok"
    except (OSError, ValueError):
        return False


def main():
    if already_running():
        print(f"Analyst desk is already running. Open {UI}")
        return
    env = {**os.environ, "PYTHONUTF8":"1", "OPENBLAS_NUM_THREADS":"1", "TICKET_API_URL":API}
    backend = subprocess.Popen([sys.executable,"-m","uvicorn","api:app","--port","8010"],cwd=ROOT,env=env)
    processes = [backend]
    try:
        for _ in range(120):
            if backend.poll() is not None:
                raise SystemExit("Backend startup failed. See the error above.")
            try:
                with urlopen(API+"/services",timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.5)
        else:
            raise SystemExit("Backend startup timed out.")
        ui = subprocess.Popen([sys.executable,"-m","streamlit","run","frontend.py","--server.address",
                               "127.0.0.1","--server.port","8510","--server.headless","true"],cwd=ROOT,env=env)
        processes.append(ui)
        for _ in range(60):
            if ui.poll() is not None or backend.poll() is not None:
                raise SystemExit("App startup failed. See the service error above.")
            if already_running():
                break
            time.sleep(0.5)
        else:
            raise SystemExit("Frontend startup timed out.")
        print(f"Analyst desk: {UI}",flush=True)
        while all(p.poll() is None for p in processes):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            p.wait()


if __name__ == "__main__":
    main()
