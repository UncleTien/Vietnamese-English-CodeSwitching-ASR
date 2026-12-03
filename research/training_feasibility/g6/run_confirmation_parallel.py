"""Supervise four resumable evaluation-only extraction workers; stop all on failure."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "confirmation_4mib_worker_logs"
LOGS.mkdir(exist_ok=True)
workers = []
handles = []


def stop_all(*_):
    for p in workers:
        if p.poll() is None:
            p.terminate()
    for p in workers:
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


signal.signal(signal.SIGINT, stop_all)
signal.signal(signal.SIGTERM, stop_all)
try:
    for n in range(4):
        handle = (LOGS / f"worker{n}.log").open("a")
        handles.append(handle)
        workers.append(subprocess.Popen([sys.executable, str(HERE / "extract_confirmation_audio.py"),
                                         "--full", "--workers", "4", "--worker-index", str(n)],
                                        stdout=handle, stderr=subprocess.STDOUT, env=os.environ.copy()))
    print("STARTED", [(n, p.pid) for n, p in enumerate(workers)], flush=True)
    start = time.monotonic()
    while True:
        states = [p.poll() for p in workers]
        if any(s is not None and s != 0 for s in states):
            stop_all()
            raise SystemExit(f"WORKER_FAILURE {states}; inspect {LOGS}")
        if all(s == 0 for s in states):
            print(f"ALL_WORKERS_COMPLETE elapsed_sec={time.monotonic()-start:.1f}", flush=True)
            break
        time.sleep(60)
        print(f"RUNNING elapsed_sec={time.monotonic()-start:.1f} states={[p.poll() for p in workers]}", flush=True)
finally:
    stop_all()
    for h in handles:
        h.close()
