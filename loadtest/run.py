import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil
from sqlalchemy import text

from digest.config import get_settings
from digest.db import make_engine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "load"
PY = sys.executable
ONBOARD_BASE = 2 * 10**12


def server_cpus(cores: int) -> list[int]:
    return list(range(0, 2 * cores, 2))


def port_busy(port: int) -> bool:
    return any(c.laddr.port == port and c.status == "LISTEN" for c in psutil.net_connections("tcp"))


def start_api(cores: int, workers: int, port: int) -> subprocess.Popen:
    if port_busy(port):
        raise RuntimeError(f"порт {port} занят")
    me = psutil.Process()
    everything = me.cpu_affinity()
    me.cpu_affinity(server_cpus(cores))
    proc = subprocess.Popen(
        [
            PY,
            "-m",
            "uvicorn",
            "--factory",
            "digest.api:create_app",
            "--port",
            str(port),
            "--workers",
            str(workers),
            "--log-level",
            "warning",
        ],
        cwd=ROOT,
        env=os.environ | {"EMBEDDING_THREADS": str(max(cores // workers, 1))},
    )
    me.cpu_affinity([c for c in everything if c not in server_cpus(cores)])
    for _ in range(120):
        try:
            health = httpx.get(f"http://localhost:{port}/health", timeout=2)
            if health.status_code == 200 and health.json().get("status") == "ok":
                return proc
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(1)
    stop_api(proc, port)
    raise RuntimeError("API не поднялся")


def stop_api(proc: subprocess.Popen, port: int) -> None:
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for child in children:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    proc.kill()
    proc.wait()
    for _ in range(60):
        if not port_busy(port):
            return
        time.sleep(1)


def run_locust(user_class: str, users: int, duration: str, port: int, prefix: Path) -> None:
    subprocess.run(
        [
            PY,
            "-m",
            "locust",
            "-f",
            "loadtest/locustfile.py",
            user_class,
            "--headless",
            "--only-summary",
            "--reset-stats",
            "-u",
            str(users),
            "-r",
            str(users),
            "-t",
            duration,
            "--host",
            f"http://localhost:{port}",
            "--csv",
            str(prefix),
            "--exit-code-on-error",
            "0",
        ],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    for extra in ("_stats_history.csv", "_exceptions.csv"):
        Path(f"{prefix}{extra}").unlink(missing_ok=True)


def cleanup_onboarded() -> None:
    with make_engine(get_settings().database_url).begin() as conn:
        conn.execute(text("delete from users where id >= :base"), {"base": ONBOARD_BASE})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario", choices=["mixed", "onboarding"])
    parser.add_argument("--configs", nargs="+", default=["1x1", "2x2", "4x4"])
    parser.add_argument("--users", nargs="+", type=int, default=[10, 25, 50, 100, 200, 400, 800])
    parser.add_argument("--duration", default="40s")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    user_class = "Reader" if args.scenario == "mixed" else "Onboarder"
    for config in args.configs:
        cores, workers = map(int, config.split("x"))
        proc = start_api(cores, workers, args.port)
        try:
            for users in args.users:
                prefix = OUT / f"{args.scenario}_c{cores}w{workers}_u{users}"
                print(f"{args.scenario} {config} users={users}", flush=True)
                run_locust(user_class, users, args.duration, args.port, prefix)
        finally:
            stop_api(proc, args.port)
            if args.scenario == "onboarding":
                cleanup_onboarded()


if __name__ == "__main__":
    main()
