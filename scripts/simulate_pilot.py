import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from digest.db import make_engine, make_sessions
from digest.simulation import simulate

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Синтетический пилот для дашборда и анализа")
    parser.add_argument("--db", type=Path, default=ROOT / "data/demo/pilot.db")
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--base", type=float, default=0.12)
    parser.add_argument("--lift", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    today = date.today()
    start = date.fromisoformat(str(np.busday_offset(today, -args.days, roll="backward")))
    args.db.parent.mkdir(parents=True, exist_ok=True)
    args.db.unlink(missing_ok=True)
    sessions = make_sessions(make_engine(f"sqlite:///{args.db.as_posix()}"))
    with sessions() as session:
        stats = simulate(session, start, args.days, args.users, args.base, args.lift, args.seed)
    print(json.dumps({"db": str(args.db), "start": str(start), **stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
