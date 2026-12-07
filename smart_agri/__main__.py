"""Command line entry point: one command per pipeline stage.

    python -m smart_agri ingest        download prices, weather, soil (incremental)
    python -m smart_agri prepare       validate + build features
    python -m smart_agri train         train + evaluate + log to MLflow
    python -m smart_agri promote       promote the newest candidate if it passes the gate
    python -m smart_agri monitor       drift + recent performance report
    python -m smart_agri pipeline      all of the above, in order
    python -m smart_agri serve         run the API locally
    python -m smart_agri rag-index     index PDFs in data/documents for PlowPal
    python -m smart_agri ask "..."     ask PlowPal from the terminal
    python -m smart_agri train-yield --file data/external/taiwan_yields.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from smart_agri.config import load_config


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Chinese crop names on Windows consoles
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="smart_agri", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", help="path to config.yaml (default: repo config or $SMART_AGRI_CONFIG)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("--only", choices=["prices", "weather", "soil"])
    p.add_argument("--crops", nargs="*")
    sub.add_parser("prepare")
    p = sub.add_parser("train")
    p.add_argument("--no-mlflow", action="store_true")
    p = sub.add_parser("promote")
    p.add_argument("--bundle-id")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("monitor")
    p.add_argument("--fail-on-alert", action="store_true")
    p = sub.add_parser("pipeline")
    p.add_argument("--skip-ingest", action="store_true")
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("rag-index")
    p.add_argument("--reset", action="store_true")
    p = sub.add_parser("ask")
    p.add_argument("question")
    p = sub.add_parser("train-yield")
    p.add_argument("--file", required=True, type=Path)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)

    def show(obj):
        print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))

    if args.cmd in ("ingest", "pipeline") and not getattr(args, "skip_ingest", False):
        from smart_agri.data import moa_prices, soil, weather

        only = getattr(args, "only", None)
        if only in (None, "weather"):
            weather.ingest_weather(cfg)
        if only in (None, "soil"):
            soil.ingest_soil(cfg)
        if only in (None, "prices"):
            moa_prices.ingest_prices(cfg, getattr(args, "crops", None))
    if args.cmd in ("prepare", "pipeline"):
        from smart_agri.prepare import prepare

        show(prepare(cfg) if args.cmd == "prepare" else {"data_version": prepare(cfg)["data_version"]})
    if args.cmd in ("train", "pipeline"):
        from smart_agri.train import train

        meta = train(cfg, track=not getattr(args, "no_mlflow", False))
        show({"bundle": meta["run_id"], "mlflow_run_id": meta["mlflow_run_id"], "test_metrics": meta["metrics"]})
    if args.cmd in ("promote", "pipeline"):
        from smart_agri.registry import promote

        d = promote(cfg, getattr(args, "bundle_id", None), getattr(args, "force", False))
        show({k: d[k] for k in ("candidate", "promoted", "reasons")})
    if args.cmd in ("monitor", "pipeline"):
        from smart_agri.monitoring import monitor

        r = monitor(cfg)
        show({"alerts": r["alerts"], "recent_performance": r["recent_performance"]})
        if getattr(args, "fail_on_alert", False) and r["alerts"]:
            return 2
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("smart_agri.serving.app:app", host=args.host, port=args.port)
    if args.cmd == "rag-index":
        from smart_agri.rag import build_index

        print(f"{build_index(cfg, args.reset)} new chunks indexed")
    if args.cmd == "ask":
        from smart_agri.rag import answer

        show(answer(cfg, args.question))
    if args.cmd == "train-yield":
        from smart_agri.yields import train_yield

        show(train_yield(cfg, args.file))
    return 0


if __name__ == "__main__":
    sys.exit(main())
