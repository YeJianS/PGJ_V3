"""CLI entry point for running the PGJ V3 loopback backend (default 127.0.0.1:8766)."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from .web import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PGJ V3 backend server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8766, help="Bind port (default 8766, legacy compatible)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/runtime"), help="Private runtime data dir")
    args = parser.parse_args()

    app = create_app(data_dir=args.data_dir)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
