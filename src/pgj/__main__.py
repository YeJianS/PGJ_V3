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
    parser.add_argument("--objective-only", action="store_true",
                        help="GLM objective and reviewed structured answers, including independent text checks "
                             "(capture extra, PGJ_GLM_API_KEY for OCR, PGJ_GLM_CY_API_KEY for readers)")
    parser.add_argument("--prelocate-reviews", action="store_true",
                        help="Allow billed display locator calls for new exceptions before teacher review")
    parser.add_argument(
        "--proxy-headers",
        action="store_true",
        default=True,
        help="Trust X-Forwarded-* headers from local reverse proxy (127.0.0.1)",
    )
    args = parser.parse_args()

    readers = None
    if args.objective_only:
        from .objective_service import Readers
        readers = Readers.from_env()
    app = create_app(data_dir=args.data_dir, prelocate_reviews=args.prelocate_reviews, objective_readers=readers)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        proxy_headers=args.proxy_headers,
        forwarded_allow_ips="127.0.0.1",
    )


if __name__ == "__main__":
    main()
