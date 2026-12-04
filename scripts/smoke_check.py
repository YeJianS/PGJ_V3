"""Read-only HTTP smoke check for PGJ V3 backend (compatible with legacy 8766 switchover gates)."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


def _request(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PGJ V3 HTTP smoke checks.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8766", help="Backend base URL")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    checks = [
        ("/api/health", 200),
        ("/api/capture-device/roster", 401),
        ("/api/classes", 401),
    ]
    failed = False
    for path, expected in checks:
        url = f"{base}{path}"
        try:
            code, body = _request(url)
        except Exception as exc:
            print(f"[FAIL] {path}: {exc}")
            failed = True
            continue
        ok = code == expected
        if path == "/api/health" and ok:
            try:
                ok = json.loads(body).get("status") == "ok"
            except Exception:
                ok = False
        status_tag = "OK" if ok else "FAIL"
        print(f"[{status_tag}] {path} -> HTTP {code} (expected {expected})")
        if not ok:
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
