from __future__ import annotations

import argparse
import json
from collections import Counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .smoke import LOW_RISK_BOOKING


def measure_split(
    url: str,
    requests: int,
    declared_percent: int,
    host: str | None = None,
) -> Counter[str]:
    counts: Counter[str] = Counter()
    endpoint = url.rstrip("/") + "/predict"
    body = json.dumps(LOW_RISK_BOOKING).encode("utf-8")
    for _ in range(requests):
        headers = {"Content-Type": "application/json"}
        if host:
            headers["Host"] = host
        request = Request(
            endpoint,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=15) as response:
                result = json.loads(response.read())
                version = str(result.get("store_version") or result["model_version"])
                counts[version] += 1
        except (HTTPError, URLError, TimeoutError, KeyError, ValueError) as error:
            counts["ERROR"] += 1
            print(f"request failed: {error}")
    print(f"requests={requests} declared_canary_percent={declared_percent}")
    for version, count in sorted(counts.items()):
        print(f"version={version} responses={count}")
    if counts["ERROR"]:
        raise SystemExit(1)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Count KServe model versions under traffic.")
    parser.add_argument("--url", required=True)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--declared-percent", type=int, default=10)
    parser.add_argument("--host", help="Optional Host header for KServe gateway routing.")
    args = parser.parse_args()
    measure_split(args.url, args.requests, args.declared_percent, args.host)


if __name__ == "__main__":
    main()
