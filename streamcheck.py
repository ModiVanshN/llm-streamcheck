"""Dependency-free streaming contract smoke tests for OpenAI-compatible APIs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import http.client
import json
import math
import os
from pathlib import Path
import ssl
import statistics
import time
from typing import BinaryIO, Iterator
from urllib.parse import urlsplit

MAX_LINE = 1024 * 1024
MAX_EVENTS = 10_000


class ProtocolError(Exception):
    """A bounded, non-sensitive protocol error code."""


def sse_events(stream: BinaryIO, deadline: float | None = None) -> Iterator[str]:
    """Yield complete data events; comments and other SSE fields are ignored."""
    data = []
    size = 0
    while True:
        if deadline is not None and time.monotonic() > deadline:
            raise ProtocolError("deadline_exceeded")
        line = stream.readline(MAX_LINE + 1)
        if not line:
            # An event without its terminating blank line is incomplete.
            if data:
                raise ProtocolError("incomplete_sse_event")
            return
        if len(line) > MAX_LINE:
            raise ProtocolError("sse_line_too_large")
        try:
            text = line.decode("utf-8").rstrip("\r\n")
        except UnicodeDecodeError:
            raise ProtocolError("invalid_utf8") from None
        if not text:
            if data:
                yield "\n".join(data)
                data, size = [], 0
            continue
        field, _, value = text.partition(":")
        if field == "data":
            value = value.removeprefix(" ")
            size += len(line)
            if size > MAX_LINE:
                raise ProtocolError("sse_event_too_large")
            data.append(value)


@dataclass
class Result:
    request: int
    ok: bool = False
    error: str | None = None
    http_status: int | None = None
    first_content_ms: float | None = None
    elapsed_ms: float = 0.0
    content_chunks: int = 0
    done: bool = False
    finish: bool = False
    completion_tokens: int | None = None


def endpoint(url: str):
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        raise ValueError("Use an HTTP(S) endpoint URL with no credentials, query or fragment")
    # Accessing port validates its syntax and range.
    return parsed, parsed.port


def run_one(request: int, url: str, model: str, prompt: str, max_tokens: int,
            timeout: float, require_usage: bool, key: str | None) -> Result:
    parsed, port = endpoint(url)
    result = Result(request)
    start = time.monotonic()
    conn = None
    try:
        cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        conn = cls(parsed.hostname, port, timeout=timeout)
        body = {
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "stream": True,
        }
        if require_usage:
            body["stream_options"] = {"include_usage": True}
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if key:
            headers["Authorization"] = "Bearer " + key
        # No redirects: never forward auth to another host.
        conn.request("POST", parsed.path or "/", body=json.dumps(body), headers=headers)
        with conn.getresponse() as response:
            result.http_status = response.status
            if response.status != 200:
                raise ProtocolError("http_error")
            if response.getheader("Content-Type", "").split(";")[0].strip().lower() != "text/event-stream":
                raise ProtocolError("wrong_content_type")
            for index, event in enumerate(sse_events(response, start + timeout)):
                if index >= MAX_EVENTS:
                    raise ProtocolError("too_many_events")
                if time.monotonic() - start > timeout:
                    raise ProtocolError("deadline_exceeded")
                if event.strip() == "[DONE]":
                    result.done = True
                    break
                try:
                    chunk = json.loads(event)
                except json.JSONDecodeError:
                    raise ProtocolError("invalid_json") from None
                if not isinstance(chunk, dict):
                    raise ProtocolError("invalid_chunk")
                if "error" in chunk:
                    raise ProtocolError("server_stream_error")
                usage = chunk.get("usage")
                if usage is not None:
                    if not isinstance(usage, dict):
                        raise ProtocolError("invalid_usage")
                    tokens = usage.get("completion_tokens")
                    if type(tokens) is not int or tokens < 0:
                        raise ProtocolError("invalid_usage")
                    result.completion_tokens = tokens
                choices = chunk.get("choices")
                if not isinstance(choices, list):
                    raise ProtocolError("invalid_choices")
                for choice in choices:
                    if not isinstance(choice, dict) or choice.get("index") != 0:
                        raise ProtocolError("unexpected_choice")
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        raise ProtocolError("invalid_delta")
                    content = delta.get("content")
                    if content is not None and not isinstance(content, str):
                        raise ProtocolError("invalid_content")
                    if content:
                        if result.finish:
                            raise ProtocolError("content_after_finish")
                        if result.first_content_ms is None:
                            result.first_content_ms = (time.monotonic() - start) * 1000
                        result.content_chunks += 1
                    finish = choice.get("finish_reason")
                    if finish is not None:
                        if not isinstance(finish, str) or not finish:
                            raise ProtocolError("invalid_finish")
                        if result.finish:
                            raise ProtocolError("duplicate_finish")
                        result.finish = True
            if not result.done:
                raise ProtocolError("missing_done")
            if not result.finish:
                raise ProtocolError("missing_finish")
            if not result.content_chunks:
                raise ProtocolError("missing_content")
            if require_usage and result.completion_tokens is None:
                raise ProtocolError("missing_usage")
            result.ok = True
    except ProtocolError as exc:
        result.error = str(exc)
    except (TimeoutError, ssl.SSLError):
        result.error = "timeout_or_tls_error"
    except (OSError, http.client.HTTPException, ValueError):
        result.error = "transport_error"
    finally:
        if conn:
            conn.close()
        result.elapsed_ms = (time.monotonic() - start) * 1000
    return result


def percentile(values: list[float], q: float) -> float | None:
    """Nearest-rank percentile; small samples are intentionally not interpolated."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summarize(results: list[Result], *, p95_limit: float | None = None) -> dict:
    good = [r for r in results if r.ok]
    times = [r.first_content_ms for r in good if r.first_content_ms is not None]
    p95 = percentile(times, .95)
    errors = {}
    for r in results:
        if r.error:
            errors[r.error] = errors.get(r.error, 0) + 1
    status = bool(results) and len(good) == len(results)
    if p95_limit is not None:
        status = status and p95 is not None and p95 <= p95_limit
    return {
        "schema_version": 1, "passed": status, "requests": len(results),
        "successful": len(good), "errors": errors,
        "first_content_ms": {"median": statistics.median(times) if times else None, "p95": p95},
        "p95_limit_ms": p95_limit,
        "results": [asdict(r) for r in results],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Full /v1/chat/completions endpoint")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", default="Reply with exactly two short words.")
    parser.add_argument("--requests", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--require-usage", action="store_true")
    parser.add_argument("--max-p95-ms", type=float, help="Fail if p95 first visible content exceeds this")
    parser.add_argument("--output", type=Path, help="Write JSON report to this path")
    args = parser.parse_args(argv)
    try:
        endpoint(args.url)
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.requests <= 1000 or not 1 <= args.concurrency <= min(32, args.requests):
        parser.error("requests must be 1..1000 and concurrency 1..min(32, requests)")
    if not 1 <= args.max_tokens <= 4096:
        parser.error("max-tokens must be 1..4096")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    if args.max_p95_ms is not None and (not math.isfinite(args.max_p95_ms) or args.max_p95_ms <= 0):
        parser.error("max-p95-ms must be finite and positive")
    key = os.getenv("OPENAI_API_KEY")
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda i: run_one(
            i, args.url, args.model, args.prompt, args.max_tokens,
            args.timeout, args.require_usage, key), range(1, args.requests + 1)))
    report = summarize(results, p95_limit=args.max_p95_ms)
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
