import contextlib
import io
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import unittest

from streamcheck import endpoint, percentile, run_one, sse_events, summarize, ProtocolError


def event(data):
    return "data: " + json.dumps(data) + "\n\n"


def chunk(delta=None, finish=None):
    return event({"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]})


VALID = (": heartbeat\n\n" + chunk({"role": "assistant"}) +
         chunk({"content": "hello"}) + chunk({"content": " world"}) +
         chunk(finish="stop"))
USAGE = event({"choices": [], "usage": {"completion_tokens": 2}})
DONE = "data: [DONE]\n\n"


@contextlib.contextmanager
def serving(body, *, status=200, content_type="text/event-stream"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body.encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class StreamTests(unittest.TestCase):
    def probe(self, body, *, require_usage=False, status=200, content_type="text/event-stream"):
        with serving(body, status=status, content_type=content_type) as url:
            return run_one(1, url, "test", "test", 8, 3, require_usage, None)

    def test_valid_stream(self):
        r = self.probe(VALID + USAGE + DONE, require_usage=True)
        self.assertTrue(r.ok)
        self.assertEqual(r.content_chunks, 2)
        self.assertEqual(r.completion_tokens, 2)
        self.assertIsNotNone(r.first_content_ms)

    def test_missing_done(self):
        self.assertEqual(self.probe(VALID).error, "missing_done")

    def test_missing_finish(self):
        self.assertEqual(self.probe(chunk({"content": "hi"}) + DONE).error, "missing_finish")

    def test_no_content(self):
        self.assertEqual(self.probe(chunk(finish="stop") + DONE).error, "missing_content")

    def test_missing_usage(self):
        self.assertEqual(self.probe(VALID + DONE, require_usage=True).error, "missing_usage")

    def test_invalid_usage(self):
        self.assertEqual(self.probe(VALID + event({"choices": [], "usage": {"completion_tokens": True}}) + DONE).error, "invalid_usage")

    def test_server_error_not_leaked(self):
        r = self.probe(event({"error": {"message": "private text"}}))
        self.assertEqual(r.error, "server_stream_error")
        self.assertNotIn("private", str(r))

    def test_invalid_json(self):
        self.assertEqual(self.probe("data: {oops}\n\n").error, "invalid_json")

    def test_http_error(self):
        r = self.probe("private", status=401)
        self.assertEqual(r.error, "http_error")
        self.assertEqual(r.http_status, 401)

    def test_wrong_content_type(self):
        self.assertEqual(self.probe("{}", content_type="application/json").error, "wrong_content_type")

    def test_content_after_finish(self):
        self.assertEqual(self.probe(VALID + chunk({"content": "oops"}) + DONE).error, "content_after_finish")

    def test_split_sse(self):
        data = io.BytesIO(b": keepalive\r\ndata: first\r\ndata: second\r\n\r\n")
        self.assertEqual(list(sse_events(data)), ["first\nsecond"])

    def test_unterminated_event(self):
        with self.assertRaisesRegex(ProtocolError, "incomplete_sse_event"):
            list(sse_events(io.BytesIO(b"data: hi\n")))

    def test_endpoint_validation(self):
        for url in ("ftp://host/path", "http://u:p@host/path", "http://host/path?secret=1"):
            with self.assertRaises(ValueError):
                endpoint(url)

    def test_percentile(self):
        self.assertEqual(percentile([1, 2, 3, 100], .95), 100)
        self.assertIsNone(percentile([], .95))

    def test_latency_gate(self):
        r = self.probe(VALID + DONE)
        r.first_content_ms = 101
        self.assertFalse(summarize([r], p95_limit=100)["passed"])
        self.assertTrue(summarize([r], p95_limit=102)["passed"])

    def test_cli_parallel(self):
        with serving(VALID + DONE) as url:
            proc = subprocess.run([sys.executable, "streamcheck.py", "--url", url,
                                   "--model", "test", "--requests", "4", "--concurrency", "2"],
                                  capture_output=True, text=True, timeout=10,
                                  env={**os.environ, "OPENAI_API_KEY": ""})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["successful"], 4)

    def test_cli_failure_exit(self):
        with serving(VALID) as url:
            proc = subprocess.run([sys.executable, "streamcheck.py", "--url", url,
                                   "--model", "test", "--requests", "1"],
                                  capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 1)
        self.assertFalse(json.loads(proc.stdout)["passed"])


if __name__ == "__main__":
    unittest.main()
