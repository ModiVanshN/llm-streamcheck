# LLM StreamCheck

A zero-dependency **streaming contract smoke test** for OpenAI-compatible chat
completion endpoints. Catch malformed or truncated SSE, missing finish signals,
missing usage, and excessive first-visible-content latency before shipping a
local-model deployment.

Full load-testing frameworks such as [GuideLLM](https://github.com/vllm-project/guidellm)
and [LLMPerf](https://github.com/ray-project/llmperf) are better for deep throughput
and capacity benchmarking. StreamCheck is deliberately smaller: a deterministic,
CI-friendly protocol gate that needs only Python. It doesn't replace them.

## Quick start

Requires Python 3.10+. Start an OpenAI-compatible server first (e.g. your vLLM
or Ollama compatibility endpoint). Use your deployed model name.

```bash
python streamcheck.py --url http://localhost:8000/v1/chat/completions \
  --model your-model --requests 8 --concurrency 2 \
  --max-p95-ms 2500 --output report.json
```

For a server requiring authentication, set `OPENAI_API_KEY` in your environment
and use HTTPS for non-local endpoints. The tool never intentionally prints or
writes prompts, API keys, model answers, or HTTP error bodies.

Add `--require-usage` when your server supports
`stream_options.include_usage` and you need reported output-token counts.

## What it checks

| Check | Behavior |
| --- | --- |
| HTTP status and content type | Requires HTTP 200 and `text/event-stream` |
| SSE framing and JSON | Parses complete events, multiline data and comment heartbeats |
| Chat completion chunks | Requires single-choice index 0 and well-formed deltas |
| Lifecycle | Requires visible content, finish reason and `[DONE]`; rejects duplicate finish or content after finish |
| Usage | Optional required completion-token count; never estimates tokens |
| Latency | Reports median/p95 time to first visible content; optional p95 failure gate |
| Exit status | 0 if all probes and configured latency gate pass; 1 on failure; 2 for invalid CLI arguments |

```mermaid
flowchart LR
    A[CLI and bounded workers] --> B[Chat completion endpoint]
    B --> C[SSE parser]
    C --> D[Contract validation]
    D --> E[JSON report]
    E --> F[CI exit gate]
```

## Run tests without an LLM

```bash
python -m unittest discover -s tests -v
```

The integration suite starts synthetic local HTTP servers and exercises actual
HTTP/SSE parsing, both CLI exit paths, and concurrent requests.
It does not use a live LLM, API key, GPU or paid inference.

## Scope and limitations

- This is a **strict text-only, single-choice** OpenAI-style chat streaming
  smoke test, not a general conformance certificate. Tool calls, reasoning-only
  streams, multimodal content, alternate response formats and providers that
  omit `[DONE]` are not supported.
- First-visible-content latency is measured client-side from request start;
  it includes connection/setup, server queueing and buffered delivery. It is
  **not** token-level TTFT. Chunks are not tokens. p95 uses nearest rank; small
  samples are not statistically stable. Only successful probes inform latency.
- Timeout is a socket inactivity timeout plus elapsed checks between SSE lines
  and events, not a hard preemptive deadline for a peer slowly sending a line.
- Reports intentionally omit raw content. Use a non-sensitive synthetic
  prompt and a server you are authorized to test; the probe sends real requests
  and may incur inference charges.
- No production benchmark or compatibility certification is claimed for v0.1.
- AI assisted implementation and tests. Review before adopting in production.
