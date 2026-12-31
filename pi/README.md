# Pi episode worker

The [Pi SDK](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/sdk.md) owns the model and tool loop for one coding attempt. The Python process controls the sampler, candidate state, deadlines and hidden grading. This worker never executes proposed Python or computes a reward.

## Installation and protocol checks

Use the same WSL environment as the Python runner. The [pinned package](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/package.json#L93-L98) requires Node 22.19 or newer. From the project root, run these after publishing the implementation.

```sh
npm ci --prefix pi --ignore-scripts --no-audit --no-fund
npm test --prefix pi
```

The tests launch the real SDK against scripted local HTTP responses. They check streamed tool arguments, a failed trial and repair, matched prompts and schemas, the call budget, rejected paths and server failure without a model or GPU.

## API

Launch `node pi/episode.mjs` as a fresh subprocess with a restricted environment. Write one JSON object to stdin and close stdin. Supply these fields.

| Field | Contract |
|---|---|
| `baseUrl` | `http://127.0.0.1:PORT/v1` for one trusted local worker |
| `model` | Exact local model ID, e.g. `qwen` |
| `task` | Episode instructions |
| `system` | JSON null for native Pi, otherwise the full matched system text |
| `tools` | Ordered OpenAI function definitions shared with the Python harness |
| `maxCalls` | Positive integer limit on model calls, including the final submission |

The caller supplies two local endpoints.

* **POST `/v1/chat/completions`** accepts [Pi’s OpenAI requests](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/ai/src/api/openai-completions.ts#L1420-L1455) and streams chat completion chunks over SSE. The sampler owns decoding and must record the exact token IDs, action log probabilities, masks and policy revision. Check the actual sampler inputs in both matched harnesses.
* **POST `/v1/tool`** takes `{"name":"read_file","arguments":{"path":"method.py"}}`, for example, and returns `{"text":"pass\\n","error":false,"done":false}`. Return raw UTF-8 Python text for reads. Writes accept `path` and `content`. Return HTTP 200 with `error=true` for a rejected agent action. Set `done=true` only after freezing a submission. Enforce all permissions, quotas, state transitions and time limits in Python, including rejecting mutations after submission. Transport and malformed response failures invalidate the attempt.

Stdout contains one JSON result with `done`, `calls` and `error` (message or null). Exit 0 includes ordinary no-submission attempts. Exit 1 indicates an infrastructure fault. Stderr streams timestamped JSON event records. Preserve both streams, separating infrastructure errors from scored failures.

## Scope and isolation

Native Pi retains its [read, edit and write tools](https://github.com/earendil-works/pi/tree/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/tools), backed by the runner’s virtual `method.py`. No shell tool is provided. Matched mode forwards every supplied definition and uses the [prompt override](https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/agent-session.ts#L1964-L1979). Each worker uses a temporary agent home with in-memory conversation and settings, offline model discovery, no automatic compaction, retries, or cache warming. The SDK does not isolate candidate execution. The runner must separately enforce the [registered isolation rules](../reports/implementation.md).
