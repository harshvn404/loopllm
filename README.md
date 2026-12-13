# AgentOS

tiny agent runtime that actually ships receipts.

you drop an objective → it plans, hits tools (search + fetch pages), and comes back with a structured answer + evidence. no vibes-only output. receipts or it didn't happen.

this is not a "call an LLM once and pray" toy. it's a bounded, observable, schema-enforced agent loop built like something you'd actually run.

## demo

watch it cook:

<video src="docs/demo.mov" controls width="100%"></video>

*[can't play inline? open the file →](docs/demo.mov)*

## technical details

the boring-but-crucial stuff that makes this prod-shaped instead of demo-core.

### core agent loop

- step-based runtime: model decides → tools run → observations feed back → repeat until final
- hard `max_steps` ceiling (CLI/runtime default `8`, API default `12`, clamped `1..20`) so it can't spin forever
- wall-clock `timeout` deadline checked every step (`TimeoutError` if blown; API clamps `timeout` to `<=300s`)
- model failures don't nuke the run — step is recorded as `model_error` and the loop keeps going
- step limit exhaustion raises cleanly (`agent exceeded step limit`) instead of hanging mid-vibes
- every decision is one of two kinds: `tool` (call tools) or `final` (emit the result envelope)

### structured output + validation feedback

- finals must be valid JSON matching a locked result envelope (`schema_version`, `status`, `answer`, `evidence`, `assumptions`, `limitations`, `next_steps`, `payload`)
- JSON Schema Draft 2020-12 validation via `jsonschema` — `additionalProperties: false`, required fields, typed evidence confidence (`high|medium|low`)
- typed payload schemas too (e.g. `competitor_research` requires `>=5` alternatives with `name` / `pricing` / `evidence` URLs)
- invalid finals don't get a free pass: validation errors are turned into explicit feedback, injected into history, and the model gets another shot
- `max_final_retries` (default `2`) caps the retry loop; after that it fails loud with the validation errors
- DeepSeek provider forces `response_format: json_object` + disables "thinking" noise so structured output stays on rails

### tool execution (parallel, bounded, fail-soft)

- OpenAI-style tool calling with a real registry + per-tool arg validation before execution
- bad args / unknown tools / tool exceptions become observations (`error: ...`) fed back into history — the loop recovers instead of dying
- malformed tool argument JSON from the model is caught at parse time and reported without running the tool
- parallel tool batches via `ThreadPoolExecutor` (order preserved in results)
- blast-radius cap: `max_tool_calls_per_turn` (default `5`) — extras are rejected with an explicit error, not silently ignored
- each tool call tracks `started_at` / `finished_at` / `duration_ms`

### timeouts, retries, rate-limit handling

- agent-level deadline (monotonic clock) across the whole run
- provider HTTP timeout (`30s`) on chat completions
- `fetch_url` timeout (`20s`), plus hard read caps: `max_bytes=200_000`, `max_chars=8000`, truncation flagged in the payload
- `web_search` retries up to **3** attempts with exponential backoff (`2^attempt`) on `408` / `429` / `5xx` — classic rate-limit + transient failure handling
- search summaries truncated at `1200` chars so context doesn't explode
- URL scheme allowlist (`http`/`https` only) before fetch

### observability + persistence

- structured step kinds persisted: `tool_batch`, `final`, `final_invalid`, `validation_feedback`, `model_error`
- Postgres tables for `executions`, `agent_steps`, `tool_executions` (with durations, args, results, errors)
- execution lifecycle: `running` → `completed` | `failed`, with `execution_id` returned to callers
- live event stream for UI/ops: `started`, `status`, `delta`, `tool_call`, `tool_result`, `tool_error`, `result`, `error`, `completed`
- SSE streaming endpoint (`POST /run/stream`) + blocking `POST /run`
- lookup APIs for execution / steps / tool traces when DB is wired
- logging at step, tool, and execution boundaries (including duration + payload size)

### API + frontend contracts

- FastAPI with CORS locked to local frontend origins
- request validation via Pydantic (`objective` min length, bounded `max_steps` / `timeout`)
- frontend consumes SSE live — activity feed, streaming deltas, evidence panel, status badges
- result envelope is the contract end-to-end: CLI, API, and UI all speak the same schema

### research discipline (prompt + tools)

- system prompt forces: search → fetch primary URLs → then claim; snippets alone are not enough
- evidence must cite sources with confidence; contested / unconfirmed stuff goes in `limitations`
- no inventing titles/dates/numbers — exact facts from tool evidence only
- HTML fetch strips scripts/styles/nav chrome and returns readable text, not raw soup

## what's in the box

- **agent loop** — multi-step runs with tool calls, timeouts, retries
- **tools** — web search + URL fetch
- **structured results** — answer, evidence, assumptions, limitations
- **API** — FastAPI with streaming (`/run/stream`)
- **frontend** — Next.js UI so you can watch it cook live
- **persistence** — optional Postgres for executions / steps / tool logs

stack: Python + FastAPI + DeepSeek · Next.js · Postgres (optional)

## quick start

### 1. env

```bash
cp .env.example .env
```

slap your `DEEPSEEK_API_KEY` in there. `DATABASE_URL` is optional — skip it if you don't care about saving runs.

### 2. backend

```bash
uv sync
uv run python -m agentos.db.migrate   # only if you're using Postgres
uv run uvicorn agentos.api:app --reload --port 8000
```

or just yeet a one-off from the CLI:

```bash
uv run main.py "what's the latest on NVIDIA?"
```

### 3. frontend

```bash
cd frontend
cp .env.example .env   # points at http://localhost:8000
pnpm install
pnpm dev
```

open [http://localhost:3000](http://localhost:3000) and give it a task.

## project layout

```
agentos/       # runtime, tools, db, api
frontend/      # Next.js UI
docs/          # demo video + docs assets
migrations/    # Postgres schema
tests/         # pytest
main.py        # CLI entry
```

## api cheat sheet

| route | vibe |
| --- | --- |
| `GET /health` | are we up |
| `POST /run` | run + wait for the full result |
| `POST /run/stream` | SSE stream (status, tools, deltas) |
| `GET /executions/{id}` | replay a saved run (needs DB) |

## tests

```bash
uv run pytest
```

## notes

- needs a DeepSeek key. no key, no agent. that's the lore.
- Postgres is nice-to-have for history / debugging — not required to run.
- keep objectives concrete. vague prompts = mid results.
