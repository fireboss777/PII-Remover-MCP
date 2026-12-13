# PII-Remover-MCP

[![MCP](https://img.shields.io/badge/Model%20Context%20Protocol-%E2%9C%93-blue?logo=openai&logoColor=white)](https://modelcontextprotocol.io)
[![python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org)
[![local](https://img.shields.io/badge/100%25-local-green?logo=privacy&logoColor=white)](#local-llm-ollama)
[![deepagents](https://img.shields.io/pypi/v/deepagents?label=deepagents)](https://pypi.org/project/deepagents/)
[![langgraph](https://img.shields.io/pypi/v/langgraph?label=langgraph)](https://pypi.org/project/langgraph/)
[![presidio](https://img.shields.io/pypi/v/presidio-analyzer?label=presidio)](https://pypi.org/project/presidio-analyzer/)
[![spacy](https://img.shields.io/pypi/v/spacy?label=spacy)](https://pypi.org/project/spacy/)
[![uv](https://img.shields.io/pypi/v/uv?label=uv)](https://docs.astral.sh/uv/)
[![docker](https://img.shields.io/badge/docker-ready-blue?logo=docker&logoColor=white)](Dockerfile)

MCP server (stdio) that sanitizes prompts: it strips PII (emails, phone
numbers, …) before you forward the prompt to the LLM that answers it. The
judging agent runs on your local model (`PII_MODEL`) — point it only at a
local endpoint; the raw prompt must never leave your machine. Detection is
deterministic (Presidio + spaCy); the agent (deepagents) may only veto
false positives — everything else is masked.

## How it works

1. `detect_pii` lists the candidates (id, type, offsets, excerpt) —
   deterministic detection, no LLM.
2. Every candidate is masked **by default**. The local agent (model
   `PII_MODEL`) may only VETO a candidate it judges a false positive, and
   only with a justification, via `finalize`.
3. `finalize` re-anonymizes the original prompt with typed placeholders
   (`[EMAIL_1]`, `[PHONE_NUMBER_1]`, …) and returns
   `{sanitized, report, mapping}`; `report` marks each candidate
   `masked` or `kept` (with its `justification`).
4. A deterministic sweep re-detects PII in the output: any leftover that
   is not a declared veto escalates to masking everything.

Local LLM failure → MCP error (fail-closed): an unsanitized prompt never
leaves the server. If the agent never calls `finalize` — or vetoes without
a justification — every detected candidate is masked.

## Installation

```bash
uv sync
uv run python -m spacy download en_core_web_sm
```

Optional, for French detection (`PII_LANGUAGE=fr`) — the Docker image
ships both models:

```bash
uv run python -m spacy download fr_core_news_sm
```

## Local LLM (Ollama)

Any OpenAI-compatible endpoint works; the example uses Ollama:

```bash
ollama pull llama3.1
ollama serve
```

(`ollama run llama3.1` for a quick model test.)

## Running

```bash
uv run python -m src.server
```

## Docker

```bash
docker build -t pii-remover-mcp .
```

The container is the MCP stdio server; the LLM stays on the host. Point
`OPENAI_BASE_URL` at it (llama.cpp example, port 9931):

```bash
docker run --rm -i \
  --add-host host.docker.internal:host-gateway \
  -e OPENAI_BASE_URL=http://host.docker.internal:9931/v1 \
  -e PII_MODEL=local \
  pii-remover-mcp
```

(`--add-host` is needed on Linux; Docker Desktop provides
`host.docker.internal` out of the box.)

## E2E test

`tests/test_e2e.py` runs the full pipeline against a real local LLM and is
skipped automatically when no endpoint answers. The default base URL is
`http://localhost:8080/v1` — check the port llama-server prints on startup
(9931 on this build) and override with `E2E_BASE_URL` if needed:

```bash
uv run pytest -m e2e
E2E_BASE_URL=http://localhost:9931/v1 uv run pytest -m e2e
```

The server speaks MCP over stdio: in practice, an MCP client launches it.
Example Claude Desktop configuration (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "PII-Remover-MCP": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/path/to/PII-REMOVER-MCP",
        "python",
        "-m",
        "src.server"
      ]
    }
  }
}
```

## Exposed tool

`sanitize_prompt(prompt: str)` → `{"sanitized", "report", "mapping"}`.

Real example (the agent vetoed the phone as a public support line):

```json
{
  "sanitized": "My phone is +1 415 555 0123, email [EMAIL_1]",
  "report": [
    { "id": 1, "type": "PHONE_NUMBER", "start": 12, "end": 27, "action": "kept", "justification": "public support line" },
    { "id": 2, "type": "EMAIL_ADDRESS", "start": 35, "end": 51, "action": "masked" }
  ],
  "mapping": {
    "[EMAIL_1]": "jane@example.com"
  }
}
```

`report` lists every candidate: `masked` entries were replaced, `kept`
entries survived an explicit veto (each carrying its `justification`).
`mapping` only holds masked values, mapping each placeholder back to its
original value. The `start`/`end` offsets in `report` index the original
prompt, not `sanitized`.

## Environment variables

The server reads the process environment (no automatic `.env` loading);
`.env.example` documents the 6 variables, whose defaults are also built
into the code:

| Variable              | Default                     | Role                                                     |
| --------------------- | --------------------------- | -------------------------------------------------------- |
| `OPENAI_BASE_URL`     | `http://localhost:11434/v1` | OpenAI-compatible endpoint (Ollama by default)            |
| `OPENAI_API_KEY`      | `local`                     | API key (dummy value for local endpoints)                |
| `PII_MODEL`           | `llama3.1`                  | Model used by the agent                                  |
| `SPACY_MODEL`         | `en_core_web_sm`            | English spaCy model for Presidio (see Installation)      |
| `PII_LANGUAGE`        | `en`                        | Detection language (`en` or `fr`)                        |
| `PII_SCORE_THRESHOLD` | `0.3`                       | Minimum detection score (lower = more recall)            |

## Limitations

- Detection language is configurable (`en`/`fr`), but quality depends on
  the underlying models: the French NER comes from the small
  `fr_core_news_sm`, so it produces more false positives (the agent can
  veto them, extra detections get masked). Presidio ships no
  France-specific recognizers (SIRET, INE…); French support covers the
  generic patterns — email, French phone numbers, FR IBANs, cards, IP.
- `mapping` (placeholder → original value) is only returned to the tool
  caller; it is never persisted or logged.
- Setting the `presidio-analyzer` logger to DEBUG can log raw prompt text
  (dependency behavior, not this project).
