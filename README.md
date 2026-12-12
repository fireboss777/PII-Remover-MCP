# pii-remover

MCP server (stdio) that strips PII (emails, phone numbers, …) from a prompt
before it is sent to a local LLM. Detection is deterministic (Presidio +
spaCy); a local agent (deepagents) decides which candidates to mask.

## How it works

1. `detect_pii` lists the candidates (id, type, offsets, excerpt) —
   deterministic detection, no LLM.
2. The local agent (model `PII_MODEL`) judges which candidates are real PII
   and calls `finalize`.
3. `finalize` re-anonymizes the original prompt with typed placeholders
   (`[EMAIL_1]`, `[PHONE_NUMBER_1]`, …) and returns
   `{sanitized, report, mapping}`.

Local LLM failure → MCP error (fail-closed): an unsanitized prompt never
leaves the server. If the agent never calls `finalize`, every detected
candidate is masked.

## Installation

```bash
uv sync
uv run python -m spacy download en_core_web_sm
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
docker build -t pii-remover .
```

The container is the MCP stdio server; the LLM stays on the host. Point
`OPENAI_BASE_URL` at it (llama.cpp example, port 9931):

```bash
docker run --rm -i \
  --add-host host.docker.internal:host-gateway \
  -e OPENAI_BASE_URL=http://host.docker.internal:9931/v1 \
  -e PII_MODEL=local \
  pii-remover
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
    "pii-remover": {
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

Real example (anonymizer output, all candidates masked):

```json
{
  "sanitized": "My phone is [PHONE_NUMBER_1], email [EMAIL_1]",
  "report": [
    { "id": 1, "type": "PHONE_NUMBER", "start": 12, "end": 27, "action": "masked" },
    { "id": 2, "type": "EMAIL_ADDRESS", "start": 35, "end": 51, "action": "masked" }
  ],
  "mapping": {
    "[PHONE_NUMBER_1]": "+1 415 555 0123",
    "[EMAIL_1]": "jane@example.com"
  }
}
```

The agent may mask a subset of the candidates: `report` only lists what was
actually masked (`action: "masked"`), and `mapping` maps each placeholder
back to its original value. The `start`/`end` offsets in `report` index the
original prompt, not `sanitized`.

## Environment variables

The server reads the process environment (no automatic `.env` loading);
`.env.example` documents the 4 variables, whose defaults are also built into
the code:

| Variable          | Default                     | Role                                                     |
| ----------------- | --------------------------- | -------------------------------------------------------- |
| `OPENAI_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible endpoint (Ollama by default)            |
| `OPENAI_API_KEY`  | `local`                     | API key (dummy value for local endpoints)                |
| `PII_MODEL`       | `llama3.1`                  | Model used by the agent                                  |
| `SPACY_MODEL`     | `en_core_web_sm`            | spaCy model for Presidio (download it, see Installation) |

## Limitations

- Detection is tuned for English (Presidio/spaCy, language fixed to `en`):
  quality drops on other languages and depends on the models used.
- `mapping` (placeholder → original value) is only returned to the tool
  caller; it is never persisted or logged.
- Setting the `presidio-analyzer` logger to DEBUG can log raw prompt text
  (dependency behavior, not this project).
