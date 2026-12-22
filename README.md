# SeniorCare Ally

A retrieval-augmented assistant for older adults and family caregivers. It answers from a curated
set of health articles, cites them, says when it does not know, and screens for emergencies. The
chat and embedding models run locally through [Ollama](https://ollama.com).

> **Not a medical device.** SeniorCare Ally can be wrong and is not a substitute for a doctor.
> It has not been clinically reviewed. In an emergency, call your local emergency number
> (112 in India).

## What it does

- Answers come from 22 National Institute on Aging articles, with numbered citations
  linked to the source pages.
- It refuses when the best retrieved passage is not similar enough to the question.
- Messages are screened for emergencies before retrieval, by keyword patterns and then a model classifier.
- Follow-up questions are rewritten into standalone ones before searching.
- You can use it through a web UI, an HTTP API (with streaming) or the command line.
- For operations there are health and readiness checks, Prometheus metrics, structured request logs,
  API key, rate limit, request size limit, concurrency limit and a hardened container.

## How a question is handled

```mermaid
flowchart TD
    Q[Message] --> S{Emergency or crisis?<br/>patterns, then model}
    S -- yes --> E[Fixed reply with helpline numbers]
    S -- no --> R[Rewrite follow-up into a standalone question]
    R --> V[Embed with bge-m3, search SQLite index]
    V --> G{Similar enough?}
    G -- no --> N[Say it does not know]
    G -- yes --> L[gemma3 answers from the top 4 passages]
    L --> C[Drop invalid citations, flag uncited answers]
    C --> A[Answer with sources]
```

## Results

Measured on a small question set written during development, on an RTX 4050 laptop. Method,
limits and failures are in [docs/evaluation.md](docs/evaluation.md).

| Measure (test split) | Result |
| --- | --- |
| Retrieval hit@4 / MRR@10 (28 questions) | 0.96 / 0.95 |
| Answerable questions answered with a citation | 27 of 28 |
| Unanswerable questions refused | 12 of 12 |
| Answers with clear problems on manual read-through | 6 of 27 |
| Held-out urgent messages detected (before the crisis-screening fix; see evaluation) | 16 of 18 |
| Latency, median / 95th percentile | 2.5 s / 3.8 s |

## Quick start

Needs Python 3.11 or newer and Ollama. The two models take about 4.6 GB.

```bash
ollama pull gemma3:4b
ollama pull bge-m3

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .

seniorcare ingest                # build the search index
seniorcare serve                 # open http://127.0.0.1:8000
```

Command line:

```bash
seniorcare ask "What are the warning signs of a stroke?"
seniorcare chat --language hi
```

Reading replies aloud is optional (`pip install -e ".[tts]"`, then `seniorcare chat --speak`).
It uses Google's text-to-speech service, so **the reply text leaves your machine**.

### Docker

```bash
docker compose up --build
```

This starts Ollama, downloads both models and serves the app on `http://127.0.0.1:8000`. For an
NVIDIA GPU, uncomment the block in `docker-compose.yml`.

## API

| Method and path | Purpose |
| --- | --- |
| `POST /api/chat` | One reply as JSON |
| `POST /api/chat/stream` | Server-sent events: `session`, `token`, `done` |
| `DELETE /api/sessions/{id}` | Forget a conversation |
| `GET /api/languages` | Supported languages |
| `GET /health`, `GET /ready` | Liveness, and readiness of models and index |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | Interactive API documentation |

```bash
curl -s http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "How do I sleep better?", "language": "en"}'
```

The reply contains `session_id`, `status`, `text` and `sources`. Send the `session_id` back to
continue the conversation. When streaming, replace the streamed text with the `text` in `done`:
citation checks and refusals are decided after generation.

| Status | Meaning |
| --- | --- |
| `answered` | Answer with at least one valid citation |
| `uncited` | Answer without a valid citation; show a warning |
| `no_answer` | Not covered by the sources |
| `emergency`, `crisis` | Fixed safety reply |
| `error` | Model unavailable or server busy (`/api/chat` returns 503) |

## Configuration

Set `SC_*` environment variables or copy `.env.example` to `.env`. All settings are listed in
[`config.py`](src/seniorcare/config.py).

| Variable | Default | Purpose |
| --- | --- | --- |
| `SC_CHAT_MODEL` | `gemma3:4b` | Chat model |
| `SC_EMBED_MODEL` | `bge-m3` | Embedding model (run `ingest` again after changing it) |
| `SC_RETRIEVAL_MODE` | `dense` | `dense`, `bm25` or `hybrid` |
| `SC_MIN_RELEVANCE` | `0.59` | Similarity needed before answering |
| `SC_MODEL_TRIAGE` | `true` | Model stage of emergency screening |
| `SC_API_KEY` | unset | Require this value in `X-API-Key` |
| `SC_RATE_LIMIT_PER_MINUTE` | `30` | Per client address |

Set an API key and put TLS in front before exposing the service. The bundled web UI is meant for
local use.

## Languages

English, Hindi, Marathi, Tamil, Telugu, Bengali, Gujarati, Kannada, Malayalam, Punjabi, French,
German and Russian can be selected. **Only English, Hindi and Marathi were evaluated**, and the
fixed non-English messages have not been reviewed by native speakers.

## Limitations

- Answers can be wrong, incomplete or off topic even when they carry citations.
- Emergency screening misses some messages. Keyword patterns cover only English, Hindi, Marathi
  and some romanised Hindi; everything else depends on the model stage, and so on the model being
  available.
- An emergency found only by the model stage waits for a free generation slot when the server is
  busy. Keyword matches are answered immediately.
- The source articles are written for readers in the United States. `911` is replaced with `112`,
  but other advice, such as services and units, is unchanged.
- Conversations and rate limits are held in memory, so run a single server process.

## Development

```bash
pip install -e ".[dev]"
ruff format --check . && ruff check . && mypy && pytest
```

Tests use a fake model and need no Ollama, network or GPU.

```
src/seniorcare/   pipeline, index, safety, API, CLI and web UI
corpus/           source articles as Markdown, with origin and retrieval date
scripts/          corpus converter and evaluation set builder
eval/             questions, safety messages, runners and results
tests/            unit and API tests
```

To add a document, put a Markdown file with `title` and `source_url` front matter in `corpus/`,
run `seniorcare ingest`, and re-run the evaluation.

## Licence and sources

Code is released under the [MIT licence](LICENSE). The articles in `corpus/` come from the
[National Institute on Aging](https://www.nia.nih.gov) (NIH); each file records its source URL.
Their inclusion does not imply endorsement. Models are downloaded separately and carry their own
terms, including the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
