<div align="center">

# rag-graphrag-lab

**Production-grade Retrieval-Augmented Generation and GraphRAG, in one tested Python package.**

The `raglab` package: companion code for the book *Cracking RAG and GraphRAG System Design 2027* by AI Engineering Insider.

[![CI](https://github.com/aiengineeringinsider/rag-graphrag-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/aiengineeringinsider/rag-graphrag-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB)
![Typed](https://img.shields.io/badge/mypy-strict-2A6DB2)
![Lint](https://img.shields.io/badge/lint-ruff-D7FF64)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

`raglab` is the complete system the book builds, chapter by chapter, organised as a
real codebase rather than a pile of notebooks. It covers the whole lifecycle of a RAG
product: ingestion, cleaning, chunking, embeddings, vector and lexical indexes, query
understanding, hybrid retrieval, reranking, context engineering, grounded generation,
structured output, conversational and agentic RAG, evaluation, testing, security,
observability, deployment, and GraphRAG at scale.

Every code listing in the book is cut from this repository, and a parity check fails
the build if the two ever drift apart. What you read is what runs.

## Contents

- [Why this repository exists](#why-this-repository-exists)
- [Highlights](#highlights)
- [Quick start (offline, two minutes)](#quick-start-offline-two-minutes)
- [Configuration](#configuration)
- [Choosing a model provider](#choosing-a-model-provider)
- [Architecture](#architecture)
- [How a question is answered](#how-a-question-is-answered)
- [Package map](#package-map)
- [Book chapter to code map](#book-chapter-to-code-map)
- [Command line reference](#command-line-reference)
- [HTTP API reference](#http-api-reference)
- [Running the full stack](#running-the-full-stack)
- [Data model and security](#data-model-and-security)
- [GraphRAG](#graphrag)
- [Evaluation and quality gates](#evaluation-and-quality-gates)
- [Testing](#testing)
- [Deployment](#deployment)
- [Observability](#observability)
- [Book parity](#book-parity)
- [Extending raglab](#extending-raglab)
- [Engineering standards](#engineering-standards)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## Why this repository exists

Most RAG tutorials stop at "embed, retrieve, prompt". Production systems fail in the
places those tutorials skip: stale documents, chunk boundaries that split the answer,
retrieval that looks right but ranks the wrong passage first, models that answer
confidently without evidence, tenants that can see each other's data, and costs that
nobody measured. `raglab` shows how each of those failures is engineered away, with
code small enough to read and strict enough to ship.

| You are | Use raglab to |
| --- | --- |
| Preparing for RAG or GraphRAG system design interviews | Run every design decision you will be asked to defend, and read the tests as worked answers |
| An engineer building a RAG product | Lift modules (hybrid retrieval, citation validation, tenant-scoped pgvector, eval gates) into your own service |
| A team lead or architect | Use the layout, CI gates, and security model as a reference architecture |

## Highlights

- **Provider-agnostic.** One configuration drives any OpenAI-compatible endpoint
  (OpenAI, vLLM, LM Studio, a self-hosted gateway), Anthropic, or a local
  sentence-transformers model. No vendor SDKs: every provider speaks HTTP through
  `httpx`, with timeouts, retries, and error mapping in one place.
- **Runs offline.** Deterministic fake chat models and hash embeddings let the tests,
  the CLI, and the Streamlit playground run with no API key, no GPU, and no Docker.
- **Answers that refuse to guess.** The generation pipeline enforces three gates in
  code: a retrieval score floor, an explicit abstention token, and sentence-level
  citation validation with one regeneration before it gives up.
- **Multi-tenant by construction.** Access scope comes only from verified JWT claims,
  and PostgreSQL row-level security enforces tenant and ACL filters a second time in
  the database.
- **Measured, not assumed.** A golden set and a retrieval regression gate run in CI on
  every pull request. The evaluation package adds ranking metrics, claim-level
  faithfulness, LLM judges with agreement statistics, and pairwise comparison.
- **GraphRAG from first principles.** Extraction with gleaning, entity resolution,
  Louvain and Leiden written from scratch, hierarchical community reports, and local,
  global, dynamic, and DRIFT search.
- **Production shape.** A FastAPI service with health and readiness probes, a
  multi-stage non-root Docker image, Kubernetes manifests with autoscaling and a
  disruption budget, Terraform, Prometheus alerts, a circuit breaker, and a
  degradation ladder.
- **Strictly typed and linted.** `mypy --strict` and a broad `ruff` rule set are clean
  across about 190 modules, and 219 tests run in a few seconds.

## Quick start (offline, two minutes)

Requirements: Python 3.11 or newer. Nothing else.

```bash
git clone https://github.com/aiengineeringinsider/rag-graphrag-lab.git
cd rag-graphrag-lab

python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,demo]"
```

Ask a question over the bundled sample corpus (four policy documents from the book's
fictional insurer, Halden Mutual):

```bash
raglab ask "How long do I have to report water damage?" --corpus evals/corpus
```

```text
Water damage claims must be reported within 60 days of discovery [1].
  [1] water-damage-policy:2  score=0.298
```

Ask something the corpus cannot answer, and watch it abstain instead of inventing:

```bash
raglab ask "Does the policy cover earthquakes in Portugal?" --corpus evals/corpus
# I could not find supporting information in the documents for that question.
```

Score retrieval against the golden set, exactly as CI does:

```bash
raglab eval evals/golden.jsonl --corpus evals/corpus --min-recall 0.8 --min-mrr 0.6
```

Open the interactive playground (Ask, Chunking, and Retrieval tabs, with an optional
reranker), and run the full quality suite:

```bash
streamlit run apps/playground.py
make check            # ruff, mypy --strict, unit tests, book parity
```

> With no `.env` file, raglab uses the offline `fake` chat model and `hash`
> embeddings. They are for learning and testing only, and they are refused when
> `RAGLAB_ENV=prod`.

## Configuration

All configuration is read from the environment once at startup (twelve-factor) by
`raglab.core.config.Settings`. Variables start with `RAGLAB_`, and nested groups use a
double underscore: `RAGLAB_LLM__PROVIDER`, `RAGLAB_DB__URL`. A `.env` file in the
working directory is read automatically. Secrets are `SecretStr`, so they never appear
in logs or reprs. Invalid configuration fails fast with a readable
`ConfigurationError`.

```bash
cp .env.example .env
```

### Top level

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAGLAB_ENV` | `dev` | `dev`, `test`, `staging`, or `prod`. `prod` refuses fake providers; outside `dev`, logs are JSON. |
| `RAGLAB_TOP_K` | `6` | Passages retrieved per question (1 to 50). |
| `RAGLAB_MIN_SCORE` | unset | Retrieval score floor below which the service abstains. Unset means 0.35, or 0.25 for the hash embedder. Calibrate it on your golden set. |
| `RAGLAB_REQUEST_TIMEOUT_S` | `20` | End-to-end request budget in seconds. |
| `RAGLAB_INDEX_VERSION` | `v1` | Which index version queries read, so `v2` can be built beside `v1` and switched atomically. |
| `RAGLAB_REDIS_URL` | `redis://localhost:6379/0` | Cache backend. |

### Chat model (`RAGLAB_LLM__*`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `PROVIDER` | `fake` | `openai`, `openai_compatible`, `anthropic`, or `fake`. |
| `MODEL` | `fake-chat` | Model name sent to the provider. |
| `BASE_URL` | none | Required for `openai_compatible`. |
| `API_KEY` | none | Required for `openai` and `anthropic`. |
| `TIMEOUT_S` | `30` | Per-call timeout in seconds. |
| `MAX_RETRIES` | `2` | Retries on retryable errors (429, 5xx, timeouts), with backoff. |
| `FALLBACK_MODEL` | none | Model to try when the primary fails. |

### Embeddings (`RAGLAB_EMBEDDING__*`)

| Variable | Default | Meaning |
| --- | --- | --- |
| `PROVIDER` | `hash` | `openai`, `openai_compatible`, `sentence_transformers`, or `hash`. |
| `MODEL` | `hash-384` | Embedding model name. |
| `BASE_URL` / `API_KEY` | none | As for the chat model. |
| `DIMENSION` | `384` | Vector size. Must match the index; the shipped schema uses `vector(1024)`. A model that returns another size raises a `ConfigurationError` on the first call. |
| `BATCH_SIZE` | `64` | Texts per embedding request. |
| `QUERY_PREFIX` / `DOCUMENT_PREFIX` | empty | Instruction prefixes for asymmetric models, for example `search_query: ` and `search_document: `. |

### Stores and auth

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAGLAB_DB__URL` | `postgresql://raglab:raglab@localhost:5432/raglab` | PostgreSQL with pgvector. |
| `RAGLAB_DB__POOL_MIN` / `POOL_MAX` | `1` / `10` | Connection pool bounds. |
| `RAGLAB_GRAPH__URI` / `USER` / `PASSWORD` | `bolt://localhost:7687` / `neo4j` / `neo4jpass` | Neo4j, for the graph modules. |
| `RAGLAB_AUTH__ISSUER` / `AUDIENCE` | `https://auth.example.com/` / `raglab-api` | Expected JWT `iss` and `aud`. |
| `RAGLAB_AUTH__JWKS_URL` | none | RS256 key set. Use this in production. |
| `RAGLAB_AUTH__HS256_SECRET` | none | Shared secret, for local development only. |

## Choosing a model provider

Chat and embedding providers are configured independently, so you can mix them.

**OpenAI**

```dotenv
RAGLAB_LLM__PROVIDER=openai
RAGLAB_LLM__MODEL=gpt-4.1-mini
RAGLAB_LLM__API_KEY=sk-...
RAGLAB_EMBEDDING__PROVIDER=openai
RAGLAB_EMBEDDING__MODEL=text-embedding-3-large
RAGLAB_EMBEDDING__DIMENSION=1024          # sent as `dimensions`, matches the schema
RAGLAB_EMBEDDING__API_KEY=sk-...
```

**Anthropic for generation, any embedder for retrieval**

```dotenv
RAGLAB_LLM__PROVIDER=anthropic
RAGLAB_LLM__MODEL=claude-sonnet-5-5
RAGLAB_LLM__API_KEY=sk-ant-...
```

Anthropic has no embeddings endpoint, so pair it with an OpenAI-compatible or local
embedder.

**Self-hosted, OpenAI-compatible** (vLLM, LM Studio, a gateway, or Ollama's `/v1` endpoint)

```dotenv
RAGLAB_LLM__PROVIDER=openai_compatible
RAGLAB_LLM__BASE_URL=http://localhost:8001/v1
RAGLAB_LLM__MODEL=Qwen/Qwen2.5-7B-Instruct
RAGLAB_EMBEDDING__PROVIDER=openai_compatible
RAGLAB_EMBEDDING__BASE_URL=http://localhost:8002/v1
RAGLAB_EMBEDDING__MODEL=BAAI/bge-m3
RAGLAB_EMBEDDING__DIMENSION=1024
```

**Local embeddings in-process** (`pip install -e ".[local]"`)

```dotenv
RAGLAB_EMBEDDING__PROVIDER=sentence_transformers
RAGLAB_EMBEDDING__MODEL=BAAI/bge-large-en-v1.5
RAGLAB_EMBEDDING__DIMENSION=1024
RAGLAB_EMBEDDING__QUERY_PREFIX=Represent this sentence for searching relevant passages:
```

After switching embedders, re-ingest into a new `RAGLAB_INDEX_VERSION` and recalibrate
`RAGLAB_MIN_SCORE`: cosine scores are not comparable across models.

## Architecture

The package is layered so that dependencies only point downwards. Domain modules
depend on protocols, never on concrete providers. Only the composition roots
(`raglab.api.main`, `raglab.cli`, `apps/playground.py`) name concrete classes.

```mermaid
flowchart TB
    subgraph Entry["Entry points"]
        CLI["raglab CLI"]
        API["FastAPI service"]
        UI["Streamlit playground"]
    end
    subgraph Domain["Domain packages"]
        ING["ingestion / cleaning / chunking"]
        RET["query / retrieval / rerank / advanced"]
        GEN["context / generation / structured"]
        CONV["conversation (LangGraph agent)"]
        GR["graph / graphrag"]
        QA["evaluation / testing"]
        SEC["security / observability / ops"]
    end
    subgraph Adapters["Adapters"]
        PROV["providers: OpenAI-compatible, Anthropic, local, fakes"]
        STORE["stores: in-memory, pgvector"]
    end
    CORE["core: types, protocols, settings, errors, retry, tokens"]
    Entry --> Domain
    Entry --> Adapters
    Domain --> CORE
    Adapters --> CORE
```

The protocols in `raglab.core.protocols` are the seams everything plugs into:

| Protocol | Contract | Implementations |
| --- | --- | --- |
| `ChatModel` | `complete(messages, ...)` and `stream(...)`, returning a `Completion` | `OpenAICompatibleChat`, `AnthropicChat`, `FakeChatModel` |
| `Embedder` | `name`, `dimension`, `embed_documents`, `embed_query` | `OpenAICompatibleEmbedder`, `SentenceTransformerEmbedder`, `HashEmbedder` |
| `VectorStore` | `upsert`, `search`, `delete_document` | `InMemoryVectorStore`, `PgVectorStore` |
| `Retriever` | `retrieve(query, k, filters)`, returning `Hit`s | `DenseRetriever`, `HybridRetriever`, graph and advanced retrievers |
| `CrossScorer` | `score(query, passages)` | `CrossEncoderScorer`, LLM and overlap scorers |
| `PromptFn` | `Callable[[str], str]` | any chat model via `prompt_fn(llm)`, or a plain lambda in tests |

### Indexing path

```mermaid
flowchart LR
    SRC["Files, web, APIs"] --> LOAD["ingestion.loaders"]
    LOAD --> CLEAN["cleaning: normalise, dedup, PII, quality gate"]
    CLEAN --> CHUNK["chunking: structure-aware, token-bounded"]
    CHUNK --> META["metadata: tenant_id, acl_groups, section_path, content_hash"]
    META --> EMB["Embedder"]
    EMB --> PG[("pgvector + tsvector")]
    META -. optional .-> KG["graphrag: extract, resolve, Leiden, reports"]
```

`raglab ingest` runs this path end to end through
`raglab.ingestion.indexer.index_paths`. Chunk ids are stable (`{document}:{position}`),
and each chunk carries its tenant, ACL groups, heading breadcrumb, source, and content
hash. Re-ingesting unchanged content is cheap, and deletes are exact.

## How a question is answered

`raglab.generation.pipeline.RAGPipeline` is the heart of the online path. Every
transport (HTTP, CLI, playground, tests) calls the same `RAGService.answer`.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant S as RAGService
    participant P as RAGPipeline
    participant R as Retriever
    participant M as ChatModel
    C->>S: question + verified principal
    S->>P: query(question, filters = tenant + groups from the token)
    P->>M: condense a follow-up into a standalone question
    P->>R: retrieve(top_k, filters)
    R-->>P: scored hits
    alt Gate 1: no hit above the score floor
        P-->>S: abstain (no_evidence), the model is never called
    else evidence found
        P->>M: numbered context blocks + citation rules
        M-->>P: draft answer
        Note over P: Gate 2: explicit abstention token<br/>Gate 3: every sentence must cite a real block
        P->>M: regenerate once if citations fail
        P-->>S: answer + sources, or abstain (citation_check_failed)
    end
    S-->>C: text, citations, abstained, request_id, latency_ms
```

Three rules make this safe to ship:

1. **Refusal is enforced in code.** Models of every size answer when they should not,
   so gate 1 never asks them.
2. **Citations are checked, not trusted.** `generation.validate` splits the answer into
   sentences and rejects any sentence without a valid block reference.
3. **Scope comes from identity.** Filters are built from the verified principal, never
   from the request body.

## Package map

| Package | What it contains | Chapter |
| --- | --- | --- |
| `core` | Types (`Chunk`, `Hit`, `Message`), protocols, settings, errors, retry, token counting, optional-dependency loader | all |
| `providers` | OpenAI-compatible and Anthropic chat, OpenAI-compatible and sentence-transformers embedders, fakes, factory | 1, 5, 13 |
| `ingestion` | Loaders (PDF, DOCX, PPTX, XLSX, Markdown, HTML), element extraction, tables, connectors, incremental sync, indexer | 2 |
| `cleaning` | Normalisation, boilerplate removal, MinHash near-duplicate detection, language detection, PII, quality gates, metadata schema, versioning | 3 |
| `chunking` | Fixed, token, recursive, sentence, structure-aware, semantic, hierarchical, late, contextual, code-aware | 4 |
| `embeddings` | Similarity measures, embedding specs, benchmarking, query-document alignment, versioned cache | 5 |
| `stores` | In-memory store for tests and demos; pgvector store with tenant and ACL scoping | 6 |
| `index` | ANN recall evaluation, Qdrant operations, BM25 from scratch, SPLADE, indexing pipelines | 6, 7 |
| `query` | Preprocessing, intent routing, rewriting, expansion, decomposition, HyDE, condensation, multi-hop | 8 |
| `retrieval` | Dense and hybrid retrievers, score normalisation, RRF and weighted RRF | 9 |
| `rerank` | Cross-encoder, ColBERT late interaction, LLM reranking, MMR, deduplication, compression, top-N selection | 10 |
| `advanced` | Parent-document, small-to-big, multi-vector, self-query, RAPTOR, CRAG, adaptive and agentic retrieval, multimodal | 11 |
| `graph` | Compact knowledge-graph RAG over Neo4j: builder, store, local and global search, fusion | 11 |
| `context` | Context builder, ordering, token budgets, citation formatting, prompt templates, injection isolation | 12 |
| `generation` | Basic and production pipelines, validation, fallbacks, routing, streaming, response cache | 1, 13 |
| `structured` | Pydantic schemas, strict JSON schema, lenient parsing, repair, tool calls, partial-JSON streaming | 14 |
| `conversation` | Memory, summarisation, follow-up resolution, sessions, planning, the bounded LangGraph agent, privacy | 15 |
| `evaluation` | Golden datasets, ranking and context metrics, judges, agreement, claim-level faithfulness, the runner | 16 |
| `testing` | Regression comparators, adversarial generators, A/B statistics, benchmarks, framework adapters, CI gate, feedback | 17 |
| `security` | JWT auth, RBAC, ABAC, tenancy, permission-aware retrieval, PII, envelope encryption, injection and poisoning checks, deletion, audit, retention | 18 |
| `observability` | Tracing, latency and cost metrics, failure monitors, caching layers, batching, async, pooling, optimisation planner | 19 |
| `api` | Transport-free `RAGService`, FastAPI app, production wiring | 20 |
| `ops` | Redis cache, Kafka events, Celery tasks, autoscaling, HA, DR, backups, canary release, circuit breaker, degradation ladder | 20 |
| `graphrag` | Extraction, resolution, graph build, Louvain and Leiden, hierarchy, reports, cost model, incremental updates, local, global, and DRIFT search, routing, evaluation | 21, 22 |

## Book chapter to code map

| Ch | Title | Main modules | Tests |
| --- | --- | --- | --- |
| 1 | RAG Fundamentals and Architecture | `generation/basic.py`, `generation/pipeline.py` | `test_pipeline.py` |
| 2 | Data Sources, Ingestion and Document Parsing | `ingestion/` | `test_ch02.py` |
| 3 | Data Cleaning, Normalization and Metadata Engineering | `cleaning/` | `test_ch03.py` |
| 4 | Document Chunking Strategies | `chunking/` | `test_ch04.py` |
| 5 | Embedding Models and Vectorization | `embeddings/`, `providers/` | `test_ch05.py` |
| 6 | Vector Databases and Indexing | `stores/`, `index/ann_eval.py`, `deploy/sql/001_schema.sql` | `test_ch06.py` |
| 7 | Sparse Retrieval, BM25 and Indexing Pipelines | `index/bm25.py`, `index/pipeline.py`, `deploy/sql/002_lexical.sql` | `test_ch07.py` |
| 8 | Query Understanding and Transformation | `query/` | `test_ch08.py` |
| 9 | Dense, Sparse and Hybrid Retrieval | `retrieval/` | `test_ch09.py` |
| 10 | Reranking and Context Selection | `rerank/` | `test_ch10.py` |
| 11 | Advanced Retrieval Techniques | `advanced/`, `graph/` | `test_ch11.py` |
| 12 | Context Engineering and Prompt Construction | `context/` | `test_ch12.py` |
| 13 | LLM Generation and Grounded Responses | `generation/` | `test_ch13.py` |
| 14 | Structured Output and Schema Validation | `structured/` | `test_ch14.py` |
| 15 | Conversational and Agentic RAG | `conversation/` | `test_ch15.py`, `test_production_modules.py` |
| 16 | RAG Evaluation and Performance Metrics | `evaluation/` | `test_ch16.py` |
| 17 | RAG Testing and Evaluation Frameworks | `testing/`, `evals/` | `test_ch17.py`, `test_book_examples.py` |
| 18 | RAG Security and Governance | `security/`, `deploy/sql/003_acl_policy.sql` | `test_ch18.py` |
| 19 | RAG Observability and Performance Optimization | `observability/`, `deploy/sql/tuning.sql` | `test_ch19.py` |
| 20 | RAG Deployment and Infrastructure | `api/`, `ops/`, `Dockerfile`, `deploy/` | `test_ch20.py` |
| 21 | GraphRAG Indexing: From Text to Communities | `graphrag/` (indexing half) | `test_ch21.py` |
| 22 | GraphRAG Retrieval, Evaluation, and Operations | `graphrag/` (retrieval half) | `test_ch22.py` |

## Command line reference

The `raglab` command is installed with the package (`raglab.cli:main`). Every
subcommand accepts `--tenant` (default `default`) and `--groups` (default `everyone`),
which set the access scope used for indexing and retrieval.

| Command | What it does |
| --- | --- |
| `raglab ingest PATH [PATH ...]` | Discover files, chunk, embed, and upsert into pgvector under the configured index version. |
| `raglab ask QUESTION [--corpus DIR]` | Answer one question with citations. With `--corpus`, index that folder in memory instead of using the database. |
| `raglab eval GOLDEN.jsonl [--corpus DIR] [--min-recall R] [--min-mrr M]` | Score retrieval on a golden set, print recall@k and MRR as JSON, and exit 1 if a threshold is missed. |
| `raglab serve [--host 127.0.0.1] [--port 8000]` | Run the FastAPI service with uvicorn (needs the `api` extra). |

```bash
raglab ingest ./policies ./handbooks --tenant acme --groups claims underwriting
raglab ask "What is the adjuster payment limit?" --tenant acme --groups claims
```

## HTTP API reference

Start the service with `raglab serve` or `make serve`. Interactive OpenAPI docs are at
`http://localhost:8000/docs`.

| Method and path | Auth | Purpose |
| --- | --- | --- |
| `GET /healthz` | none | Liveness: the process is up. |
| `GET /readyz` | none | Readiness: every dependency check (the database) passes, otherwise 503 with details. |
| `POST /v1/query` | Bearer JWT | Answer a question and return JSON. |
| `POST /v1/query/stream` | Bearer JWT | The same, as server-sent events. The answer is validated before the first byte is streamed. |

Request body:

```json
{
  "question": "How long do I have to report water damage?",
  "history": [{"role": "user", "content": "I had a leak last week."}]
}
```

`question` is 1 to 2,000 characters, and `history` holds at most 8 turns.

Response:

```json
{
  "text": "Water damage claims must be reported within 60 days of discovery [1].",
  "citations": ["water-damage-policy:2"],
  "abstained": false,
  "request_id": "5f0c3b0d2a1e4f6c9b7a8d1e2f3a4b5c",
  "latency_ms": 412.7
}
```

Tokens must carry `sub`, `tid` (the tenant), and `exp`, plus the configured `iss` and
`aud`. `groups`, `roles`, and selected attributes are optional. A missing or invalid
token returns 401. For local development, mint a token with the HS256 secret from
`.env`:

```bash
TOKEN=$(python - <<'PY'
import time, jwt
print(jwt.encode({"sub": "ana", "tid": "default", "groups": ["everyone"],
                  "iss": "https://auth.example.com/", "aud": "raglab-api",
                  "exp": int(time.time()) + 3600},
                 "change-me-in-dev-only", algorithm="HS256"))
PY
)
curl -s localhost:8000/v1/query -H "Authorization: Bearer $TOKEN" \
     -H 'Content-Type: application/json' \
     -d '{"question": "How long do I have to report water damage?"}'
```

Every response carries an `X-Request-ID` header. Send your own to correlate with an
upstream trace; otherwise one is generated.

## Running the full stack

`docker-compose.yml` brings up the services the production path needs:

| Service | Image | Port | Notes |
| --- | --- | --- | --- |
| `postgres` | `pgvector/pgvector:pg17` | 5432 | Runs `deploy/sql/001` to `003` on first start |
| `redis` | `redis:7-alpine` | 6379 | Response and embedding cache |
| `neo4j` | `neo4j:5` | 7474, 7687 | Only with `--profile graph` |
| `api` | built from `Dockerfile` | 8000 | Reads `.env` and waits for Postgres to be healthy |

```bash
cp .env.example .env                        # set a real chat and embedding provider
docker compose up -d postgres redis         # or: make up
pip install -e ".[dev,postgres]"
raglab ingest evals/corpus
raglab ask "How long do I have to report water damage?"
docker compose up -d --build api            # the containerised service
docker compose --profile graph up -d neo4j  # optional, for the graph modules
```

The model provider is whatever `.env` says: a hosted API, or any OpenAI-compatible
server you already run. No model server is bundled.

## Data model and security

`deploy/sql/001_schema.sql` creates two tables:

- `documents`: one row per source document, with tenant, source URI, content hash for
  idempotent re-ingestion, ACL groups, and soft-delete timestamp.
- `chunks`: text, ordinal, `section_path`, `metadata jsonb`, `acl_groups text[]`,
  `embedding vector(1024)`, `embed_model` (guards against embedding version skew),
  `index_version`, and `is_active`.

Indexes: HNSW on the embedding, a partial index on the active scope, and GIN on ACL
groups and metadata. `002_lexical.sql` adds a generated `tsvector` column with GIN and
trigram indexes for lexical and hybrid search.

Access control is enforced twice:

1. **In the application.** `RAGService` builds the retrieval filter from the verified
   principal (`tid` and `groups` claims). Request bodies cannot widen it.
2. **In the database.** `003_acl_policy.sql` enables row-level security with a
   `FOR SELECT` policy that requires `tenant_id = current_setting('app.tenant_id')` and
   an overlap between `acl_groups` and `app.user_groups`. `PgVectorStore.search` sets
   both settings inside the query transaction.

Row-level security does not apply to a table's owner. Run the API as a separate,
read-only, non-owner role in every shared environment; the comments in
`003_acl_policy.sql` show the `CREATE ROLE` and `GRANT` statements.

The `security` package adds RBAC and ABAC policies, PII detection and
pseudonymisation, envelope encryption, prompt-injection and exfiltration filters,
retrieval-poisoning and malicious-file checks, deletion fan-out across stores and
caches, a hash-chained audit log, and retention rules.

## GraphRAG

`raglab.graphrag` implements the GraphRAG pipeline (Edge et al., 2024) in plain Python,
so every step can be read and tested with no third-party graph dependencies.

| Stage | Module | Key functions |
| --- | --- | --- |
| Extraction with gleaning | `extraction.py` | `parse_extraction`, `extract_with_gleaning`, `merge_extractions` |
| Entity resolution | `resolution.py` | `normalize_name`, `resolve_entities` (blocking, accept threshold, review band), `apply_resolution` |
| Graph construction | `graph_build.py` | `build_graph`, `summarize_descriptions`, `largest_connected_component` |
| Community detection | `communities.py` | `modularity`, `louvain`, `leiden`, `hierarchical_leiden`, `is_connected` |
| Community reports | `reports.py` | `community_context` (child-report substitution), `generate_reports`, `report_source_chunks` |
| Cost model | `cost.py` | `PilotStats`, `estimate_index_cost` |
| Incremental updates | `incremental.py` | `diff_chunks`, `remove_chunk_provenance`, `plan_report_refresh` |
| Local search | `local.py` | `link_entities`, `local_search_context` (one budget, four sources), `local_search` |
| Global and dynamic search | `global_search.py` | `map_reduce_global`, `dynamic_select`, `filter_reports_for_user` |
| DRIFT search | `drift.py` | `drift_search` |
| Routing and fusion | `hybrid.py` | `heuristic_route`, `hybrid_graph_vector`, `guard_generated_cypher` |
| Evaluation | `evaluation.py` | `judge_pair` (order-swapped), `win_rate`, `binomial_two_sided_p` |

A minimal end-to-end run with any `PromptFn` called `llm` and a `chunks` mapping from
chunk id to text:

```python
from raglab.graphrag.communities import hierarchical_leiden
from raglab.graphrag.extraction import extract_with_gleaning, merge_extractions
from raglab.graphrag.global_search import map_reduce_global
from raglab.graphrag.graph_build import build_graph
from raglab.graphrag.reports import generate_reports
from raglab.graphrag.resolution import apply_resolution, resolve_entities

results = [extract_with_gleaning(text, cid, llm)[:2] for cid, text in chunks.items()]
entities, relations = merge_extractions(results)
mapping = resolve_entities(entities).mapping
graph = build_graph(*apply_resolution(entities, relations, mapping))
communities = hierarchical_leiden(graph.adjacency(), max_cluster_size=10)
reports = generate_reports(communities, graph, llm)
answer = map_reduce_global("What are the main complaint themes?", list(reports.values()), llm)
print(answer.answer)
```

The tests check behaviour that matters in interviews: Leiden communities are always
connected, the resolution limit merges a ring of cliques until the resolution
parameter rises, reports cite their source chunks, and a reader only sees a report
when they may read every chunk behind it. For graphs beyond a few hundred thousand
edges, swap the clustering step for graspologic, igraph with leidenalg, or Neo4j Graph
Data Science.

## Evaluation and quality gates

`evals/golden.jsonl` holds one case per line:

```json
{"id": "g01", "question": "How long do I have to report water damage?",
 "reference_answer": "Within 60 days of discovery.",
 "relevant": ["water-damage-policy#Claim deadline"], "query_class": "factual"}
```

`relevant` names the documents and sections that must be retrieved. `query_class` lets
the runner report metrics per segment, so a regression in one kind of question is not
hidden by an average. The set includes an unanswerable case to keep abstention honest.

| Gate | Where | Fails when |
| --- | --- | --- |
| Lint, format, types | CI `test` job | any `ruff` or `mypy --strict` finding |
| Unit and contract tests | CI `test` job | any failure |
| Retrieval regression | CI `rag-regression` job | recall@k below 0.8 or MRR below 0.6 on the golden set |
| Book parity | `make parity` | any listing in the book differs from its region in `src/` |

The `evaluation` package goes further: precision, recall, hit rate, MRR, MAP, and NDCG;
context precision and recall; claim-level faithfulness, where a failed judge returns
`None` instead of a fake score; pairwise judging; and Cohen's kappa for calibrating
judges against human labels. `evals/promptfooconfig.yaml` shows the same checks in
promptfoo.

## Testing

```text
tests/
  conftest.py      shared fixtures: sample corpus, hash embedder, in-memory store
  unit/            test_chNN.py for each chapter, plus pipeline, production modules,
                   book examples, and book snippets
  contract/        provider adapters against httpx.MockTransport: requests, streaming,
                   error mapping, retries, Anthropic system prompts, embedding batching
  integration/     pgvector against a live database (marked `integration`)
```

```bash
make test                                  # everything except integration, a few seconds
pytest tests/unit/test_ch09.py -q          # one chapter
pytest -k leiden -q                        # one topic
RAGLAB_TEST_DB_URL=postgresql://raglab:raglab@localhost:5432/raglab make test-integration
```

219 tests pass. 4 are skipped when optional libraries (faiss, sentence-transformers) or
a database are absent. Tests never touch the network: models are fakes, HTTP is
mocked, and clocks are injected.

## Deployment

| Artifact | Path | Highlights |
| --- | --- | --- |
| Container image | `Dockerfile` | Multi-stage build on `python:3.12-slim`, non-root user, `HEALTHCHECK`, uvicorn with the app factory |
| Kubernetes | `deploy/k8s/raglab.yaml` | Deployment with readiness and liveness probes, Service, HorizontalPodAutoscaler, PodDisruptionBudget |
| Infrastructure as code | `deploy/terraform/main.tf` | Versioned S3 document bucket, RDS PostgreSQL, ElastiCache Redis |
| Azure and Google Cloud | `deploy/cloud/azure.sh`, `deploy/cloud/gcp.sh` | Azure Container Apps and Cloud Run, driven by the same environment variables |
| Database | `deploy/sql/` | Schema, lexical index, row-level security policy, tuning |
| Alerts | `deploy/monitoring/alerts.yaml` | p95 latency, empty-retrieval rate, LLM error rate, cost-per-request regression |
| CI/CD | `.github/workflows/ci.yml` | test, rag-regression, build, deploy-staging, deploy-production (protected environment, canary) |

Operational building blocks live in `raglab.ops`. A `CircuitBreaker` with an injected
clock trips on failures or slow calls and probes before closing again. A degradation
ladder sheds cost under pressure in a measured order: lower HNSW `ef_search`, disable
reranking, shrink the context, then skip condensation, each rung documented with its
quality cost. There is also an autoscaling calculator, disaster recovery and backup
verification, and a canary release gate.

## Observability

`raglab.observability` provides spans for retrieval and model calls with OpenTelemetry
GenAI attributes (`gen_ai.system`, `gen_ai.request.model`, token usage), trace context
propagation across services, latency histograms, token and cost accounting per
request, retrieval-failure and LLM-error monitors, cache hit rates, and feedback
analytics. Logs are structured JSON outside `dev`, and the log line for each answer
carries its `request_id` and per-stage timings (`condense`, `retrieve`, `context`,
`generate`).

## Book parity

Code shown in the book is marked in the source:

```python
# region book: ch09-weighted-rrf
def weighted_rrf(...):
    ...
# endregion
```

Each listing in the book records where it came from with a comment such as
`% raglab: src/raglab/retrieval/fusion.py#ch09-weighted-rrf`. The parity checker
extracts every region (and whole files such as SQL and YAML) and compares it with the
listing:

```bash
python scripts/check_book_parity.py                 # defaults to ../ebook-v2
python scripts/check_book_parity.py path/to/book    # or point it anywhere
# 271 listings checked, 0 out of sync
```

If you change a region, regenerate the book listings or the check fails. That is the
point.

## Extending raglab

**Add a chat provider.** Implement `ChatModel` (`complete` and `stream`) in
`raglab/providers/`, reuse `providers/http.py` for timeouts, retries, and error
mapping, add the provider name to `LLMProvider` in `core/config.py`, and add a branch
in `providers/factory.py`. Cover it with a contract test using `httpx.MockTransport`.

**Add a vector store.** Implement `VectorStore` (`upsert`, `search`,
`delete_document`). `search` must apply the `tenant_id` and `acl_groups` filters
itself. The in-memory store is the reference behaviour, and
`tests/unit/test_pipeline.py` has a tenant-isolation test to copy.

**Add a retriever or reranker.** Implement `Retriever` or `CrossScorer` and compose it
in an entry point. The pipeline depends only on the protocol.

**Add an optional dependency.** Declare it in an extra in `pyproject.toml`, import it
at module top with `optional_import("module")`, and call
`require(module, "package", "extra")` where it is used, so the error tells users
exactly what to install.

| Extra | Brings in |
| --- | --- |
| `api` | FastAPI, uvicorn, PyJWT |
| `postgres` | psycopg with pool, pgvector |
| `graph` | Neo4j driver |
| `cache` | Redis |
| `workers` | confluent-kafka, Celery |
| `security` | cryptography, PyJWT |
| `ingest` | pypdf, python-docx, BeautifulSoup, openpyxl |
| `nlp` | datasketch, lingua, Presidio, tiktoken |
| `local` | sentence-transformers |
| `agents` | LangGraph |
| `eval` | RAGAS, DeepEval, LangSmith, Arize Phoenix |
| `demo` | Streamlit |
| `all` / `dev` | everything for production / the development toolchain |

## Engineering standards

- **Typing:** `mypy --strict` on all of `src/`, Python 3.11+ syntax, no implicit `Any`.
- **Linting:** `ruff` with pycodestyle, pyflakes, isort, bugbear, pyupgrade, pylint,
  naming, simplify, comprehensions, pytest style, return checks, and tidy imports, at
  line length 92, with `ruff format` for formatting.
- **Design:** small modules with one responsibility, dependency injection through
  protocols, keyword-only arguments for tuning knobs, immutable dataclasses for values,
  explicit error types in `core.errors`, and no global state.
- **Secrets:** never in code or logs, `SecretStr` in settings, and `.env` is
  git-ignored.
- **Tests:** deterministic, offline, and fast. Every bug fix lands with a test.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Every answer abstains | The score floor is above your embedder's scores. Calibrate `RAGLAB_MIN_SCORE` on the golden set; real models usually sit between 0.3 and 0.5. |
| `ConfigurationError: RAGLAB_LLM__API_KEY is required` | The provider needs a key, or the provider name in `.env` is misspelled. |
| `ConfigurationError` about the embedding dimension | The model returned a different size than `RAGLAB_EMBEDDING__DIMENSION`. Fix the setting (or the schema's `vector(...)` size) and re-ingest. |
| `fake and hash providers are not allowed when RAGLAB_ENV=prod` | Working as intended: configure real providers for production. |
| An error asking you to install an extra | Install it, for example `pip install -e ".[postgres]"`. |
| The API returns 401 | Missing `Bearer` token, wrong `iss` or `aud`, an expired `exp`, or no `tid` claim. |
| A user sees no results they should see | Their token's `tid` or `groups` do not match the chunks' `tenant_id` and `acl_groups`. |
| A user sees results they should not | The API is connecting as the table owner, which bypasses row-level security. Use the non-owner role. |
| `tiktoken` cannot download encodings behind a proxy | Harmless: token counting falls back to a character estimate. |

## Contributing

1. Fork, create a branch, and run `make install`.
2. Make the change with tests, and keep modules small and typed.
3. Run `make check` until it is clean.
4. If you changed a `# region book:` block, say so in the pull request, because the
   book listing must be updated too.

Issues and pull requests are welcome, especially new providers, stores, and
evaluation cases.

## License

MIT, see [LICENSE](LICENSE). The sample corpus describes a fictional company.

---

<div align="center">
Built for <i>Cracking RAG and GraphRAG System Design 2027</i> by <b>AI Engineering Insider</b>.
</div>
