# In-Memory RLM Research Agent

A deep-research agent over a local markdown corpus, exposed as a FastAPI service.
Inspired by **RLM (Recursive Language Models, [alexzhang13/rlm](https://github.com/alexzhang13/rlm))**
but reimplemented with **LangChain + LangGraph + OpenAI**, **fully in-memory**
(no SQLite/FTS5, no Postgres). Every response is JSON, and the caller may supply
their own JSON output schema.

The bundled corpus is a large (1000+ page) PDF, converted to per-page markdown
files under `20260519_062909/output/`. See
[`docs/implementation_plan.md`](docs/implementation_plan.md) for the design spec and
[`docs/notes.md`](docs/notes.md) for the full engineering + research deep-dive
(diagrams, code walkthrough, the RLM paper, future scope).

## How it works

```
Markdown pages  →  in-memory BM25 index (rank-bm25, replaces SQLite FTS5)
      │
      ▼
LangGraph agent (gpt-5.4-mini):  plan → act ⇄ tools → reflect → synthesize
      │                                        │
 search / read / verify  ──────────────────────┘  (reflect loops back for more
      │                                              model-chosen searches)
      ▼
Evidence store (per request)  →  structured JSON answer (default or custom schema)
```

- **plan** — the model turns the (possibly large) query into sub-questions + search terms.
- **act / tools** — `search` (BM25), `read` (full page), `verify` (LLM-judged grounding).
- **reflect** — gap analysis: if evidence is thin, it loops back to `act` with new searches
  (bounded by `max_research_rounds`); otherwise it proceeds.
- **synthesize** — emits JSON conforming to the built-in `DefaultReport` or your `output_schema`.

## Stack

Python 3.14 (via [`uv`](https://docs.astral.sh/uv/)) · FastAPI · Uvicorn · LangChain ·
LangGraph · OpenAI · rank-bm25 · Pydantic v2 · Ruff · Mypy · pytest.

## Setup

```bash
uv venv --python 3.14.2            # one-time: create env
uv pip install -r requirements.txt # install deps
cp .env.sample .env                # then set OPENAI_API_KEY in .env
```

`.env` keys:

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-5.4-mini
CORPUS_DIR=20260519_062909/output
```

## Run

```bash
uv run uvicorn main:app --reload
```

The corpus is loaded into memory once at startup (a fraction of a second for the
whole document). Check liveness at `http://127.0.0.1:8000/health`.

## Query the agent

`POST /research/query` — `query` is required; `output_schema` (a JSON Schema object),
`top_k`, `max_iterations`, and `max_rounds` are optional.

Every response is wrapped in the standard envelope and includes the answer plus
citations and run telemetry: `research_rounds`, `iterations_used`,
`pages_consulted`, `gaps_remaining`, and `time_taken_seconds`.

### 1. Default report (no schema)

Omit `output_schema` to get the built-in `DefaultReport` shape (`summary`,
`key_findings`, `figures`, `confidence`, `unanswered`).

```bash
curl -s localhost:8000/research/query -H 'content-type: application/json' -d '{
  "query": "What is the company name and its latest gross NPA? Summarize the top risk factors."
}'
```

### 2. Custom JSON schema

Pass any JSON Schema object as `output_schema`; the answer conforms to it.

```bash
curl -s localhost:8000/research/query -H 'content-type: application/json' -d '{
  "query": "Give the company name, latest gross NPA %, and the top risk factors.",
  "output_schema": {
    "type": "object",
    "properties": {
      "company": {"type": "string"},
      "gross_npa_pct": {"type": ["number", "null"]},
      "top_risks": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["company", "gross_npa_pct", "top_risks"]
  }
}'
```

### 3. Large query + array-of-objects output

The schema root must be an object (OpenAI structured-output requirement), so wrap a
list in a property. `query` can be long (e.g. a full analyst brief); `max_rounds`
and `max_iterations` raise the research budget up to the configured caps.

```bash
curl -s localhost:8000/research/query -H 'content-type: application/json' -d '{
  "query": "You are a diligence analyst. Audit the document for any inconsistency in the company name versus the official name on the cover page. Report every instance with page numbers and exact excerpts.",
  "max_rounds": 5,
  "max_iterations": 15,
  "output_schema": {
    "type": "object",
    "properties": {
      "issues": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "page_numbers": {"type": "array", "items": {"type": "integer"}},
            "sections": {"type": "array", "items": {"type": "string"}},
            "bare_text": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}}},
            "observation": {"type": "string"},
            "correction": {"type": "string"},
            "category": {"type": "string", "enum": ["inconsistent_info", "additional_info_required", "clarification_required"]}
          },
          "required": ["page_numbers", "sections", "bare_text", "observation", "correction", "category"]
        }
      }
    },
    "required": ["issues"]
  }
}'
```

## Test

```bash
uv run pytest -q                          # unit + graph integration (no network)
uv run ruff check . && uv run mypy --explicit-package-bases .
```

The live end-to-end tests in `tests/test_research_live.py` call OpenAI against the
real corpus and self-skip unless `OPENAI_API_KEY` is set:

```bash
OPENAI_API_KEY=sk-... uv run pytest tests/test_research_live.py -v -s
```

## Project layout

```
main.py                       # FastAPI factory + lifespan (loads the corpus)
app/
├── api/v1/research.py        # POST /research/query
├── api/v1/dependencies.py    # DI: corpus, LLM factory, service
├── core/{config,lifespan}.py # settings + startup corpus loader
├── prompts/                  # plan / agent / reflect / synthesis prompts
├── schemas/research.py       # request/response DTOs
└── services/
    ├── corpus_store.py       # in-memory BM25 corpus (the FTS5 replacement)
    ├── research_tools.py     # search / read / verify + evidence store
    ├── research_graph.py     # LangGraph state machine
    └── research_service.py   # orchestration
utils/markdown_clean.py       # pure helpers (clean + tokenize)
tests/                        # pytest (unit, graph integration, live)
```

## Notes

- In-memory only — the corpus and per-request evidence are never persisted.
- No auth on the endpoint (demo/local).
- For production, replace `--reload` with a production server config.

## Credits & inspiration

This is an independent, educational reimplementation. It is **not affiliated with or
endorsed by** the authors of the works below; it merely borrows their ideas. All
credit for the underlying research and tooling belongs to the original authors.

### Primary inspiration — RLM (Recursive Language Models)

The core idea — having a model **decompose a problem and recursively narrow context**
instead of stuffing everything into one prompt — comes from the RLM project. We adapt
its spirit (plan → act → reflect → synthesize) without its REPL/`exec` recursion.

- **Paper:** Alex L. Zhang, Tim Kraska, Omar Khattab. *Recursive Language Models.*
  MIT CSAIL, 2025. [arXiv:2512.24601](https://arxiv.org/abs/2512.24601)
- **Blog:** [Recursive Language Models](https://alexzhang13.github.io/blog/2025/rlm/) — Alex L. Zhang
- **Code:** [github.com/alexzhang13/rlm](https://github.com/alexzhang13/rlm) (MIT License)

```
@misc{zhang2026recursivelanguagemodels,
  title={Recursive Language Models},
  author={Alex L. Zhang and Tim Kraska and Omar Khattab},
  year={2026},
  eprint={2512.24601},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2512.24601},
}
```

### Other research that shaped the design

- **ReAct: Synergizing Reasoning and Acting in Language Models** — Yao et al., 2022.
  The act ⇄ tools loop (reason, call a tool, observe, repeat) is the ReAct pattern.
  [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
- **Okapi BM25** — Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25
  and Beyond*, 2009. The in-memory keyword index (our SQLite/FTS5 replacement).
  [DOI:10.1561/1500000019](https://doi.org/10.1561/1500000019)
- **Self-refinement / verifier loops** — the reflect (gap-analysis) and the
  validate-then-repair synthesis step are in the spirit of self-correction work such
  as *Self-Refine* (Madaan et al., 2023, [arXiv:2303.17651](https://arxiv.org/abs/2303.17651)).

### Tools & libraries

- [LangChain](https://github.com/langchain-ai/langchain) & [LangGraph](https://github.com/langchain-ai/langgraph) — agent framework and the state-machine runtime.
- [OpenAI Structured Outputs](https://platform.openai.com/docs/guides/structured-outputs) — schema-conformant JSON generation.
- [rank-bm25](https://github.com/dorianbrown/rank_bm25) — pure-Python BM25 (Dorian Brown).
- [jsonschema](https://github.com/python-jsonschema/jsonschema) — validates the answer against the caller's schema (drives the repair pass).
- [FastAPI](https://github.com/fastapi/fastapi), [Pydantic](https://github.com/pydantic/pydantic), [uv](https://github.com/astral-sh/uv) — API, validation, and environment management.

### Data

- The bundled corpus is a **large (1000+ page) PDF document**, converted to per-page
  markdown files and included purely as sample data for demonstration. All rights to
  the source document belong to its respective owner.
