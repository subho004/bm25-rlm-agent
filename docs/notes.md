# Project Notes — In-Memory RLM Research Agent

> A long-form engineering + research companion to this repo. Covers the *why* (the
> RLM paper), the *what* (architecture, every file), the *how* (step-by-step flow,
> diagrams), a real run trace, limitations, and future scope.
>
> For the original spec see [implementation_plan.md](implementation_plan.md); for
> setup/usage see the top-level [README](../README.md).

---

## Table of contents

1. [TL;DR](#1-tldr)
2. [The research it's based on — RLM](#2-the-research-its-based-on--rlm)
3. [What we kept vs. dropped from RLM](#3-what-we-kept-vs-dropped-from-rlm)
4. [System architecture](#4-system-architecture)
5. [Request lifecycle (end to end)](#5-request-lifecycle-end-to-end)
6. [The agent: LangGraph state machine](#6-the-agent-langgraph-state-machine)
7. [Code walkthrough — every file](#7-code-walkthrough--every-file)
8. [Prompt design](#8-prompt-design)
9. [Structured output: schema → validate → repair](#9-structured-output-schema--validate--repair)
10. [Handling large queries](#10-handling-large-queries)
11. [Corpus & retrieval internals](#11-corpus--retrieval-internals)
12. [Concurrency & the in-memory model](#12-concurrency--the-in-memory-model)
13. [Configuration reference](#13-configuration-reference)
14. [Response shape & telemetry](#14-response-shape--telemetry)
15. [A real run trace (a name-consistency audit)](#15-a-real-run-trace-a-name-consistency-audit)
16. [Testing strategy](#16-testing-strategy)
17. [Limitations](#17-limitations)
18. [Future scope](#18-future-scope)
19. [References](#19-references)

---

## 1. TL;DR

This service answers a (possibly very large) natural-language question about a
fixed corpus of markdown pages and returns **structured JSON** — either a built-in
report shape or a **caller-supplied JSON Schema**. It is built with **LangChain +
LangGraph + OpenAI**, runs **fully in-memory** (no database), and is inspired by
**Recursive Language Models (RLM)** — but reimplemented as an explicit, auditable
agent rather than a code-executing REPL.

The bundled corpus is a large **(1000+ page) PDF**, converted to per-page markdown
files — used purely as sample data.

The agent loop, in one line:

```
plan → (act ⇄ tools) → reflect → [loop back for more, or] → synthesize → validate → repair
```

---

## 2. The research it's based on — RLM

**Recursive Language Models** — Alex L. Zhang, Tim Kraska, Omar Khattab (MIT CSAIL),
[arXiv:2512.24601](https://arxiv.org/abs/2512.24601),
[blog](https://alexzhang13.github.io/blog/2025/rlm/),
[code](https://github.com/alexzhang13/rlm) (MIT).

### The problem it attacks: "context rot"

LLM quality **degrades as the prompt grows**, even when the relevant fact is present.
This is distinct from clean needle-in-a-haystack tests (e.g. RULER) — in long, messy,
real contexts models effectively "get dumber." Stuffing everything into one giant
prompt is therefore self-defeating past a point.

### The core idea

Instead of feeding the whole context to the model, RLM stores the context as a
**variable in a Python REPL** and gives the **root LM** (depth 0) only the *query*.
The model then writes code to inspect the context programmatically and, when useful,
**calls itself recursively** on sub-slices. It never has to hold the full bulk in its
own window.

```mermaid
flowchart TD
    Q[User query only] --> ROOT["Root LM (depth 0)"]
    CTX[["Massive context<br/>stored as a REPL variable"]] -. examined via code .-> ROOT
    ROOT -->|writes Python| REPL["REPL / notebook env"]
    REPL -->|truncated output| ROOT
    ROOT -->|"recursive sub-call on a slice"| SUB["Sub-LM (depth 1)"]
    SUB -->|result back into env| REPL
    ROOT -->|"FINAL(answer) / FINAL_VAR(var)"| OUT[Answer]
```

### The four interaction strategies the model can choose

| Strategy | What it does |
|---|---|
| **Peeking** | Read the first slice to learn the context's structure before diving in. |
| **Grepping** | Regex/keyword search to narrow to relevant sub-strings — no embeddings needed. |
| **Partition + Map** | Split context into chunks, fire a recursive LM call per chunk, aggregate. |
| **Summarization** | Have sub-calls compress a slice so the root can reason over the gist. |

The root finishes by emitting `FINAL(answer)` (literal) or `FINAL_VAR(name)` (a string
built up in the environment).

### Why it's different from RAG / ReAct

- **vs. RAG:** no fixed retriever or pre-chunking; the **model decides** the decomposition
  strategy at test time.
- **vs. ReAct / MemGPT:** those decompose *by task*. RLM decomposes *by context* — "LM
  calls can be decomposed from the perspective of the context."

### Headline results (from the paper/blog)

- **OOLONG @ 132k tokens:** RLM(GPT-5-mini) beat GPT-5 by **~34 points (~114%)** at
  comparable cost; at **263k tokens** still **+15 points (~49%)**.
- **BrowseComp-Plus @ 1000 docs (~10M tokens):** RLM(GPT-5) held near-perfect accuracy
  while base GPT-5 dropped off — **~100× beyond the native window**.
- A post-trained **RLM-Qwen3-8B** improved **+28.3%** over its base.
- Stated cost/latency caveats: no async recursion or prefix caching yet → blocking
  calls "from seconds to several minutes"; total cost/runtime scale with the model's
  chosen partition strategy and aren't strongly bounded.

---

## 3. What we kept vs. dropped from RLM

This project is an **independent, educational reimplementation** — it borrows the
*spirit*, not the machinery.

| RLM concept | This project |
|---|---|
| Context too big for one prompt | ✅ Same premise — the full document never enters one prompt. |
| Decompose & narrow recursively | ✅ `plan → act → reflect → loop` is recursive narrowing. |
| Grepping the context | ✅ BM25 keyword search (`search` tool). |
| Summarization of slices | ◑ Partial — verified quotes form a compact "evidence digest." |
| Partition + Map over chunks | ✖️ Not yet (a clear future extension; see §18). |
| Python REPL / `exec` self-recursion | ✖️ Replaced by a fixed, safe toolset + a LangGraph state machine. |
| Depth-1 recursive sub-LM calls | ◑ One agent loop; `verify` is an isolated sub-LM judgment. |
| `FINAL()` / `FINAL_VAR()` | ✖️ Replaced by a dedicated `synthesize` node with schema-enforced JSON. |

**Why drop the REPL?** Executing model-written code is powerful but unsafe and hard to
audit. A fixed `search / read / verify` toolset gives most of the benefit for a
document-QA workload, is trivially sandboxed, and produces a fully inspectable trace.

---

## 4. System architecture

```mermaid
flowchart TB
    subgraph Client
      REQ["POST /research/query<br/>{query, output_schema?, caps}"]
    end

    subgraph API["FastAPI (api/v1)"]
      ROUTE[research.py route]
      DEPS[dependencies.py<br/>DI: corpus, llm, service]
    end

    subgraph Startup["Lifespan (once)"]
      LOAD[CorpusStore.from_dir] --> STATE[(app.state.corpus<br/>all pages + BM25)]
    end

    subgraph Service["services/"]
      SVC[research_service.py<br/>orchestration]
      GRAPH[research_graph.py<br/>LangGraph]
      TOOLS[research_tools.py<br/>search/read/verify + evidence]
      STORE[corpus_store.py<br/>BM25 index]
    end

    subgraph External
      OAI[(OpenAI<br/>gpt-5.4-mini)]
    end

    REQ --> ROUTE --> DEPS --> SVC
    STATE -. injected .-> DEPS
    SVC --> GRAPH --> TOOLS --> STORE
    GRAPH <--> OAI
    TOOLS <--> OAI
    SVC --> RESP["APIResponse{ data: ResearchResponse }"]
```

**Layering** follows the repo's FastAPI conventions (`api → services`, DTOs in
`schemas`, pure helpers in `utils`). The one intentional deviation: the in-memory
data-access object lives in `services/corpus_store.py` (playing the "repository" role)
because there is no database for a `repositories/` layer to wrap.

---

## 5. Request lifecycle (end to end)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant R as Route (research.py)
    participant S as ResearchService
    participant G as LangGraph
    participant T as Tools
    participant K as CorpusStore (BM25)
    participant O as OpenAI

    C->>R: POST /research/query (JSON)
    R->>R: Pydantic validates ResearchRequest
    R->>S: run_in_threadpool(service.run, payload)
    S->>S: validate + prepare output_schema
    S->>G: build graph (llm, tools, evidence, schema, caps)
    G->>O: plan → sub-questions + search terms
    loop research rounds (≤ max_rounds)
        loop tool turns (≤ max_iterations)
            G->>O: act (decide next tool call)
            O-->>G: tool_calls
            G->>T: execute search/read/verify
            T->>K: BM25 search / get_page
            T->>O: verify (LLM-judged grounding)
            T-->>G: tool results (+ evidence appended)
        end
        G->>O: reflect (enough? gaps? next searches)
        O-->>G: {enough, missing, next_searches}
    end
    G->>O: synthesize → JSON (caller schema)
    G->>G: validate vs schema → repair once if needed
    G-->>S: final state (answer + telemetry)
    S-->>R: ResearchResponse (+ time_taken_seconds)
    R-->>C: success_response(data=...)
```

Note **step 3**: the graph does blocking network I/O, so the async route offloads
`service.run` to a worker thread via `run_in_threadpool` to keep the event loop free.

---

## 6. The agent: LangGraph state machine

The agent is a compiled `StateGraph`. Nodes are pure functions over a shared state
channel; all per-request dependencies (corpus, evidence, llm, schema, caps) are
captured via closures in `build_research_graph(...)`.

```mermaid
stateDiagram-v2
    [*] --> plan
    plan --> act
    act --> tools: AIMessage has tool_calls
    act --> reflect: no tool_calls
    tools --> act: under iteration cap
    tools --> reflect: iteration cap hit
    reflect --> act: not enough & under round cap
    reflect --> synthesize: enough OR round cap
    synthesize --> [*]
```

### State channels (`ResearchState`)

| Field | Meaning |
|---|---|
| `query` | the original user query |
| `plan` | sub-questions from the planner |
| `messages` | running conversation (reduced with `add_messages`) |
| `round` | reflect⇄act loops executed so far |
| `inner_steps` | tool-calling turns in the current round |
| `gaps` | unmet info needs from the last reflection |
| `route` | reflect's decision: `"act"` or `"synth"` |
| `answer` | the final synthesized JSON |

### Why routing is shaped the way it is (a real bug we fixed)

The OpenAI API **rejects** an assistant message bearing `tool_calls` that isn't
followed by matching tool responses. An early version enforced the iteration cap at
`act` — which could route to `reflect` while tool calls were still pending, poisoning
the message history. The fix: **always execute pending tool calls** (`act → tools`),
and enforce the cap *after* tools run (`route_after_tools`), where history is valid.

```mermaid
flowchart LR
    A[act: model emits tool_calls?] -- yes --> TO[tools: execute ALL calls]
    A -- no --> RE[reflect]
    TO -- inner_steps < max --> A
    TO -- inner_steps ≥ max --> RE
```

---

## 7. Code walkthrough — every file

### `utils/markdown_clean.py` — pure helpers

The corpus pages carry non-prose markup: `<a id='uuid'></a>` anchors, `<::logo: …::>` /
`<::scan_code: …::>` annotation wrappers, and HTML `<table>` markup.

- `clean_for_index(raw)` — drops anchors, **unwraps** annotation markers (keeps the
  inner human-readable text), strips residual HTML tags (keeps cell text), collapses
  whitespace. Produces the text BM25 indexes.
- `tokenize(text)` — lowercases and splits into `[a-z0-9]+` tokens for BM25.

Both are pure, no I/O, and unit-tested in isolation.

### `app/services/corpus_store.py` — the in-memory index (FTS5 replacement)

- `Page(page_id, filename, raw_text, clean_text)` — frozen dataclass. `raw_text` is
  served verbatim to readers; `clean_text` feeds the index.
- `SearchHit(page_id, score, snippet)` — one BM25 match with a context window.
- `CorpusStore.from_dir(dir)` — loads every `*.md`, parses `page_id` from the
  `…_page_<N>.md` filename, builds a `rank_bm25.BM25Okapi` index, logs page count +
  build time. Raises `NotFoundError` if the dir is missing/empty.
- `.search(query, top_k)` — tokenizes the query, scores all pages, returns the top-k
  with score > 0, each with a ~300-char snippet around the first query hit
  (`_snippet`).
- `.get_page(page_id)` — O(1) lookup; raises `NotFoundError` if absent.

Immutable after construction → safe to share read-only across concurrent requests.

### `app/services/research_tools.py` — tools + evidence

- `Evidence(page_id, quote, why)` and `EvidenceStore` — per-request accumulator.
  Tracks deduped evidence, the set of consulted pages, and a `tool_calls` counter
  (→ `iterations_used`).
- `_VerifyVerdict(supported, quote)` — structured output for the verifier.
- `build_tools(corpus, evidence, verify_llm, default_top_k)` returns three closures:
  - `search(query, top_k?)` → BM25 hits.
  - `read(page_id)` → full page text; marks the page consulted.
  - `verify(page_id, claim)` → **LLM-judged**: re-reads the page and asks the model
    whether the claim is grounded; on success the exact quote is recorded as evidence.
    This is the honesty guardrail — only verified facts reach synthesis.

### `app/services/research_graph.py` — the state machine

- `_Plan(sub_questions, search_terms)`, `_Reflection(enough, missing, next_searches)`
  — structured-output schemas for the plan/reflect nodes.
- `_evidence_digest(evidence)` — renders the verified quotes into a compact context
  string for reflect & synthesize (the "summarization" nod to RLM).
- `_schema_errors(instance, schema)` — Draft 2020-12 validation → human-readable error
  list (drives the repair pass).
- `build_research_graph(...)` wires the nodes:
  - `plan_node` — planner LLM → sub-questions + search terms → seeds the system +
    first human message.
  - `act_node` — tool-bound LLM proposes the next tool call(s); increments
    `inner_steps`.
  - `route_after_act` / `route_after_tools` — the routing described in §6.
  - `reflect_node` — gap analysis; either nudges with `next_searches` and loops, or
    routes to synthesis (also forced at the round cap).
  - `synthesize_node` — structured JSON via `with_structured_output`, then
    validate-and-repair for dict schemas.

### `app/services/research_service.py` — orchestration

- `_validate_output_schema(schema)` — rejects non-object roots (`BadRequestError`).
- `_prepare_output_schema(schema)` — injects a safe top-level `title` (LangChain uses
  it as the function name for structured output).
- `ResearchService.run(request)` — builds the evidence store, llm, tools, and graph;
  invokes with a generous `recursion_limit` derived from the caps; times the run;
  assembles `ResearchResponse` (answer + citations + telemetry). Catches `OpenAIError`
  → `ServiceUnavailableError` (503); lets typed `AppError`s propagate.

### `app/schemas/research.py` — DTOs

`ResearchRequest` (query + optional `output_schema`/`top_k`/`max_iterations`/
`max_rounds`), `Citation`, `Figure`, `DefaultReport` (the built-in answer shape), and
`ResearchResponse` (answer, citations, `pages_consulted`, `research_rounds`,
`iterations_used`, `gaps_remaining`, `schema_used`, `time_taken_seconds`).

### `app/api/v1/` — route + DI

- `dependencies.py` — `get_corpus_store` (from `app.state`), `make_llm`
  (`ChatOpenAI(model=settings.openai_model)`), `get_research_service`.
- `research.py` — `POST /research/query`; validates, offloads to a thread, wraps the
  result in the standard envelope. No auth (demo/local).

### `app/core/` — config + lifespan

- `config.py` — adds OpenAI/corpus/cap settings to the typed `Settings`.
- `lifespan.py` — builds the corpus once at startup into `app.state.corpus`.

---

## 8. Prompt design

Four single-responsibility system prompts in `app/prompts/`:

| Prompt | Phase | Job |
|---|---|---|
| `planner_system.md` | plan | Decompose the query; craft document-vocabulary search terms (acronyms, figure labels, period markers). Never answers. |
| `agent_system.md` | act | Tool protocol (search → read → verify), search reformulation, exact quoting (units + period, no rounding), conflict handling, budget/stop rules. |
| `reflect_system.md` | reflect | Strict sufficiency criteria; when to set `enough=false`; concrete `missing` + `next_searches`; calibrated against both premature stop and endless loops. |
| `synthesis_system.md` | synthesize | JSON-only; ground every field; `null`/"not found" over guessing; citations only from evidence. |

The JSON guarantee comes from **both** the prompt **and** OpenAI structured output —
malformed JSON is structurally prevented, the prompt handles *content* discipline.

---

## 9. Structured output: schema → validate → repair

Every response is JSON. The caller may pass any **JSON Schema object** as
`output_schema`; otherwise the built-in `DefaultReport` is used.

```mermaid
flowchart TD
    SYN[synthesize: with_structured_output] --> A{dict schema?}
    A -- no, Pydantic --> DONE[answer]
    A -- yes --> V{valid vs schema?}
    V -- yes --> DONE
    V -- no --> LOG[log errors] --> REP["repair: re-ask with the exact errors + previous JSON"]
    REP --> V2{valid now?}
    V2 -- yes --> DONE
    V2 -- no --> WARN[log 'still violates'] --> DONE
```

**Why the repair pass exists.** OpenAI's *strict* `json_schema` mode can't be used for
arbitrary caller schemas — it requires `additionalProperties:false` everywhere and
all-fields-required, which breaks schemas that use dynamic-key maps (like the audit
prompt's `bare_text`). So we use the more tolerant function-calling mode and add a
**validate → one repair pass** safety net. In a real run this caught and fixed
`bare_text` values that came back as strings instead of `["…"]` lists, plus a missing
`category` field (see §15).

---

## 10. Handling large queries

- **Input cap** — `max_query_chars` (default 16,000) → `BadRequestError` beyond it.
- **Decomposition** — the plan node splits long/multi-part queries into focused
  sub-questions, so each LM call works on a small slice (the RLM "narrowing" idea).
- **Iterative deepening** — the reflect node issues *more* model-chosen searches when
  evidence is thin (bounded by `max_research_rounds`).
- **Context discipline** — the agent never sees all the pages; it sees snippets and
  only the pages it explicitly `read`s. Short verified quotes (not full pages) flow to
  synthesis.

---

## 11. Corpus & retrieval internals

- **Unit of retrieval** = one page file (`page_id` parsed from the filename).
- **Index** = Okapi BM25 over cleaned, tokenized page text — pure-Python, no native
  deps, built once (a fraction of a second for the whole corpus), immutable.
- **Snippet** = ~300-char window around the first query-term hit, for cheap triage in
  search results.
- **No embeddings** in v1 — BM25 is strong for keyword-rich legal/financial text and
  needs no model calls. Hybrid retrieval is a future option (§18).

---

## 12. Concurrency & the in-memory model

- The `CorpusStore` is built **once** at startup and shared **read-only** — no locks
  needed.
- The `EvidenceStore` is **per-request** (created inside `run`), so concurrent requests
  never share mutable state.
- The graph does blocking I/O; the route offloads it to a thread pool, so multiple
  requests can be in flight without blocking the event loop.
- Nothing is persisted — corpus and evidence live only for the process / request.

---

## 13. Configuration reference

From `app/core/config.py` (env-overridable via `.env`):

| Setting | Default | Purpose |
|---|---|---|
| `openai_api_key` | `""` | OpenAI key (falls back to `OPENAI_API_KEY` env). |
| `openai_model` | `gpt-5.4-mini` | Chat model for all phases. |
| `corpus_dir` | `20260519_062909/output` | Where the markdown pages live. |
| `default_top_k` | `6` | Default search breadth. |
| `max_agent_iterations` | `15` | Tool-call turns per round (ceiling). |
| `max_research_rounds` | `5` | reflect⇄act loops (ceiling). |
| `max_query_chars` | `16000` | Reject larger queries. |
| `large_query_threshold_chars` | `1200` | Above this, the planner decomposes harder. |

Per-request `max_iterations` / `max_rounds` may **lower** but not exceed the config caps.

---

## 14. Response shape & telemetry

```jsonc
{
  "status": "success",
  "message": "Research complete",
  "data": {
    "answer": { /* DefaultReport OR your output_schema */ },
    "citations": [ { "page_id": 396, "quote": "…", "why": "…" } ],
    "pages_consulted": [0, 1, 396, 424],
    "research_rounds": 4,        // reflect⇄act loops
    "iterations_used": 63,       // total tool calls
    "gaps_remaining": [],        // unmet needs if it stopped at the cap
    "schema_used": "custom",     // "custom" | "default"
    "time_taken_seconds": 170.85
  }
}
```

---

## 15. A real run trace (a name-consistency audit)

Running a diligence-style "company-name consistency audit" prompt (prose → `query`,
its embedded JSON → `output_schema`, the array wrapped in `{ "issues": [...] }`):

- **Rounds:** 4 · **Tool calls:** 63 · **Pages consulted:** 13 · **Time:** ~171s ·
  **Schema:** custom.
- The **reflect loop** drove deep coverage — it kept finding more name variants and
  looped until the round cap.
- **Repair pass fired:** the first synthesis returned `bare_text` values as plain
  strings and **omitted `category`**; the validator reported the exact errors, the
  one repair pass returned schema-valid JSON (arrays + `category` present).
- **Genuine findings surfaced:** truncated/typo'd name variants, an abbreviated form,
  and a logo-text truncation of the company name — while a legitimate former-name
  disclosure was correctly understood as valid and **not** flagged.

Takeaway: the deep loop is **thorough but costly** (~171s / 63 calls). Dial
`max_rounds`/`max_iterations` down per request for speed, up for exhaustiveness.

---

## 16. Testing strategy

- **Pure unit** — `markdown_clean`, `corpus_store` (tmp corpus), `_schema_errors`,
  schema validation/normalization.
- **Graph integration (no network)** — a scripted `FakeChatModel` drives the full
  `plan → act → tools → reflect → synthesize` flow against a real tiny corpus,
  including the round-cap path and the **validate→repair** path (bad-then-good answer).
- **Route** — dependency-overridden service asserts the response envelope + 422 on a
  too-short query.
- **Live (opt-in)** — `tests/test_research_live.py` runs the real agent over the full
  full corpus for both the default and a custom schema; self-skips without
  `OPENAI_API_KEY`.

Gates: `ruff` + `mypy --explicit-package-bases` clean; 29 no-network tests pass.

---

## 17. Limitations

- **Search-driven, not exhaustive.** BM25 + a bounded budget finds high-signal pages;
  it does not read every page. A true "scan every page" audit needs a different mode.
- **Cost/latency scale with depth.** A 5-round / 15-iteration run can take minutes and
  many model calls — like RLM, total cost isn't strongly bounded.
- **Keyword recall gap.** No embeddings yet; purely lexical matches can miss
  paraphrased or semantically-stated facts.
- **Single-document corpus.** One `corpus_dir`; no multi-doc keying.
- **Repair is best-effort.** One pass; pathological schemas may still fail (logged, not
  raised).
- **No persistence / caching.** Every request reloads nothing (corpus is shared) but
  also caches nothing (no prefix caching, no answer cache).

---

## 18. Future scope

**Retrieval & context**
- **Hybrid retrieval** — add embeddings + cosine rerank on top of BM25 for semantic recall.
- **Sub-page chunking** — split very long pages; index headings/tables separately.
- **Partition + Map (true RLM)** — chunk the corpus and fan out parallel sub-LM calls,
  then aggregate — the strategy we haven't yet borrowed.

**Agent depth**
- **Recursive sub-agents** — let a sub-question spawn its own bounded research agent
  (RLM depth-2), with its own evidence, merged upward.
- **Exhaustive audit mode** — a deterministic page-by-page scan endpoint for
  completeness-critical tasks (name audits, defined-term checks).
- **Self-consistency / multi-sample** — run N independent passes and reconcile.

**Output & correctness**
- **Stricter conformance** — auto-detect strict-`json_schema`-compatible schemas and
  use strict mode when possible; multi-round repair with a budget.
- **Citation enforcement** — post-check that every claimed figure maps to an evidence
  quote; drop or flag unsupported fields.

**Performance & ops**
- **Async + streaming** — `ainvoke` the graph and stream progress (LangGraph supports
  it) to cut wall-clock on long runs.
- **Prefix caching / answer cache** — reuse system-prompt prefixes and memoize repeated
  queries.
- **Cost/latency guards** — hard token/time budgets with graceful early synthesis.
- **Observability** — LangSmith/OpenTelemetry tracing of every node and tool call.

**Product**
- **Multi-document corpora** keyed by `doc_id`; per-corpus indexes.
- **Persistence** — store evidence/answers (the dormant DB layer can be revived).
- **Auth + rate limiting** for non-demo deployments.
- **Evaluation harness** — a labeled question set with grounded-accuracy scoring.

---

## 19. References

**Primary inspiration**
- Alex L. Zhang, Tim Kraska, Omar Khattab. *Recursive Language Models.* MIT CSAIL, 2025.
  [arXiv:2512.24601](https://arxiv.org/abs/2512.24601) ·
  [blog](https://alexzhang13.github.io/blog/2025/rlm/) ·
  [code](https://github.com/alexzhang13/rlm) (MIT).

**Other research**
- Yao et al. *ReAct: Synergizing Reasoning and Acting in Language Models.* 2022.
  [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
- Madaan et al. *Self-Refine: Iterative Refinement with Self-Feedback.* 2023.
  [arXiv:2303.17651](https://arxiv.org/abs/2303.17651)
- Robertson & Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond.* 2009.
  [DOI:10.1561/1500000019](https://doi.org/10.1561/1500000019)

**Tools**
- [LangChain](https://github.com/langchain-ai/langchain) ·
  [LangGraph](https://github.com/langchain-ai/langgraph) ·
  [OpenAI Structured Outputs](https://platform.openai.com/docs/guides/structured-outputs) ·
  [rank-bm25](https://github.com/dorianbrown/rank_bm25) ·
  [jsonschema](https://github.com/python-jsonschema/jsonschema) ·
  [FastAPI](https://github.com/fastapi/fastapi)

**Data**
- A large (1000+ page) PDF document, converted to per-page markdown files, used here
  solely as sample data. All rights to the source document belong to its owner.
