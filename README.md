# SHL Assessment Recommender — Approach Document

## Problem & Design Goal
Hiring managers often struggle to find the right SHL assessment because catalog search requires knowing the right vocabulary. This agent takes a vague hiring intent and guides the user to a grounded shortlist through dialogue.

---

## Architecture Overview

```
User → POST /chat → Agent → FAISS Retriever → LLM → Validated Response
                                ↑
                         catalog.json (scraped)
```

### Components

**1. Catalog Scraping (`shl_scraper.py`)**
- Scraped all Individual Test Solutions from `shl.com/products/product-catalog/` using `httpx` + `BeautifulSoup4`
- Paginated through `?type=1&start=0,12,24...` until no new items found
- Extracted per assessment: name, URL, test_type_codes, description, job_levels, duration, remote_testing, adaptive_irt
- Built `embed_text` field combining all fields for richer semantic search

**2. Vector Index (`build_index.py`)**
- Used `sentence-transformers/all-MiniLM-L6-v2` (free, local, 384-dim)
- Normalized embeddings → FAISS `IndexFlatIP` (cosine similarity via dot product)
- Saved `catalog.faiss` + `catalog_meta.pkl` for fast startup

**3. Retrieval Strategy**
- On every `/chat` call, concatenate last 3 user messages as search query
- Retrieve top-15 semantically similar assessments
- Inject as grounded `CATALOG CONTEXT` into system prompt
- LLM can only recommend from this context → hallucination prevention

**4. Agent Logic (LLM)**
- Model: `mistralai/Mistral-7B-Instruct-v0.3` via HuggingFace Inference Providers (free)
- Fallback: `Qwen/Qwen2.5-72B-Instruct`
- System prompt enforces 4 behaviors: Clarify → Recommend → Refine → Compare
- Strict JSON-only output format
- Post-LLM URL validation: every recommended URL checked against scraped catalog set

**5. FastAPI Service**
- Stateless: full conversation history sent on every call
- `GET /health` → `{"status": "ok"}`
- `POST /chat` → `{reply, recommendations[], end_of_conversation}`
- Turn cap: 8 turns enforced at API level
- Timeout budget: HF call capped at 25s, well within 30s limit

---

## Retrieval Design Choices

| Choice | Rationale |
|---|---|
| `all-MiniLM-L6-v2` | Fast, free, no API key, good semantic quality for short texts |
| FAISS `IndexFlatIP` | Exact search, small catalog (~500 items), no approximation needed |
| Top-15 retrieval | Wide enough to cover edge cases, small enough to fit in context window |
| `embed_text` field | Combines name + types + levels + description for richer matching |

---

## Prompt Design

Key decisions:
- **JSON-only output** enforced in system prompt — enables reliable parsing
- **Catalog context injected** per call — LLM grounded in real data
- **Turn counter injected** at turn 6+ — nudges agent to conclude before cap
- **Refusal instructions** explicit — off-topic, legal, prompt injection handled

---

## What Didn't Work

1. **Raw `httpx` calls to HF model URLs** — HF changed API structure in 2026; switched to `huggingface_hub.InferenceClient` with `provider="auto"`
2. **Original catalog URL** (`/solutions/products/`) — 301 redirect added latency; fixed to use direct URL
3. **Duplicate items in scraper** — same link appeared as listing anchor + image anchor; fixed with per-page dedup dict
4. **LLM sometimes returned markdown-wrapped JSON** — added `re.search` fallback parser to strip fences

---

## Evaluation Approach

Tested against the 3 core behaviors:
- **Clarify:** Vague query `"I need an assessment"` → agent asks clarifying question, `recommendations: []`
- **Recommend:** After role + seniority provided → 5-6 real SHL assessments with valid URLs
- **Schema compliance:** Every response validated against Pydantic model before returning

### What I would improve with more time
- Add BM25 hybrid retrieval (keyword + semantic) for better exact-name matching
- Fine-tune retrieval query: extract structured slots (role, level, skill) before searching
- Add conversation-level caching for repeated similar queries
- Evaluate Recall@10 against the 10 public traces systematically

---

## Stack Summary

| Component | Tool | Reason |
|---|---|---|
| Scraping | httpx + BeautifulSoup4 | Lightweight, no JS rendering needed |
| Embeddings | sentence-transformers (local) | Free, no API key, fast |
| Vector DB | FAISS | Simple, fast, fits in memory |
| LLM | HuggingFace Inference (Mistral-7B) | Free tier, good instruction following |
| API | FastAPI + uvicorn | Fast, async, auto Swagger docs |
| Deploy | Render.com | Free tier, Docker support, persistent disk |

AI tools used: Claude (Anthropic) for initial code scaffolding and debugging. All design choices understood and owned by the author.
