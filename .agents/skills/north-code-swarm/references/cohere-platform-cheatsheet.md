# Cohere Platform API Quick Reference (Stage 2 App Runtime)

Endpoint: `https://api.cohere.com` via `cohere.ClientV2()` (reads `CO_API_KEY` from `.env`).

## Model Matrix

| Capability | Env Var | Model ID | Notes |
| :--- | :--- | :--- | :--- |
| Agentic Chat | `COHERE_CHAT_MODEL` | `command-a-plus-05-2026` | Flagship reasoning, tool calling, structured JSON, **reliable native citations** |
| Fast Chat (Thinking) | `COHERE_FAST_CHAT_MODEL` | `north-internal-experimental` | Fast agent loops; returns `thinking` blocks before `text` blocks! |
| Embeddings | `COHERE_EMBED_MODEL` | `embed-v5.0-pro` | `input_type="search_document"` for indexing, `"search_query"` for queries |
| Reranking | `COHERE_RERANK_MODEL` | `rerank-v5.0-pro` | Rerank top-8 candidates from Chroma -> top-3 |
| Doc Parsing (opt.) | `COHERE_PARSE_MODEL` | `parse-v5.0` | `co.parse(...)` on rendered PDF page images |
| Translation (opt.) | `COHERE_TRANSLATE_MODEL` | `north-small-translate-1.0` | Multilingual patient explanations via `co.chat(...)` (great for Canada-India framing!) |
| Transcribe (opt.) | `COHERE_TRANSCRIBE_MODEL` | `cohere-transcribe-03-2026` | `co.audio.transcriptions.create(...)` for voice clinical input |

## Critical Gotchas

1. **Always use `cohere.ClientV2()` directly** — NEVER `langchain-cohere` (breaks private model IDs, native citations, and JSON schema outputs).
2. **Filter `content` blocks by `c.type`**: Thinking models emit `c.type == "thinking"` before `c.type == "text"`. Never index `res.message.content[0].text`.
3. **LangGraph / JSON serialization**: Append `res.message.model_dump(exclude_none=True)` to message history.
4. **Native grounded citations**: Use `command-a-plus-05-2026`, pass `documents=[{"id": ..., "data": {"source": ..., "text": ...}}]`, include system instruction `"Answer only from the provided documents."`, and **omit** `citation_options={"mode": "ACCURATE"}` (unsupported on these models).
5. **Rate limits (`HTTP 429`)**: Retry `cohere.errors.TooManyRequestsError` with exponential backoff (`2 ** attempt`). Persist embeddings in `chromadb.PersistentClient(path="./.chroma_db")` and skip re-embedding when `collection.count() > 0`.
6. **Keep ML math in Stage 1 model**: Never ask the LLM to guess probabilities. Extract validated SI-unit covariates via Pydantic -> invoke local Stage 1 tool -> return probability, `imputed_fields`, and `top_drivers`.
