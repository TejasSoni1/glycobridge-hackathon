"""Cohere Platform API integration layer for Suraksha.

One orchestrator (:class:`CohereService`) wrapping the 7 Cohere models used by
Stage 2 of the pipeline:

- chat with inline citations (clinical answers grounded in guideline passages)
- fast thinking chat (label drafting, quick reasoning)
- embeddings (RAG indexing + queries)
- rerank (passage re-ranking telemetry)
- parse (lab-slip / document OCR to markdown)
- transcribe (bedside dictation audio)
- translate (discharge cards into hi / pa / gu / fr)

Conventions (workspace AGENTS.md):
- Always ``cohere.ClientV2`` directly; never langchain-cohere, never hardcoded keys.
- Never index ``res.message.content[0].text``: filter blocks by ``c.type == 'text'``
  vs ``'thinking'``.
- Retry HTTP 429 (``cohere.errors.TooManyRequestsError``) with exponential backoff
  ``time.sleep(2 ** attempt)`` for attempt in range(3), then re-raise.
- Every method returns a small NamedTuple that includes a
  :class:`app.backend.schemas.CohereTelemetry`. Failures never crash the API
  layer: telemetry with ``success=False`` plus an empty result is returned unless
  ``strict=True``.
- Responses are cached on disk under ``app/backend/cache/`` keyed by
  ``sha256(json(model, purpose, params))``; ``force_refresh=True`` bypasses and
  rewrites. Secrets are never cached.

The module imports cleanly with no network access: the Cohere client is created
lazily on first call.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

from dotenv import load_dotenv

from cohere import ClientV2
from cohere import errors as cohere_errors

from app.backend import schemas

# Load .env from the repository root (idempotent, no network).
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

logger = logging.getLogger("suraksha.cohere")

# ---------------------------------------------------------------------------
# Model configuration (env-overridable)
# ---------------------------------------------------------------------------

COHERE_CHAT_MODEL = os.environ.get("COHERE_CHAT_MODEL", "command-a-plus-05-2026")
COHERE_FAST_CHAT_MODEL = os.environ.get("COHERE_FAST_CHAT_MODEL", "north-internal-experimental")
COHERE_EMBED_MODEL = os.environ.get("COHERE_EMBED_MODEL", "embed-v5.0-pro")
COHERE_RERANK_MODEL = os.environ.get("COHERE_RERANK_MODEL", "rerank-v5.0-pro")
COHERE_PARSE_MODEL = os.environ.get("COHERE_PARSE_MODEL", "parse-v5.0")
COHERE_TRANSLATE_MODEL = os.environ.get("COHERE_TRANSLATE_MODEL", "north-small-translate-1.0")
COHERE_TRANSCRIBE_MODEL = os.environ.get("COHERE_TRANSCRIBE_MODEL", "cohere-transcribe-03-2026")

ALL_MODEL_ROLES: dict[str, str] = {
    "chat": COHERE_CHAT_MODEL,
    "fast_chat": COHERE_FAST_CHAT_MODEL,
    "embed": COHERE_EMBED_MODEL,
    "rerank": COHERE_RERANK_MODEL,
    "parse": COHERE_PARSE_MODEL,
    "translate": COHERE_TRANSLATE_MODEL,
    "transcribe": COHERE_TRANSCRIBE_MODEL,
}

# Retry policy: 3 attempts, sleep(2**attempt) between them (1s, 2s), then re-raise.
_MAX_RETRIES = 3

# Languages supported for patient-facing translation (discharge cards).
TRANSLATE_LANGUAGES: dict[str, str] = {
    "hi": "Hindi",
    "pa": "Punjabi",
    "gu": "Gujarati",
    "fr": "French",
}

DEFAULT_CITATION_SYSTEM = (
    "You are a clinical decision support assistant. "
    "Answer ONLY from the provided documents. Cite them."
)

# Secrets must never enter the cache; strip by pattern defensively.
_SECRET_KEY_PATTERN = re.compile(r"(api[_-]?key|token|secret|password)", re.IGNORECASE)

__all__ = [
    "CohereService",
    "cohere_service",
    "get_cohere_service",
    "ALL_MODEL_ROLES",
    "TRANSLATE_LANGUAGES",
    "ChatResult",
    "FastChatResult",
    "EmbedDocumentsResult",
    "EmbedQueryResult",
    "RerankResult",
    "DriverRerankResult",
    "VoiceIntentResult",
    "ParseResult",
    "TranscribeResult",
    "TranslateResult",
    "TranslateLinesResult",
]


# ---------------------------------------------------------------------------
# Result containers (NamedTuple: attribute access AND tuple unpacking)
# ---------------------------------------------------------------------------


class ChatResult(NamedTuple):
    answer: str
    citations: list[schemas.CitationSpan]
    telemetry: schemas.CohereTelemetry


class FastChatResult(NamedTuple):
    text: str
    thinking: str
    telemetry: schemas.CohereTelemetry


class EmbedDocumentsResult(NamedTuple):
    vectors: list[list[float]]
    telemetry: schemas.CohereTelemetry


class EmbedQueryResult(NamedTuple):
    vector: list[float]
    telemetry: schemas.CohereTelemetry


class RerankResult(NamedTuple):
    results: list[dict[str, Any]]
    telemetry: schemas.CohereTelemetry


class DriverRerankResult(NamedTuple):
    """Relevance scores aligned 1:1 with the caller's driver order."""

    scores: list[float]
    telemetry: schemas.CohereTelemetry


class VoiceIntentResult(NamedTuple):
    """Validated intent plan (``{"summary", "actions"}``) or None on failure."""

    plan: dict[str, Any] | None
    telemetry: schemas.CohereTelemetry


class ParseResult(NamedTuple):
    markdown_text: str
    telemetry: schemas.CohereTelemetry


class TranscribeResult(NamedTuple):
    text: str
    telemetry: schemas.CohereTelemetry


class TranslateResult(NamedTuple):
    text: str
    telemetry: schemas.CohereTelemetry


class TranslateLinesResult(NamedTuple):
    """Line-aligned translations; an empty string marks a line the model dropped."""

    lines: list[str]
    telemetry: schemas.CohereTelemetry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """Best-effort conversion of SDK objects / pydantic models to JSON-safe data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):  # pydantic v2
        try:
            return _jsonable(value.model_dump())
        except Exception:
            pass
    if isinstance(value, (bytes, bytearray)):
        return hashlib.sha256(bytes(value)).hexdigest()
    if hasattr(value, "__dict__"):
        return _jsonable(vars(value))
    return repr(value)


def _usage_tokens(usage: Any) -> tuple[int | None, int | None]:
    """Extract (request_tokens, response_tokens) from a Cohere usage object."""
    if usage is None:
        return None, None
    tokens = getattr(usage, "tokens", None) or getattr(usage, "billed_units", None)
    if tokens is None:
        return None, None
    req = getattr(tokens, "input_tokens", None) or getattr(tokens, "prompt_tokens", None)
    resp = getattr(tokens, "output_tokens", None) or getattr(tokens, "completion_tokens", None)

    def _int(x: Any) -> int | None:
        if x is None:
            return None
        try:
            return int(x)
        except (TypeError, ValueError):
            return None

    return _int(req), _int(resp)


def _filter_content_text(content: Sequence[Any]) -> str:
    """Join text blocks ONLY (never index content[0])."""
    parts: list[str] = []
    for block in content or []:
        if getattr(block, "type", None) == "text":
            parts.append(getattr(block, "text", "") or "")
    return "".join(parts)


def _filter_content_thinking(content: Sequence[Any]) -> str:
    """Join thinking blocks only (thinking text lives in the ``thinking`` attr)."""
    parts: list[str] = []
    for block in content or []:
        if getattr(block, "type", None) == "thinking":
            parts.append(getattr(block, "thinking", None) or getattr(block, "text", "") or "")
    return "".join(parts)


def compact_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a Cohere-compatible self-contained JSON Schema.

    Cohere's structured-output validation supports only a subset of JSON
    Schema, so ``VoiceIntentPlan.model_json_schema()`` is passed through this
    before it reaches the API:

    - ``$ref``/``$defs`` are inlined and the non-standard pydantic
      ``discriminator`` object is dropped;
    - ``oneOf`` compositions are renamed to the supported ``anyOf``;
    - array item-count constraints (``minItems``/``maxItems``) are dropped;
    - every ``object`` node gets a non-empty ``required`` list (Cohere rejects
      objects with no required field), defaulting to all its properties.
    """

    defs = schema.get("$defs", {}) if isinstance(schema, dict) else {}
    drop_keys = (
        "discriminator", "$defs", "$id",
        "minItems", "maxItems", "minimum", "maximum",
        "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength", "multipleOf",
    )

    def resolve(node: Any, seen: frozenset[str]) -> Any:
        if isinstance(node, list):
            return [resolve(x, seen) for x in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref.split("#/$defs/", 1)[1]
            if name in defs and name not in seen:
                merged = {k: v for k, v in resolve(defs[name], seen | {name}).items() if k != "$id"}
                merged.update({k: resolve(v, seen) for k, v in node.items() if k != "$ref"})
                return merged
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key in drop_keys:
                continue
            out["anyOf" if key == "oneOf" else key] = resolve(value, seen)
        if out.get("type") == "object" and out.get("properties") and not out.get("required"):
            out["required"] = list(out["properties"].keys())
        return out

    return resolve(schema, frozenset())


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------


class _DiskCache:
    """JSON disk cache: files named <sha256>.json, never storing secrets."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.directory = None  # type: ignore[assignment]

    @staticmethod
    def make_key(model: str, purpose: str, params: Any) -> str:
        payload = json.dumps({"model": model, "purpose": purpose, "params": _jsonable(params)},
                            sort_keys=True, default=repr)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def path_for(self, key: str) -> Path | None:
        if self.directory is None:
            return None
        return self.directory / f"{key}.json"

    def get(self, key: str) -> Any | None:
        path = self.path_for(key)
        if path is None or not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data.get("result") if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError, ValueError):
            return None

    def put(self, key: str, model: str, purpose: str, result: Any) -> None:
        path = self.path_for(key)
        if path is None:
            return
        envelope = {
            "key": key,
            "model": model,
            "purpose": purpose,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "result": _jsonable(result),
        }
        tmp = path.with_suffix(".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(envelope, fh)
            os.replace(tmp, path)
        except (OSError, TypeError, ValueError):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def purge_secrets(self) -> None:
        """Defensive sweep: remove any cached entry whose text mentions the API key."""
        if self.directory is None:
            return
        for path in self.directory.glob("*.json"):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    text = fh.read()
                if _SECRET_KEY_PATTERN.search(text):
                    path.unlink(missing_ok=True)
            except OSError:
                continue


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class CohereService:
    """Single orchestrator for all 7 Cohere models used by Suraksha."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        if cache_dir is None:
            cache_dir = Path(__file__).resolve().parent / "cache"
        self.cache = _DiskCache(Path(cache_dir))
        self._client: ClientV2 | None = None
        self.telemetry_history: list[schemas.CohereTelemetry] = []

    # -- client ----------------------------------------------------------

    @property
    def client(self) -> ClientV2:
        """Lazily create the Cohere client. Raises a clear error when unconfigured."""
        if self._client is None:
            api_key = os.environ.get("CO_API_KEY")
            if not api_key:
                raise RuntimeError("CO_API_KEY is not set; cannot reach the Cohere API.")
            self._client = ClientV2(api_key=api_key)
        return self._client

    def is_configured(self) -> bool:
        return bool(os.environ.get("CO_API_KEY"))

    # -- retry + telemetry plumbing --------------------------------------

    def _retry(self, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` retrying HTTP 429 with exponential backoff, then re-raise."""
        last_error: Exception | None = None
        for attempt in range(_MAX_RETRIES):
            try:
                return fn()
            except cohere_errors.TooManyRequestsError as exc:
                last_error = exc
                if attempt == _MAX_RETRIES - 1:
                    raise
                delay = 2 ** attempt
                logger.warning("Cohere 429 (attempt %d); backing off %ds", attempt + 1, delay)
                time.sleep(delay)
        raise last_error  # pragma: no cover (defensive; loop always returns/raises)

    def _telemetry(
        self,
        model: str,
        purpose: str,
        started: float,
        usage: Any = None,
        *,
        cache_hit: bool = False,
        success: bool = True,
    ) -> schemas.CohereTelemetry:
        request_tokens, response_tokens = _usage_tokens(usage)
        record = schemas.CohereTelemetry(
            model=model,
            purpose=purpose,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            request_tokens=request_tokens,
            response_tokens=response_tokens,
            cache_hit=cache_hit,
            success=success,
        )
        self.telemetry_history.append(record)
        return record

    def _fail_telemetry(self, model: str, purpose: str, started: float) -> schemas.CohereTelemetry:
        return self._telemetry(model, purpose, started, None, cache_hit=False, success=False)

    @staticmethod
    def _check_strict(strict: bool, exc: Exception) -> None:
        if strict:
            raise exc

    # -- message assembly -------------------------------------------------

    @staticmethod
    def _messages_with_system(messages: Sequence[dict[str, Any]], system: str | None) -> list[dict[str, Any]]:
        """ClientV2.chat takes no ``system`` kwarg: inject a system message."""
        msgs = [dict(m) if isinstance(m, dict) else dict(m) for m in messages]
        if any(str(m.get("role", "")).lower() == "system" for m in msgs):
            return msgs
        sys_text = system or DEFAULT_CITATION_SYSTEM
        return [{"role": "system", "content": sys_text}, *msgs]

    # ------------------------------------------------------------------
    # 1. Chat with citations
    # ------------------------------------------------------------------

    def chat_with_citations(
        self,
        messages: Sequence[dict[str, Any]],
        documents: Sequence[dict[str, Any]],
        system: str | None = None,
        temperature: float = 0.2,
        force_refresh: bool = False,
        strict: bool = False,
    ) -> ChatResult:
        model, purpose = COHERE_CHAT_MODEL, "chat-with-citations"
        started = time.perf_counter()
        params = {
            "messages": _jsonable(messages),
            "documents": _jsonable(documents),
            "system": system or DEFAULT_CITATION_SYSTEM,
            "temperature": temperature,
        }
        key = self.cache.make_key(model, purpose, params)

        if not force_refresh:
            cached = self.cache.get(key)
            if cached is not None:
                citations = [schemas.CitationSpan(**c) for c in cached.get("citations", [])]
                return ChatResult(cached.get("answer", ""), citations,
                                  self._telemetry(model, purpose, started, cache_hit=True))

        try:
            res = self._retry(
                lambda: self.client.chat(
                    model=model,
                    messages=self._messages_with_system(messages, system),
                    documents=[dict(d) for d in documents],
                    temperature=temperature,
                )
            )
            answer = _filter_content_text(res.message.content)
            citations = self._parse_citations(res.message.citations)
            usage = getattr(res, "usage", None)
            telemetry = self._telemetry(model, purpose, started, usage)
            self.cache.put(key, model, purpose,
                           {"answer": answer, "citations": [c.model_dump() for c in citations]})
            return ChatResult(answer, citations, telemetry)
        except Exception as exc:  # never crash the API layer
            self._check_strict(strict, exc)
            return ChatResult("", [], self._fail_telemetry(model, purpose, started))

    @staticmethod
    def _parse_citations(raw_citations: Sequence[Any]) -> list[schemas.CitationSpan]:
        spans: list[schemas.CitationSpan] = []
        for cit in raw_citations or []:
            try:
                passage_id = "unknown"
                source_name = "unknown"
                for s in cit.sources or []:
                    passage_id = str(getattr(s, "id", None) or passage_id)
                    doc = getattr(s, "document", None)
                    if isinstance(doc, dict):
                        source_name = str(doc.get("source", source_name))
                    break
                spans.append(
                    schemas.CitationSpan(
                        start=int(getattr(cit, "start", 0) or 0),
                        end=int(getattr(cit, "end", 0) or 0),
                        text=str(getattr(cit, "text", "") or ""),
                        passage_id=passage_id,
                        source=source_name,
                    )
                )
            except Exception:
                continue
        return spans

    # ------------------------------------------------------------------
    # 2. Fast thinking chat
    # ------------------------------------------------------------------

    def fast_chat(
        self,
        messages: Sequence[dict[str, Any]],
        system: str | None = None,
        force_refresh: bool = False,
        strict: bool = False,
    ) -> FastChatResult:
        model, purpose = COHERE_FAST_CHAT_MODEL, "fast-chat"
        started = time.perf_counter()
        params = {"messages": _jsonable(messages), "system": system}
        key = self.cache.make_key(model, purpose, params)

        if not force_refresh:
            cached = self.cache.get(key)
            if cached is not None:
                return FastChatResult(cached.get("text", ""), cached.get("thinking", ""),
                                      self._telemetry(model, purpose, started, cache_hit=True))

        try:
            res = self._retry(
                lambda: self.client.chat(
                    model=model,
                    messages=self._messages_with_system(
                        messages, system or "You are a fast clinical drafting assistant. Be concise."
                    ),
                )
            )
            text = _filter_content_text(res.message.content)
            thinking = _filter_content_thinking(res.message.content)
            telemetry = self._telemetry(model, purpose, started, getattr(res, "usage", None))
            self.cache.put(key, model, purpose, {"text": text, "thinking": thinking})
            return FastChatResult(text, thinking, telemetry)
        except Exception as exc:
            self._check_strict(strict, exc)
            return FastChatResult("", "", self._fail_telemetry(model, purpose, started))

    # ------------------------------------------------------------------
    # 3. Embeddings
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_float_embeddings(embeddings: Any) -> list[list[float]]:
        vectors = getattr(embeddings, "float_", None)
        if vectors is None:
            try:  # dict-style access on other SDK builds
                vectors = embeddings["float"]
            except (TypeError, KeyError, IndexError):
                vectors = None
        if vectors is None:
            raise ValueError("No float embeddings in response.")
        return [[float(x) for x in vec] for vec in vectors]

    def embed_documents(
        self,
        texts: Sequence[str],
        force_refresh: bool = False,
        strict: bool = False,
    ) -> EmbedDocumentsResult:
        """Batch embedding of guideline passages (index-time; not disk-cached)."""
        model, purpose = COHERE_EMBED_MODEL, "embed-documents"
        started = time.perf_counter()
        try:
            res = self._retry(
                lambda: self.client.embed(
                    model=model,
                    input_type="search_document",
                    texts=list(texts),
                    embedding_types=["float"],
                )
            )
            vectors = self._extract_float_embeddings(res.embeddings)
            return EmbedDocumentsResult(
                vectors, self._telemetry(model, purpose, started, getattr(res, "usage", None))
            )
        except Exception as exc:
            self._check_strict(strict, exc)
            return EmbedDocumentsResult([], self._fail_telemetry(model, purpose, started))

    def embed_query(
        self,
        text: str,
        force_refresh: bool = False,
        strict: bool = False,
    ) -> EmbedQueryResult:
        model, purpose = COHERE_EMBED_MODEL, "embed-query"
        started = time.perf_counter()
        key = self.cache.make_key(model, purpose, {"text": text})

        if not force_refresh:
            cached = self.cache.get(key)
            if cached is not None:
                return EmbedQueryResult(cached, self._telemetry(model, purpose, started, cache_hit=True))

        try:
            res = self._retry(
                lambda: self.client.embed(
                    model=model,
                    input_type="search_query",
                    texts=[text],
                    embedding_types=["float"],
                )
            )
            vector = self._extract_float_embeddings(res.embeddings)[0]
            telemetry = self._telemetry(model, purpose, started, getattr(res, "usage", None))
            self.cache.put(key, model, purpose, vector)
            return EmbedQueryResult(vector, telemetry)
        except Exception as exc:
            self._check_strict(strict, exc)
            return EmbedQueryResult([], self._fail_telemetry(model, purpose, started))

    # ------------------------------------------------------------------
    # 4. Rerank
    # ------------------------------------------------------------------

    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_n: int,
        force_refresh: bool = False,
        strict: bool = False,
    ) -> RerankResult:
        model, purpose = COHERE_RERANK_MODEL, "rerank"
        started = time.perf_counter()
        params = {"query": query, "documents": _jsonable(documents), "top_n": top_n}
        key = self.cache.make_key(model, purpose, params)

        if not force_refresh:
            cached = self.cache.get(key)
            if cached is not None:
                return RerankResult(cached, self._telemetry(model, purpose, started, cache_hit=True))

        try:
            res = self._retry(
                lambda: self.client.rerank(
                    model=model,
                    query=query,
                    documents=list(documents),
                    top_n=top_n,
                )
            )
            items: list[dict[str, Any]] = []
            for r in res.results or []:
                idx = getattr(r, "index", None)
                score = getattr(r, "relevance_score", None)
                doc = documents[idx] if isinstance(idx, int) and 0 <= idx < len(documents) else None
                items.append({"index": idx, "relevance_score": score, "document": doc})
            telemetry = self._telemetry(model, purpose, started, getattr(res, "usage", None))
            self.cache.put(key, model, purpose, items)
            return RerankResult(items, telemetry)
        except Exception as exc:
            self._check_strict(strict, exc)
            return RerankResult([], self._fail_telemetry(model, purpose, started))

    # ------------------------------------------------------------------
    # 4b. Clinical driver re-ranking (rerank-drivers endpoint)
    # ------------------------------------------------------------------

    def rerank_drivers(
        self,
        case_id: str | None,
        lens: str,
        query: str,
        documents: Sequence[str],
        features: Sequence[str],
        force_refresh: bool = False,
        strict: bool = False,
    ) -> DriverRerankResult:
        """Re-rank clinical risk drivers against a lens query.

        ``documents`` are the rich per-driver clinical texts (same order as the
        drivers); ``features`` are ``"<feature>=<value>"`` identity strings used
        for the cache key, so a driver change invalidates the entry. The cache
        key is built from case_id + lens + query + driver features, per the
        workspace contract. Returns relevance scores aligned with ``documents``
        (0.0 for any driver the model did not score).
        """

        model, purpose = COHERE_RERANK_MODEL, "rerank-drivers"
        started = time.perf_counter()
        docs = [str(d) for d in documents]
        params = {
            "case_id": case_id,
            "lens": lens,
            "query": query,
            "features": [str(f) for f in features],
        }
        key = self.cache.make_key(model, purpose, params)

        if not force_refresh:
            cached = self.cache.get(key)
            if cached is not None and len(cached) == len(docs):
                return DriverRerankResult(
                    [float(s) for s in cached],
                    self._telemetry(model, purpose, started, cache_hit=True),
                )

        try:
            res = self._retry(
                lambda: self.client.rerank(
                    model=model,
                    query=query,
                    documents=docs,
                    top_n=len(docs),
                )
            )
            scores = [0.0] * len(docs)
            for r in res.results or []:
                idx = getattr(r, "index", None)
                if isinstance(idx, int) and 0 <= idx < len(docs):
                    scores[idx] = float(getattr(r, "relevance_score", 0.0) or 0.0)
            telemetry = self._telemetry(model, purpose, started, getattr(res, "usage", None))
            self.cache.put(key, model, purpose, scores)
            return DriverRerankResult(scores, telemetry)
        except Exception as exc:
            self._check_strict(strict, exc)
            return DriverRerankResult([], self._fail_telemetry(model, purpose, started))

    # ------------------------------------------------------------------
    # 4c. Voice intent routing (structured command-a-plus JSON plan)
    # ------------------------------------------------------------------

    VOICE_INTENT_SYSTEM = (
        "You are the voice-command intent router for Suraksha, an inpatient hypoglycemia "
        "clinical decision support workstation. Convert the physician's bedside dictation "
        "into the exact JSON plan schema provided. Rules: hold/stop/reduce medication orders "
        "map to set_interventions (glargine doses are integers in units/day); requests to "
        "re-rank or prioritize risk drivers map to set_driver_lens (lens shap, modifiable, "
        "renal, overnight, or custom plus a query - when the request names one of renal, "
        "modifiable, overnight or shap, use that lens directly instead of custom); switching to the patient discharge card "
        "or back to the workstation maps to switch_view (include language en/hi/pa/gu/fr "
        "only when a language is explicitly requested); opening the reasoning audit trace "
        "or a specific tab maps to open_drawer (tab thinking, rerank, parse, voice, note); "
        "any clinical question maps to ask_clinical with the verbatim question; requests to "
        "view another patient map to switch_case (case_id gupta, patel, chen). Emit only "
        "clinically safe, verbatim-faithful actions - never invent medication changes the "
        "physician did not say. Return only the JSON object."
    )

    def route_voice_intent(
        self,
        transcript: str,
        case_id: str | None = None,
        force_refresh: bool = False,
        strict: bool = False,
    ) -> VoiceIntentResult:
        """Route one transcript to a structured ``VoiceIntentPlan`` via
        ``command-a-plus-05-2026`` structured outputs, with disk caching and
        graceful failure (``plan=None``) when the API is unavailable."""

        model, purpose = COHERE_CHAT_MODEL, "voice-intent-route"
        started = time.perf_counter()
        params = {
            "transcript": transcript,
            "case_id": case_id,
            # Bump when VOICE_INTENT_SYSTEM or VoiceIntentPlan changes so stale
            # cached plans can never shadow a router/prompt update.
            "router_version": "v2",
        }
        key = self.cache.make_key(model, purpose, params)

        if not force_refresh:
            cached = self.cache.get(key)
            if cached is not None:
                return VoiceIntentResult(cached, self._telemetry(model, purpose, started, cache_hit=True))

        try:
            from cohere.types import JsonObjectResponseFormatV2

            schema = compact_json_schema(schemas.VoiceIntentPlan.model_json_schema())
            response_format = JsonObjectResponseFormatV2(type="json_object", json_schema=schema)
        except Exception:
            response_format = None  # typed schema wrapper unavailable: plain chat below

        try:
            chat_kwargs: dict[str, Any] = {}
            if response_format is not None:
                chat_kwargs["response_format"] = response_format
            res = self._retry(
                lambda: self.client.chat(
                    model=model,
                    messages=[
                        {"role": "system", "content": self.VOICE_INTENT_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                f"Current case: {case_id or 'unknown'}.\n"
                                f"Transcript: \"{transcript}\""
                            ),
                        },
                    ],
                    temperature=0.1,
                    **chat_kwargs,
                )
            )
            text = _filter_content_text(res.message.content).strip()
            if text.startswith("```"):  # tolerate a fenced reply
                text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
            plan = schemas.VoiceIntentPlan.model_validate(json.loads(text))
            payload = plan.model_dump(mode="json")
            telemetry = self._telemetry(model, purpose, started, getattr(res, "usage", None))
            self.cache.put(key, model, purpose, payload)
            return VoiceIntentResult(payload, telemetry)
        except Exception as exc:
            self._check_strict(strict, exc)
            return VoiceIntentResult(None, self._fail_telemetry(model, purpose, started))

    # ------------------------------------------------------------------
    # 5. Parse (image/document -> markdown)
    # ------------------------------------------------------------------

    def parse_document(
        self,
        image_bytes: bytes,
        force_refresh: bool = False,
        strict: bool = False,
    ) -> ParseResult:
        model, purpose = COHERE_PARSE_MODEL, "parse"
        started = time.perf_counter()
        params = {"image_sha256": hashlib.sha256(image_bytes).hexdigest(), "bytes": len(image_bytes)}
        key = self.cache.make_key(model, purpose, params)

        if not force_refresh:
            cached = self.cache.get(key)
            if cached is not None:
                return ParseResult(str(cached), self._telemetry(model, purpose, started, cache_hit=True))

        try:
            b64 = base64.b64encode(image_bytes).decode()
            if image_bytes.startswith(b"\xff\xd8\xff"):
                mime = "image/jpeg"
            elif image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
                mime = "image/webp"
            elif image_bytes.startswith(b"GIF8"):
                mime = "image/gif"
            else:
                mime = "image/png"
            res = self._retry(
                lambda: self.client.parse(
                    model=model,
                    document={"type": "image_url", "image_url": f"data:{mime};base64," + b64},
                    output_format="markdown",
                )
            )
            markdown = self._extract_markdown(res)
            telemetry = self._telemetry(model, purpose, started, getattr(res, "usage", None))
            self.cache.put(key, model, purpose, markdown)
            return ParseResult(markdown, telemetry)
        except Exception as exc:
            self._check_strict(strict, exc)
            return ParseResult("", self._fail_telemetry(model, purpose, started))

    @staticmethod
    def _extract_markdown(res: Any) -> str:
        pages = getattr(res, "pages", None) or getattr(getattr(res, "document", None), "pages", None) or []
        for page in pages or []:
            md = getattr(page, "markdown", None)
            content = getattr(md, "content", None)
            if isinstance(content, str) and content:
                return content
        md = getattr(res, "markdown", None)
        content = getattr(md, "content", None)
        return content if isinstance(content, str) else ""

    # ------------------------------------------------------------------
    # 6. Transcribe (audio -> text)
    # ------------------------------------------------------------------

    @staticmethod
    def _sniff_audio_type(audio_bytes: bytes) -> tuple[str, str]:
        """Return (mime_type, extension) for common audio magics (default: wav)."""
        head = audio_bytes[:12]
        if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
            return "audio/wav", "wav"
        if head.startswith(b"fLaC"):
            return "audio/flac", "flac"
        if head.startswith(b"OggS"):
            return "audio/ogg", "ogg"
        # EBML magic: WebM / Matroska (Chrome MediaRecorder records audio/webm).
        if head.startswith(b"\x1a\x45\xdf\xa3"):
            return "audio/webm", "webm"
        if head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
            return "audio/mpeg", "mp3"
        if head.startswith(b"MP4") or head[4:8] == b"ftyp":
            return "audio/mp4", "m4a"
        return "audio/wav", "wav"

    @staticmethod
    def _transcode_to_wav(audio_bytes: bytes, ext: str) -> bytes | None:
        """Best-effort ffmpeg transcode to 16 kHz mono WAV.

        Chrome's ``MediaRecorder`` produces WebM/Opus (and some browsers Ogg),
        which ``cohere-transcribe-03-2026`` handles unreliably. When ``ffmpeg``
        is on PATH we normalise the container first; otherwise (or on any
        failure/timeout) the caller keeps the original bytes.
        """

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return None
        try:
            with tempfile.TemporaryDirectory(prefix="suraksha-audio-") as tmp:
                tmp_dir = Path(tmp)
                src = tmp_dir / f"input.{ext or 'webm'}"
                dst = tmp_dir / "output.wav"
                src.write_bytes(audio_bytes)
                proc = subprocess.run(
                    [
                        ffmpeg, "-y", "-i", str(src),
                        "-ar", "16000", "-ac", "1", "-f", "wav", str(dst),
                    ],
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
                if proc.returncode != 0 or not dst.is_file():
                    return None
                wav_bytes = dst.read_bytes()
                return wav_bytes if len(wav_bytes) > 44 else None
        except Exception as exc:  # timeout, missing binary, corrupt container
            logger.debug("ffmpeg transcode skipped (%s)", exc)
            return None

    @classmethod
    def _audio_file_arg(cls, source: str | os.PathLike[str] | bytes, audio_bytes: bytes) -> Any:
        """Build the SDK ``file`` argument with an explicit filename + content type.

        The multipart upload needs a filename to infer the audio content type;
        a bare ``BytesIO`` is rejected by the API.
        """
        mime, ext = cls._sniff_audio_type(audio_bytes)
        if isinstance(source, (str, os.PathLike)):
            filename = os.path.basename(str(source)) or f"audio.{ext}"
            if not filename.lower().endswith(f".{ext}"):
                # Bytes were transcoded (e.g. webm -> wav): the original name
                # would mislabel the multipart upload.
                filename = f"audio.{ext}"
        else:
            filename = f"audio.{ext}"
        return (filename, io.BytesIO(audio_bytes), mime)

    def transcribe(
        self,
        path_or_bytes: str | os.PathLike[str] | bytes,
        language: str = "en",
        force_refresh: bool = False,
        strict: bool = False,
    ) -> TranscribeResult:
        model, purpose = COHERE_TRANSCRIBE_MODEL, "transcribe"
        started = time.perf_counter()

        audio_bytes = b""
        try:
            if isinstance(path_or_bytes, (str, os.PathLike)):
                with open(path_or_bytes, "rb") as fh:
                    audio_bytes = fh.read()
            else:
                audio_bytes = bytes(path_or_bytes)
        except OSError as exc:
            self._check_strict(strict, exc)
            return TranscribeResult("", self._fail_telemetry(model, purpose, started))

        _mime, _audio_ext = self._sniff_audio_type(audio_bytes)
        params: dict[str, Any] = {
            "audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
            "language": language,
        }
        if _audio_ext in {"webm", "ogg"}:
            # Container normalisation changes what reaches the API, so it is
            # part of the key; WAV/MP3 keys stay exactly as before.
            params["pipeline"] = (
                "ffmpeg-16k-mono-wav-v1" if shutil.which("ffmpeg") else "raw-browser-container"
            )
        key = self.cache.make_key(model, purpose, params)

        if not force_refresh:
            cached = self.cache.get(key)
            if cached is not None:
                return TranscribeResult(str(cached), self._telemetry(model, purpose, started, cache_hit=True))

        # Normalise browser containers (WebM/Opus from Chrome MediaRecorder,
        # Ogg from Firefox) before upload so live mic dictation is reliable.
        if _audio_ext in {"webm", "ogg"}:
            transcoded = self._transcode_to_wav(audio_bytes, _audio_ext)
            if transcoded:
                audio_bytes = transcoded

        try:
            file_arg = self._audio_file_arg(path_or_bytes, audio_bytes)
            res = self._retry(
                lambda: self.client.audio.transcriptions.create(
                    model=model,
                    language=language,
                    file=file_arg,
                )
            )
            text = str(getattr(res, "text", "") or "")
            telemetry = self._telemetry(model, purpose, started, getattr(res, "usage", None))
            self.cache.put(key, model, purpose, text)
            return TranscribeResult(text, telemetry)
        except Exception as exc:
            self._check_strict(strict, exc)
            return TranscribeResult("", self._fail_telemetry(model, purpose, started))

    # ------------------------------------------------------------------
    # 7. Translate
    # ------------------------------------------------------------------

    def translate(
        self,
        text: str,
        target_language: str,
        force_refresh: bool = False,
        strict: bool = False,
    ) -> TranslateResult:
        model, purpose = COHERE_TRANSLATE_MODEL, "translate"
        started = time.perf_counter()
        lang = target_language.strip().lower()
        lang_name = TRANSLATE_LANGUAGES.get(lang, target_language)
        prompt = (
            f"Translate the following patient-facing medical text into {lang_name} ({lang}). "
            "Keep it plain-language and clinically safe. Output only the translation.\n\n" + text
        )
        params = {"text": text, "target_language": lang}
        key = self.cache.make_key(model, purpose, params)

        if not force_refresh:
            cached = self.cache.get(key)
            if cached is not None:
                return TranslateResult(str(cached), self._telemetry(model, purpose, started, cache_hit=True))

        try:
            res = self._retry(
                lambda: self.client.chat(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                )
            )
            out = _filter_content_text(res.message.content)
            telemetry = self._telemetry(model, purpose, started, getattr(res, "usage", None))
            self.cache.put(key, model, purpose, out)
            return TranslateResult(out, telemetry)
        except Exception as exc:
            self._check_strict(strict, exc)
            return TranslateResult("", self._fail_telemetry(model, purpose, started))

    @staticmethod
    def _parse_numbered_lines(raw: str, expected: int) -> list[str]:
        """Parse ``1| text`` style model output back into ``expected`` slots.

        Continuation lines (the model occasionally wraps long translations) are
        appended to the previous slot; missing slots come back as ``""`` so the
        caller can fall back to a deterministic localized template.
        """

        slots: list[str] = [""] * expected
        current: int | None = None
        marker = r"^\s*(\d{1,3})\s*(?:[|｜]\s*|[.):]\s+)(.+)$"
        for line in (raw or "").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            match = re.match(marker, stripped)
            if match:
                idx = int(match.group(1)) - 1
                if 0 <= idx < expected:
                    slots[idx] = match.group(2).strip()
                    current = idx
                    continue
            if current is not None and not re.match(r"^\s*\d{1,3}\s*(?:[|｜]|[.):]\s)", stripped):
                slots[current] = (slots[current] + " " + stripped).strip()
        return slots

    def translate_batch(
        self,
        texts: Sequence[str],
        target_language: str,
        force_refresh: bool = False,
        strict: bool = False,
    ) -> TranslateLinesResult:
        """Translate many short strings in ONE cached ``north-small-translate`` call.

        The prompt numbers every line (``1| ...``) and asks the model to keep the
        numbering, so a single call localizes the whole dynamic part of the
        discharge card. Parsing is line-by-line and tolerant of wrapping; slots
        the model drops return as ``""`` for deterministic template fallback.
        """

        model, purpose = COHERE_TRANSLATE_MODEL, "translate-lines"
        started = time.perf_counter()
        lang = target_language.strip().lower()
        lang_name = TRANSLATE_LANGUAGES.get(lang, target_language)
        clean = [str(t).replace("\n", " ").strip() for t in texts]
        batch = "\n".join(f"{i}| {t}" for i, t in enumerate(clean, start=1))
        params = {"text": batch, "target_language": lang, "format": "numbered-lines-v1"}
        key = self.cache.make_key(model, purpose, params)

        if not force_refresh:
            cached = self.cache.get(key)
            if cached is not None:
                lines = self._parse_numbered_lines(str(cached), len(clean))
                return TranslateLinesResult(lines, self._telemetry(model, purpose, started, cache_hit=True))

        prompt = (
            f"Translate each numbered line below into {lang_name} ({lang}). "
            "These are patient-facing hospital discharge-card sentences: plain language, "
            "clinically safe, natural phrasing. Keep the line numbers and the '|' separator "
            "exactly as given and translate only the text after '|'. Keep drug names "
            "recognisable and keep numbers/units (mmol/L, g, mL) unchanged. "
            f"Return exactly {len(clean)} lines, no commentary.\n\n" + batch
        )
        try:
            res = self._retry(
                lambda: self.client.chat(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                )
            )
            raw = _filter_content_text(res.message.content)
            telemetry = self._telemetry(model, purpose, started, getattr(res, "usage", None))
            self.cache.put(key, model, purpose, raw)
            return TranslateLinesResult(self._parse_numbered_lines(raw, len(clean)), telemetry)
        except Exception as exc:
            self._check_strict(strict, exc)
            return TranslateLinesResult([""] * len(clean), self._fail_telemetry(model, purpose, started))

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------

    def health_check(self, force_refresh: bool = False) -> dict[str, Any]:
        """Live-probe all 7 models; used by ``/api/health``."""
        report: dict[str, Any] = {
            "configured": self.is_configured(),
            "models": {},
        }

        def probe(role: str, model: str, fn: Callable[[], Any]) -> None:
            started = time.perf_counter()
            try:
                fn()
                report["models"][role] = {
                    "model": model, "ok": True,
                    "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                }
            except Exception as exc:
                report["models"][role] = {"model": model, "ok": False, "error": f"{type(exc).__name__}: {exc}"}

        tiny_png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
        probe("chat", COHERE_CHAT_MODEL, lambda: self.client.chat(
            model=COHERE_CHAT_MODEL,
            messages=[{"role": "user", "content": "Reply with OK."}],
            max_tokens=32,
        ))
        probe("fast_chat", COHERE_FAST_CHAT_MODEL, lambda: self.client.chat(
            model=COHERE_FAST_CHAT_MODEL,
            messages=[{"role": "user", "content": "Reply with OK."}],
            max_tokens=32,
        ))
        probe("embed", COHERE_EMBED_MODEL, lambda: self.client.embed(
            model=COHERE_EMBED_MODEL, input_type="search_query", texts=["ping"], embedding_types=["float"]
        ))
        probe("rerank", COHERE_RERANK_MODEL, lambda: self.client.rerank(
            model=COHERE_RERANK_MODEL, query="ping", documents=["pong", "ping"], top_n=1
        ))
        probe("parse", COHERE_PARSE_MODEL, lambda: self.client.parse(
            model=COHERE_PARSE_MODEL,
            document={"type": "image_url",
                      "image_url": "data:image/png;base64," + base64.b64encode(tiny_png).decode()},
            output_format="markdown",
        ))
        probe("translate", COHERE_TRANSLATE_MODEL, lambda: self.client.chat(
            model=COHERE_TRANSLATE_MODEL,
            messages=[{"role": "user",
                        "content": "Translate the following patient-facing medical text into French (fr). "
                                   "Keep it plain-language and clinically safe. Output only the translation.\n\nOK"}],
        ))
        probe("transcribe", COHERE_TRANSCRIBE_MODEL, lambda: self.client.audio.transcriptions.create(
            model=COHERE_TRANSCRIBE_MODEL, language="en",
            file=("silence.wav", self._silence_wav(), "audio/wav"),
        ))
        report["ok"] = bool(report["configured"]) and all(m["ok"] for m in report["models"].values())
        return report

    @staticmethod
    def _silence_wav(duration_s: float = 0.25, rate: int = 8000) -> io.BytesIO:
        """A minimal valid silent WAV for transcribe health probes."""
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(b"\x00\x00" * int(rate * duration_s))
        buf.seek(0)
        return buf


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

cohere_service = CohereService()


def get_cohere_service() -> CohereService:
    """Return the module-level :class:`CohereService` singleton."""
    return cohere_service
