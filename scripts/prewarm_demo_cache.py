#!/usr/bin/env python3
"""Pre-warm the GlycoBridge demo disk cache so tomorrow's live demo has zero
cold Cohere calls.

Every live Cohere-backed call of the 5-act guided demo is exercised through the
real code paths (``fastapi.testclient.TestClient`` against
``app.backend.main:app``), so the entries land in the same on-disk cache
(``app/backend/cache/``) the uvicorn server reads from. No server is started
and port 8000 is never touched.

Cache-first: each call is checked against the disk cache before it runs. A call
whose recorded cache keys are all present is skipped outright (repeat runs take
seconds and make zero API calls); a cache hit inside the endpoint never reaches
the Cohere API either. ZERO PHI: synthetic teaching cases only.

Usage::

    .venv/bin/python scripts/prewarm_demo_cache.py
    .venv/bin/python scripts/prewarm_demo_cache.py --case mrs-gupta
    .venv/bin/python scripts/prewarm_demo_cache.py --languages en,hi,pa,gu,fr
    .venv/bin/python scripts/prewarm_demo_cache.py --dry-run

Exit codes: 0 = every call warm/cached, 1 = at least one failed, 3 = no
``CO_API_KEY`` (offline; nothing was attempted).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(REPO_ROOT / ".env")

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_OFFLINE = 3

MAX_RETRIES = 5  # 1s, 2s, 4s, 8s, 16s backoff between attempts
BACKOFF_CAP_S = 60.0

LENSES = ("shap", "modifiable", "renal", "overnight")
ALL_LANGUAGES = ("en", "hi", "pa", "gu", "fr")

# The standard demo lever set from the Bedside Orders act (Canadian SI units).
LEVERS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("hold-metformin", {"hold_metformin": True}),
    ("hold-empagliflozin", {"hold_empagliflozin": True}),
    ("glargine-8u", {"glargine_units": 8.0}),
    ("q4h-poct", {"q4h_poct_monitoring": True}),
)

# Three likely judge questions, answered against the current case context.
JUDGE_QUESTIONS = (
    "Why is a 4.3 mmol/L admission glucose still dangerous for this patient?",
    "Should we hold metformin and empagliflozin at an eGFR of 19 mL/min/1.73m2?",
    "How should basal insulin be adjusted overnight to prevent a 3 a.m. hypoglycemia?",
)


# ---------------------------------------------------------------------------
# Disk-cache instrumentation (records what each endpoint actually looked up)
# ---------------------------------------------------------------------------

_PROBE: dict[str, Any] = {"active": False, "hits": 0, "misses": 0, "writes": 0, "keys": []}


def _reset_probe() -> None:
    _PROBE.update(active=True, hits=0, misses=0, writes=0, keys=[])


def _install_probe() -> None:
    from app.backend.cohere_service import _DiskCache

    orig_get = _DiskCache.get
    orig_put = _DiskCache.put

    def probed_get(self, key):  # type: ignore[no-untyped-def]
        value = orig_get(self, key)
        if _PROBE["active"]:
            _PROBE["keys"].append(key)
            if value is None:
                _PROBE["misses"] += 1
            else:
                _PROBE["hits"] += 1
        return value

    def probed_put(self, key, model, purpose, result):  # type: ignore[no-untyped-def]
        if _PROBE["active"]:
            _PROBE["writes"] += 1
        return orig_put(self, key, model, purpose, result)

    _DiskCache.get = probed_get  # type: ignore[method-assign]
    _DiskCache.put = probed_put  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass
class CallSpec:
    """One endpoint invocation that must be warm before the demo."""

    name: str
    method: str
    path: str
    json_body: dict[str, Any] | None = None
    params: dict[str, Any] | None = None
    expect_cohere: bool = True
    language: str | None = None


@dataclass
class CallResult:
    name: str
    status: str  # warm | cached | failed
    detail: str
    hits: int = 0
    misses: int = 0
    writes: int = 0
    seconds: float = 0.0


def build_plan(cases: Iterable[str], languages: Iterable[str]) -> list[CallSpec]:
    plan: list[CallSpec] = []
    for case in cases:
        plan.append(CallSpec(f"analyze-note[{case}]", "post", "/api/analyze-note", {"case_id": case}))
        for lens in LENSES:
            plan.append(
                CallSpec(
                    f"rerank-drivers[{case}:{lens}]",
                    "post",
                    "/api/rerank-drivers",
                    {"case_id": case, "lens": lens},
                )
            )
        for lever, payload in LEVERS:
            plan.append(
                CallSpec(
                    f"counterfactual[{case}:{lever}]",
                    "post",
                    "/api/counterfactual",
                    {"case_id": case, "interventions": payload, "synthesize_rationale": True},
                )
            )
        for lang in languages:
            plan.append(
                CallSpec(
                    f"translate-discharge[{case}:{lang}]",
                    "post",
                    "/api/translate-discharge",
                    {"case_id": case, "language": lang},
                    expect_cohere=lang != "en",
                    language=lang,
                )
            )
        plan.append(CallSpec(f"reasoning-audit[{case}]", "post", "/api/reasoning-audit", {"case_id": case}))
        for idx, question in enumerate(JUDGE_QUESTIONS, start=1):
            plan.append(
                CallSpec(
                    f"ask-clinical[{case}:q{idx}]",
                    "post",
                    "/api/ask-clinical",
                    {"case_id": case, "question": question},
                )
            )
    plan.append(CallSpec("parse-sample-slip", "post", "/api/parse-sample-slip"))
    plan.append(CallSpec("transcribe-sample[en]", "post", "/api/transcribe-sample", {"language": "en"}))
    return plan


# ---------------------------------------------------------------------------
# Degradation detection + retry
# ---------------------------------------------------------------------------


def _telemetry_rows(payload: Any) -> Iterable[dict[str, Any]]:
    if not isinstance(payload, dict):
        return
    for key in ("cohere_telemetry", "patient_card_telemetry", "transcribe_telemetry"):
        rows = payload.get(key)
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    yield row
    synthesis = payload.get("physician_synthesis")
    if isinstance(synthesis, dict):
        for row in synthesis.get("cohere_telemetry") or []:
            if isinstance(row, dict):
                yield row


def _degradation_reason(payload: Any, spec: CallSpec) -> str | None:
    """Why this response did not reach Cohere (None = the call really ran)."""

    if not isinstance(payload, dict):
        return "response was not a JSON object"
    if payload.get("mode") == "fallback":
        return "endpoint returned deterministic fallback mode"
    for row in _telemetry_rows(payload):
        if row.get("success") is False:
            return f"{row.get('purpose', 'cohere')} call failed"
    if spec.language and spec.language != "en" and not payload.get("translated_text"):
        return "empty translation"
    return None


def _execute(client, spec: CallSpec) -> CallResult:
    started = time.perf_counter()
    last_detail = "not attempted"

    for attempt in range(MAX_RETRIES):
        _reset_probe()
        response = None
        try:
            if spec.method == "get":
                response = client.get(spec.path, params=spec.params)
            else:
                response = client.post(spec.path, json=spec.json_body)
        except Exception as exc:  # network/transport problems surface here
            last_detail = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 429:
                last_detail = "HTTP 429 (rate limited)"
            elif response.status_code >= 400:
                return CallResult(
                    spec.name,
                    "failed",
                    f"HTTP {response.status_code}: {response.text[:160]}",
                    seconds=time.perf_counter() - started,
                )
            else:
                try:
                    payload = response.json()
                except ValueError:
                    last_detail = "response body was not JSON"
                else:
                    reason = _degradation_reason(payload, spec)
                    if reason is None:
                        hits, misses = _PROBE["hits"], _PROBE["misses"]
                        if not spec.expect_cohere:
                            status, detail = "cached", "no Cohere call needed (passthrough)"
                        elif misses:
                            status, detail = "warm", f"{misses} live call(s) cached, {hits} hit(s)"
                        elif hits:
                            status, detail = "cached", f"{hits} cache hit(s)"
                        else:
                            status, detail = "failed", "no Cohere call observed"
                        return CallResult(
                            spec.name,
                            status,
                            detail,
                            hits=hits,
                            misses=misses,
                            writes=_PROBE["writes"],
                            seconds=time.perf_counter() - started,
                        )
                    last_detail = reason

        if attempt < MAX_RETRIES - 1:
            delay = min(BACKOFF_CAP_S, float(2**attempt))
            print(f"    retry {attempt + 1}/{MAX_RETRIES - 1} in {delay:g}s ({last_detail})")
            time.sleep(delay)

    return CallResult(
        spec.name, "failed", f"{last_detail} (after {MAX_RETRIES} attempts)",
        seconds=time.perf_counter() - started,
    )


# ---------------------------------------------------------------------------
# Skip-if-cached state (dotfile inside the cache dir; never read by the service)
# ---------------------------------------------------------------------------


def _source_signature() -> str:
    digest = hashlib.sha256()
    for rel in (
        "app/backend/main.py",
        "app/backend/cohere_service.py",
        "app/backend/guidelines_rag.py",
        "app/backend/schemas.py",
        "app/backend/stage1_engine.py",
        "app/backend/synthetic_cases.py",
    ):
        path = REPO_ROOT / rel
        try:
            digest.update(path.read_bytes())
        except OSError:
            digest.update(rel.encode())
    return digest.hexdigest()


def _load_state(path: Path, signature: str) -> dict[str, list[str]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("signature") != signature:
        return {}
    calls = raw.get("calls")
    if not isinstance(calls, dict):
        return {}
    return {
        name: [str(k) for k in keys]
        for name, keys in calls.items()
        if isinstance(keys, list) and keys
    }


def _save_state(path: Path, signature: str, calls: dict[str, list[str]]) -> None:
    try:
        path.write_text(
            json.dumps({"signature": signature, "calls": calls}, indent=1, sort_keys=True),
            encoding="utf-8",
        )
    except OSError:
        pass  # never fail the warm-up because of bookkeeping


def _cache_count(directory: Path) -> int:
    try:
        return sum(1 for _ in directory.glob("*.json"))
    except OSError:
        return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _parse_languages(raw: str) -> list[str]:
    langs = [part.strip().lower() for part in raw.split(",") if part.strip()]
    bad = [lang for lang in langs if lang not in ALL_LANGUAGES]
    if bad:
        raise SystemExit(f"unknown language(s): {', '.join(bad)} (allowed: {', '.join(ALL_LANGUAGES)})")
    return langs or list(ALL_LANGUAGES)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--case",
        choices=["mrs-gupta", "mr-patel", "all"],
        default="all",
        help="which synthetic demo case(s) to warm (default: all)",
    )
    parser.add_argument(
        "--languages",
        default=",".join(ALL_LANGUAGES),
        help="comma-separated discharge languages (default: en,hi,pa,gu,fr)",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the plan without calling anything")
    args = parser.parse_args(argv)

    languages = _parse_languages(args.languages)
    cases = ["mrs-gupta", "mr-patel"] if args.case == "all" else [args.case]
    plan = build_plan(cases, languages)

    print(f"GlycoBridge demo cache pre-warm — cases: {', '.join(cases)} | languages: {', '.join(languages)}")
    print(f"Planned calls: {len(plan)}")

    if args.dry_run:
        for spec in plan:
            body = json.dumps(spec.json_body, sort_keys=True) if spec.json_body else ""
            print(f"  [dry-run] {spec.name:<38} {spec.method.upper():<4} {spec.path} {body}")
        return EXIT_OK

    if not os.environ.get("CO_API_KEY"):
        print(
            "OFFLINE: CO_API_KEY is not set (checked the environment and .env), so no Cohere call "
            "can be warmed. Nothing was attempted; the demo would run in deterministic fallback mode.",
            file=sys.stderr,
        )
        return EXIT_OFFLINE

    _install_probe()

    from fastapi.testclient import TestClient  # noqa: E402

    from app.backend.main import app  # noqa: E402
    from app.backend.cohere_service import get_cohere_service  # noqa: E402

    cache_dir = Path(get_cohere_service().cache.directory)
    state_path = cache_dir / ".prewarm_state.json"
    signature = _source_signature()
    known_keys = _load_state(state_path, signature)
    entries_before = _cache_count(cache_dir)

    results: list[CallResult] = []
    observed: dict[str, list[str]] = {}
    started = time.perf_counter()

    with TestClient(app) as client:
        for spec in plan:
            keys = known_keys.get(spec.name, [])
            if keys and all((cache_dir / f"{key}.json").is_file() for key in keys):
                results.append(CallResult(spec.name, "cached", f"skipped, {len(keys)} key(s) on disk"))
                observed[spec.name] = keys
                print(f"  cached  {spec.name}")
                continue

            print(f"  running {spec.name} ...")
            result = _execute(client, spec)
            results.append(result)
            if _PROBE["keys"]:
                observed[spec.name] = sorted(set(_PROBE["keys"]))
            print(f"  {result.status:<7} {spec.name} — {result.detail} ({result.seconds:.2f}s)")

    elapsed = time.perf_counter() - started
    entries_after = _cache_count(cache_dir)
    _save_state(state_path, signature, observed)

    width = max(len(r.name) for r in results) + 2
    print("\nCoverage")
    print(f"{'call':<{width}} {'status':<8} detail")
    print("-" * (width + 9 + 60))
    for result in results:
        print(f"{result.name:<{width}} {result.status:<8} {result.detail}")

    warm = sum(1 for r in results if r.status == "warm")
    cached = sum(1 for r in results if r.status == "cached")
    failed = [r for r in results if r.status == "failed"]

    print(
        f"\nwarm: {warm} | cached: {cached} | failed: {len(failed)} | "
        f"cache entries: {entries_before} -> {entries_after} (+{entries_after - entries_before}) | "
        f"elapsed: {elapsed:.1f}s"
    )
    if failed:
        print("failed calls:", ", ".join(r.name for r in failed), file=sys.stderr)
        return EXIT_FAILED
    print("Demo cache is hot: every planned call resolves from disk.")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
