"""Smoke-test script for Cohere Platform API hackathon models and credentials."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
import cohere
from cohere.errors import TooManyRequestsError


def extract_text_and_thinking(content) -> tuple[str, str]:
    texts = [c.text for c in (content or []) if c.type == "text"]
    thoughts = [c.thinking for c in (content or []) if c.type == "thinking"]
    return "\n".join(texts).strip(), "\n".join(thoughts).strip()


def with_backoff(fn, max_retries: int = 3):
    for attempt in range(max_retries):
        try:
            return fn()
        except TooManyRequestsError:
            if attempt == max_retries - 1:
                raise
            time.sleep(2**attempt)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    load_dotenv(root / ".env")

    api_key = os.getenv("CO_API_KEY")
    if not api_key:
        print("ERROR: CO_API_KEY not found in .env or environment.", file=sys.stderr)
        return 1

    co = cohere.ClientV2(api_key=api_key)

    chat_model = os.getenv("COHERE_CHAT_MODEL", "command-a-plus-05-2026")
    fast_model = os.getenv("COHERE_FAST_CHAT_MODEL", "north-internal-experimental")
    embed_model = os.getenv("COHERE_EMBED_MODEL", "embed-v5.0-pro")
    rerank_model = os.getenv("COHERE_RERANK_MODEL", "rerank-v5.0-pro")

    print(f"1. Testing flagship chat model ({chat_model})...")
    res = with_backoff(
        lambda: co.chat(
            model=chat_model,
            messages=[{"role": "user", "content": "Reply with ONLY the word OK."}],
        )
    )
    text, _ = extract_text_and_thinking(res.message.content)
    print(f"   -> {text}")

    print(f"2. Testing fast thinking chat model ({fast_model})...")
    res_fast = with_backoff(
        lambda: co.chat(
            model=fast_model,
            messages=[{"role": "user", "content": "Reply with ONLY the word OK."}],
        )
    )
    text_fast, thought_fast = extract_text_and_thinking(res_fast.message.content)
    print(f"   -> {text_fast} (thinking chars: {len(thought_fast)})")

    print(f"3. Testing embeddings model ({embed_model})...")
    emb = with_backoff(
        lambda: co.embed(
            model=embed_model,
            texts=["In-hospital hypoglycemia prevention in adults with diabetes."],
            input_type="search_document",
            embedding_types=["float"],
        )
    )
    dim = len(emb.embeddings.float_[0])
    print(f"   -> OK (vector dim={dim})")

    print(f"4. Testing rerank model ({rerank_model})...")
    ranked = with_backoff(
        lambda: co.rerank(
            model=rerank_model,
            query="blood glucose below 4.0 mmol/L",
            documents=[
                "Treat hypoglycemia when blood glucose drops below 4.0 mmol/L.",
                "Routine cholesterol monitoring in outpatient clinics.",
            ],
            top_n=1,
        )
    )
    top = ranked.results[0]
    print(f"   -> OK (top index={top.index}, relevance={top.relevance_score:.4f})")

    print("\nAll Cohere Platform API smoke tests PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
