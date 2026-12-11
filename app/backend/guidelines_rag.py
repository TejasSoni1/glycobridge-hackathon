"""GlycoBridge guideline RAG: 14 curated passages + ChromaDB retrieval + Cohere rerank.

Corpus (module constants, no network needed to import):
- 10 Diabetes Canada passages across 4 chapters (In-Hospital Management, Hypoglycemia
  in Adults, Pharmacologic Glycemic Management of T2DM 2024 Update, Type 1 Diabetes).
- 4 RSSDI Clinical Practice Recommendations passages for the Indian care context.

Retrieval pipeline (:func:`retrieve`):
1. embed the query (Cohere ``embed-v5.0-pro`` via :mod:`cohere_service`);
2. query the persistent ChromaDB collection (``./.chroma_db``, collection
   ``glycobridge_guidelines``) for the top-8 dense candidates;
3. rerank the 8 candidates with Cohere rerank, keeping ``top_k``;
4. emit per-candidate telemetry (chroma similarity vs rerank score, before/after
   ranks, kept flag) for the reasoning audit trail.

Degradation guarantee: when the Cohere API is unavailable (no key or call failure)
retrieval falls back to offline lexical keyword-overlap ranking over the same 14
module passages, marked with a ``fallback-lexical`` telemetry purpose. The demo
must never crash because of the RAG layer.

This module imports cleanly WITHOUT network access: the ChromaDB client and the
Cohere client are created lazily on first use.
"""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from app.backend import schemas
from app.backend.cohere_service import (
    COHERE_EMBED_MODEL,
    CohereService,
    cohere_service as _default_service,
    get_cohere_service,
)

__all__ = [
    "GUIDELINE_PASSAGES",
    "ensure_index",
    "retrieve",
    "PASSAGE_BY_ID",
]

# ---------------------------------------------------------------------------
# Guideline corpus (module constants)
# ---------------------------------------------------------------------------

_DC_SOURCE = "Diabetes Canada Clinical Practice Guidelines"
_RSSDI_SOURCE = "RSSDI Clinical Practice Recommendations"

GUIDELINE_PASSAGES: list[schemas.GuidelinePassage] = [
    # --- In-Hospital Management of Diabetes (3) ---
    schemas.GuidelinePassage(
        id="dc-inhospital-target",
        source=_DC_SOURCE,
        chapter="In-Hospital Management of Diabetes",
        country="canada",
        title="Inpatient glycemic target 5.0-10.0 mmol/L",
        text=(
            "For most hospitalized adults with diabetes who are not eating independently, the preferred "
            "inpatient glycemic target is a random blood glucose range of 5.0 to 10.0 mmol/L. This range "
            "balances the harm of hypoglycemia (falls, arrhythmia, prolonged length of stay) against the "
            "benefit of moderate glycemic control. Glucose should be monitored with capillary testing at "
            "least daily, and any value below 4.0 mmol/L must prompt review of the insulin regimen the "
            "same day. In frail, elderly, or palliative inpatients, targets should be individualized and "
            "less stringent; pursuing normoglycemia in these groups causes more harm than benefit."
        ),
    ),
    schemas.GuidelinePassage(
        id="dc-inhospital-basal-bolus",
        source=_DC_SOURCE,
        chapter="In-Hospital Management of Diabetes",
        country="canada",
        title="Scheduled basal-bolus beats reactive sliding scale",
        text=(
            "For hospitalized adults with diabetes who require insulin, scheduled basal-bolus or "
            "basal-plus regimens are preferred over reactive sliding-scale insulin. Sliding-scale "
            "correction alone treats hyperglycemia after it has already happened, produces wide glucose "
            "swings, and does not protect a patient whose oral intake later falls. A better inpatient "
            "strategy is physiologic dosing: basal insulin at a fixed time plus rapid-acting analogue "
            "correction matched to actual meal intake, titrated daily against monitoring. When home "
            "doses are unknown, weight-based starting doses are acceptable. Regimens should be "
            "reassessed every day alongside intake, renal function, and discharge planning."
        ),
    ),
    schemas.GuidelinePassage(
        id="dc-inhospital-renal-insulin",
        source=_DC_SOURCE,
        chapter="In-Hospital Management of Diabetes",
        country="canada",
        title="Renal impairment cuts insulin requirements 30-50%",
        text=(
            "Every admission of a patient with diabetes should include a full medication review, because "
            "several agents become unsafe as kidney function changes. In renal impairment with an eGFR "
            "below 30 mL/min/1.73m2, insulin clearance is reduced by roughly 30 to 50 percent, so total "
            "insulin requirements fall and the risk of hypoglycemia rises substantially. Basal and "
            "prandial insulin doses should be proactively reduced, monitoring intensified, and "
            "sulfonylureas and metformin reconsidered. Poor oral intake compounds the danger: a patient "
            "with worsening renal function who is also eating little may need same-day dose reduction "
            "to prevent a severe hypoglycemic event on the ward."
        ),
    ),
    # --- Hypoglycemia in Adults (2) ---
    schemas.GuidelinePassage(
        id="dc-hypo-rule15",
        source=_DC_SOURCE,
        chapter="Hypoglycemia in Adults",
        country="canada",
        title="Rule of 15 rescue; treat glucose below 4.0 mmol/L",
        text=(
            "For an awake inpatient with hypoglycemia, apply the Rule of 15: give 15 g of fast-acting "
            "oral carbohydrate, recheck capillary glucose in 15 minutes, and repeat the cycle until the "
            "reading is at least 4.0 mmol/L. Any inpatient glucose value below 4.0 mmol/L must be "
            "treated even when the patient reports no symptoms: asymptomatic hypoglycemia still "
            "predicts falls, cardiac arrhythmia, and death, and it marks a defect in the insulin order "
            "set. Once corrected, offer a snack combining carbohydrate with protein if the next meal "
            "is distant, and review the insulin regimen before the following dose is due."
        ),
    ),
    schemas.GuidelinePassage(
        id="dc-hypo-severe",
        source=_DC_SOURCE,
        chapter="Hypoglycemia in Adults",
        country="canada",
        title="Severe hypoglycemia: IV dextrose, glucagon, then 60 g oral",
        text=(
            "Severe hypoglycemia, meaning any episode with loss of consciousness, inability to swallow, "
            "or neuroglycopenia that prevents self-treatment, is a medical emergency on the ward. Give "
            "intravenous dextrose immediately (10 to 25 g); if intravenous access is not yet "
            "established, give glucagon intramuscularly, noting that glucagon is less effective after "
            "sulfonylurea-induced hypoglycemia or in substantial liver disease. Once the patient is "
            "conscious and able to swallow safely, give approximately 60 g of oral carbohydrate to "
            "prevent relapse, then continue glucose checks every 15 to 30 minutes. Every severe event "
            "requires a same-day root-cause review of insulin orders, renal function, and oral intake."
        ),
    ),
    # --- Pharmacologic Glycemic Management of T2DM in Adults - 2024 Update (3) ---
    schemas.GuidelinePassage(
        id="dc-pharm-sglt2i-sadmans",
        source=_DC_SOURCE,
        chapter="Pharmacologic Glycemic Management of Type 2 Diabetes in Adults - 2024 Update",
        country="canada",
        title="Hold SGLT2 inhibitors during acute illness (euDKA risk)",
        text=(
            "SGLT2 inhibitors (canagliflozin, dapagliflozin, empagliflozin) should be held during any "
            "acute illness or period of poor oral intake, including vomiting, sepsis, or fasting for a "
            "procedure. These agents can trigger euglycemic diabetic ketoacidosis (euDKA) even when "
            "glucose readings look near normal, and the prodrome is often missed because ketones rise "
            "without marked hyperglycemia. Volume depletion and acute kidney injury amplify the risk. "
            "The SADMANS sick-day framework lists SGLT2 inhibitors alongside sulfonylureas, ACE "
            "inhibitors, diuretics, metformin, ARBs, and NSAIDs as medications to pause when a patient "
            "with diabetes becomes unwell. Do not resume an SGLT2 inhibitor until the acute illness "
            "has resolved and oral intake is reliable."
        ),
    ),
    schemas.GuidelinePassage(
        id="dc-pharm-metformin-egfr",
        source=_DC_SOURCE,
        chapter="Pharmacologic Glycemic Management of Type 2 Diabetes in Adults - 2024 Update",
        country="canada",
        title="Hold metformin when eGFR below 30 or AKI risk",
        text=(
            "Metformin should be held when eGFR falls below 30 mL/min/1.73m2, and temporarily during "
            "any acute illness that threatens kidney perfusion, such as dehydration, sepsis, vomiting, "
            "or iodinated-contrast imaging. Although metformin does not itself cause hypoglycemia, its "
            "accumulation in renal failure carries a risk of lactic acidosis, and in-hospital acute "
            "kidney injury frequently develops on top of chronic kidney disease. Check creatinine and "
            "eGFR on admission for every patient taking metformin, hold it while renal function is "
            "unstable, and reassess before resuming at discharge. When eGFR sits between 30 and 44 "
            "mL/min/1.73m2, halve the maintenance dose."
        ),
    ),
    schemas.GuidelinePassage(
        id="dc-pharm-su-elderly-ckd",
        source=_DC_SOURCE,
        chapter="Pharmacologic Glycemic Management of Type 2 Diabetes in Adults - 2024 Update",
        country="canada",
        title="Sulfonylurea hypo risk in elderly/CKD; prefer DPP-4i",
        text=(
            "In older adults and patients with chronic kidney disease, sulfonylureas, especially "
            "glyburide, carry a high risk of severe and prolonged hypoglycemia because active "
            "metabolites accumulate as eGFR falls. DPP-4 inhibitors (sitagliptin, linagliptin) are the "
            "preferred alternative when a non-insulin agent is needed: they are weight-neutral, carry "
            "very low hypoglycemia risk, and need no complex titration. When a sulfonylurea must "
            "continue, reduce the dose when eGFR is below 45 mL/min/1.73m2, avoid glyburide entirely in "
            "older adults, and intensify glucose monitoring so a silent low is caught before it harms."
        ),
    ),
    # --- Glycemic Management in Adults with Type 1 Diabetes (2) ---
    schemas.GuidelinePassage(
        id="dc-t1d-sick-day-sadmans",
        source=_DC_SOURCE,
        chapter="Glycemic Management in Adults with Type 1 Diabetes",
        country="canada",
        title="Type 1 sick-day rules: pause SADMANS, keep insulin",
        text=(
            "Adults with type 1 diabetes who become acutely unwell with poor oral intake should apply "
            "sick-day rules. Hold the medications that worsen dehydration and kidney stress, the "
            "SADMANS list: sulfonylureas, ACE inhibitors, diuretics, metformin, ARBs, NSAIDs, and "
            "SGLT2 inhibitors. Check blood ketones every 2 to 4 hours, maintain hydration with "
            "carbohydrate-containing fluids if tolerated, and seek urgent care for persistent "
            "vomiting, ketones above 1.5 mmol/L, or confusion. Insulin should never be completely "
            "omitted, even in a fasting, nil-by-mouth patient, because absolute insulin deficiency "
            "provokes ketoacidosis within hours."
        ),
    ),
    schemas.GuidelinePassage(
        id="dc-t1d-basal-fasting",
        source=_DC_SOURCE,
        chapter="Glycemic Management in Adults with Type 1 Diabetes",
        country="canada",
        title="Continue basal insulin while fasting; needs drop 20-30%",
        text=(
            "Basal insulin must be continued when an adult with type 1 diabetes is fasting or NPO, "
            "including perioperatively and during poor oral intake. Basal requirements typically fall "
            "20 to 30 percent with illness and reduced carbohydrate intake, so the dose should be "
            "reduced rather than stopped. Frequent monitoring, hourly during acute illness on the "
            "ward, guides small corrections. Omitting basal insulin in type 1 diabetes can trigger "
            "diabetic ketoacidosis even when glucose readings are initially normal; correction-scale "
            "boluses may be needed, but the basal foundation never pauses."
        ),
    ),
    # --- RSSDI India (4) ---
    schemas.GuidelinePassage(
        id="rssdi-inpatient-south-asian",
        source=_RSSDI_SOURCE,
        chapter="Inpatient Glycemic Care in South Asians",
        country="india",
        title="South Asians: higher insulin resistance at lower BMI",
        text=(
            "South Asians develop type 2 diabetes a decade earlier and at a lower BMI than people of "
            "European ancestry, driven by higher insulin resistance at any given waist circumference. "
            "In hospital this argues for tighter glycemic control and earlier endocrinology input: "
            "young-onset disease, early complications, and florid insulin resistance commonly coexist. "
            "RSSDI recommendations emphasize structured inpatient diabetes care, daily review of insulin "
            "doses against actual intake, and vigilant point-of-care monitoring, because admission "
            "glucose predicts outcomes and the burden of undiagnosed diabetes on Indian wards is high."
        ),
    ),
    schemas.GuidelinePassage(
        id="rssdi-renal-insulin-dose",
        source=_RSSDI_SOURCE,
        chapter="Insulin Dose Adjustment in Renal Impairment",
        country="india",
        title="Start insulin 25-30% lower when eGFR below 30",
        text=(
            "When eGFR is below 30 mL/min/1.73m2 or a patient with diabetes develops acute kidney "
            "injury, total daily insulin requirements fall sharply. RSSDI recommends starting insulin "
            "at approximately 25 to 30 percent lower doses in this setting, preferentially using "
            "short-acting analogues with basal support, and titrating cautiously. Insulin clearance "
            "drops as renal function declines, and hypoglycemia in renal impairment is prolonged and "
            "recurrent. Hold metformin entirely and review sulfonylurea use, since both accumulate. "
            "Monitor glucose at least every 6 hours until doses and intake are stable."
        ),
    ),
    schemas.GuidelinePassage(
        id="rssdi-fasting-poor-intake",
        source=_RSSDI_SOURCE,
        chapter="Management During Fasting or Poor Oral Intake",
        country="india",
        title="Fasting or poor intake: hold oral agents, reduce insulin",
        text=(
            "For inpatients who are fasting or have poor oral intake, RSSDI recommends holding oral "
            "antidiabetic agents immediately: sulfonylureas and meglitinides risk hypoglycemia, "
            "metformin risks lactic acidosis if renal perfusion falls, and SGLT2 inhibitors risk "
            "euglycemic ketoacidosis. Reduce insulin doses rather than stopping them, continue basal "
            "insulin with adjusted doses, and replace carbohydrates with glucose-containing fluids or "
            "intravenous dextrose where appropriate. Monitor point-of-care glucose at least every 4 to "
            "6 hours, and reassess the regimen as soon as intake improves."
        ),
    ),
    schemas.GuidelinePassage(
        id="rssdi-15g-fast-carb",
        source=_RSSDI_SOURCE,
        chapter="Hypoglycemia Rescue: South Asian Carbohydrate Equivalents",
        country="india",
        title="South Asian 15 g fast-carb equivalents",
        text=(
            "For conscious hypoglycemia rescue, RSSDI lists locally familiar 15 g fast-acting "
            "carbohydrate equivalents alongside the standard Rule of 15 (15 g, recheck in 15 minutes, "
            "repeat): 3 teaspoons of sugar dissolved in water, about 120 mL of fruit juice, 3 glucose "
            "tablets, or half a cup of a rice-based drink. Avoid fatty foods such as ladoo or milk-heavy "
            "preparations when speed matters, since fat delays absorption. Family members of at-risk "
            "inpatients should be shown these equivalents, and a rescue kit kept at the bedside."
        ),
    ),
]

PASSAGE_BY_ID: dict[str, schemas.GuidelinePassage] = {p.id: p for p in GUIDELINE_PASSAGES}
_EXPECTED_IDS = set(PASSAGE_BY_ID)

# ---------------------------------------------------------------------------
# ChromaDB index (lazy singleton)
# ---------------------------------------------------------------------------

_CHROMA_DB_PATH = os.environ.get("CHROMA_DB_PATH", str(Path(__file__).resolve().parents[2] / ".chroma_db"))
_COLLECTION_NAME = "glycobridge_guidelines"

_index_lock = threading.Lock()
_collection: Any | None = None
_index_attempted = False


def _get_chroma_collection(create: bool = True) -> Any | None:
    """Create the persistent ChromaDB client + collection; never touches the network."""
    try:
        import chromadb

        client = chromadb.PersistentClient(path=_CHROMA_DB_PATH)
        if create:
            return client.get_or_create_collection(
                name=_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return client.get_collection(name=_COLLECTION_NAME)
    except Exception:
        return None


def ensure_index(force_refresh: bool = False) -> Any | None:
    """Lazily build the persistent guideline index.

    Returns the ChromaDB collection (or ``None`` when chroma/embeddings are
    unavailable, in which case callers fall back to lexical ranking). If the
    collection already holds exactly the 14 expected passages, re-embedding is
    skipped so the demo never burns quota twice.
    """
    global _collection, _index_attempted

    with _index_lock:
        if _index_attempted and not force_refresh:
            return _collection
        _index_attempted = True

        collection = _get_chroma_collection(create=True)
        if collection is None:
            _collection = None
            return None

        try:
            count = collection.count()
            stored = set(collection.get()["ids"]) if count > 0 else set()
        except Exception:
            _collection = None
            return None

        if (
            not force_refresh
            and count == len(GUIDELINE_PASSAGES)
            and stored == _EXPECTED_IDS
        ):
            _collection = collection  # quota-safe: skip re-embedding
            return _collection

        # (Re)build the index: stale ids -> wipe; then embed + upsert all passages.
        if stored and (stored != _EXPECTED_IDS or force_refresh):
            try:
                import chromadb

                chromadb.PersistentClient(path=_CHROMA_DB_PATH).delete_collection(name=_COLLECTION_NAME)
                collection = _get_chroma_collection(create=True)
                if collection is None:
                    _collection = None
                    return None
            except Exception:
                pass  # keep existing collection and upsert over it

        embed_result = _default_service.embed_documents(
            [p.text for p in GUIDELINE_PASSAGES], force_refresh=force_refresh
        )
        if not embed_result.telemetry.success or not embed_result.vectors:
            _collection = None
            return None

        collection.upsert(
            ids=[p.id for p in GUIDELINE_PASSAGES],
            embeddings=embed_result.vectors,
            documents=[p.text for p in GUIDELINE_PASSAGES],
            metadatas=[
                {"source": p.source, "chapter": p.chapter, "country": p.country, "title": p.title}
                for p in GUIDELINE_PASSAGES
            ],
        )
        _collection = collection
        return _collection


# ---------------------------------------------------------------------------
# Lexical fallback (no network, no Cohere)
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "in", "into",
    "is", "it", "of", "on", "or", "the", "to", "was", "were", "with", "what",
    "when", "should", "this", "that", "these", "those", "we", "do", "does",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_CACHED_TOKENS: dict[str, set[str]] = {}


def _tokens(text: str) -> set[str]:
    toks = _CACHED_TOKENS.get(text)
    if toks is None:
        toks = {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}
        _CACHED_TOKENS[text] = toks
    return toks


def _lexical_scores(query: str) -> list[tuple[str, float]]:
    """Keyword-overlap score of every passage against the query (no network)."""
    q_tokens = _tokens(query)
    scored: list[tuple[str, float]] = []
    for passage in GUIDELINE_PASSAGES:
        body = _tokens(passage.text)
        hits = len(q_tokens & body)
        title_hits = sum(1 for t in q_tokens if t in passage.title.lower())
        scored.append((passage.id, float(hits + title_hits)))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def _fallback_telemetry(started: float, service: CohereService) -> schemas.CohereTelemetry:
    record = schemas.CohereTelemetry(
        model=COHERE_EMBED_MODEL,
        purpose="fallback-lexical",
        latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        request_tokens=None,
        response_tokens=None,
        cache_hit=False,
        success=True,
    )
    service.telemetry_history.append(record)
    return record


def _lexical_retrieve(
    query: str, top_k: int, service: CohereService
) -> tuple[list[schemas.GuidelinePassage], list[schemas.RerankTelemetryItem], list[schemas.CohereTelemetry]]:
    started = time.perf_counter()
    scores = _lexical_scores(query)
    candidates = scores[:8] if len(scores) >= 8 else scores
    items: list[schemas.RerankTelemetryItem] = []
    for rank_before, (pid, score) in enumerate(candidates, start=1):
        kept = rank_before <= top_k
        rank_after = rank_before if kept else top_k + (rank_before - top_k)
        items.append(
            schemas.RerankTelemetryItem(
                passage_id=pid,
                title=PASSAGE_BY_ID[pid].title,
                score_before=score if score > 0 else None,
                score_after=None,
                rank_before=rank_before,
                rank_after=rank_after,
                kept=kept,
            )
        )
    passages = [PASSAGE_BY_ID[pid] for pid, _ in candidates[:top_k]]
    return passages, items, [_fallback_telemetry(started, service)]


# ---------------------------------------------------------------------------
# Public retrieval API
# ---------------------------------------------------------------------------


def retrieve(
    query: str,
    top_k: int = 4,
    force_refresh: bool = False,
) -> tuple[
    list[schemas.GuidelinePassage],
    list[schemas.RerankTelemetryItem],
    list[schemas.CohereTelemetry],
]:
    """Embed -> ChromaDB top-8 -> Cohere rerank -> top-k passages + full telemetry.

    Returns ``(passages, rerank_telemetry, cohere_telemetry)``. Degrades to
    lexical keyword ranking (telemetry purpose ``fallback-lexical``) whenever the
    Cohere API is unavailable; never raises for API-side failures.
    """
    service = get_cohere_service()
    cohere_telemetry: list[schemas.CohereTelemetry] = []

    if not service.is_configured():
        return _lexical_retrieve(query, top_k, service)

    # 1. Embed the query (disk-cached by the service).
    embed_result = service.embed_query(query, force_refresh=force_refresh)
    cohere_telemetry.append(embed_result.telemetry)
    if not embed_result.telemetry.success or not embed_result.vector:
        p, r, t = _lexical_retrieve(query, top_k, service)
        return p, r, cohere_telemetry + t

    # 2. Ensure the persistent index exists, then dense-query top-8.
    collection = ensure_index(force_refresh=force_refresh)
    if collection is None:
        p, r, t = _lexical_retrieve(query, top_k, service)
        return p, r, cohere_telemetry + t

    try:
        count = collection.count()
        if count <= 0:
            p, r, t = _lexical_retrieve(query, top_k, service)
            return p, r, cohere_telemetry + t
        chroma_res = collection.query(
            query_embeddings=[embed_result.vector],
            n_results=min(8, count),
            include=["documents", "distances"],
        )
        cand_ids: list[str] = list(chroma_res["ids"][0])
        cand_dists: list[float] = [float(d) for d in chroma_res["distances"][0]]
    except Exception:
        p, r, t = _lexical_retrieve(query, top_k, service)
        return p, r, cohere_telemetry + t

    candidates = [PASSAGE_BY_ID[pid] for pid in cand_ids if pid in PASSAGE_BY_ID]
    if not candidates:
        p, r, t = _lexical_retrieve(query, top_k, service)
        return p, r, cohere_telemetry + t
    cand_dists = cand_dists[: len(candidates)]
    kept_n = max(1, min(top_k, len(candidates)))

    # 3. Rerank the 8 dense candidates, keeping top_k.
    rerank_docs = [{"text": p.text, "title": p.title, "id": p.id} for p in candidates]
    rerank_result = service.rerank(query, rerank_docs, top_n=kept_n, force_refresh=force_refresh)
    cohere_telemetry.append(rerank_result.telemetry)

    rerank_items: list[schemas.RerankTelemetryItem] = []
    if rerank_result.telemetry.success and rerank_result.results:
        after: dict[str, tuple[int, float | None]] = {}
        for pos, item in enumerate(rerank_result.results, start=1):
            doc = item.get("document") or {}
            pid = doc.get("id")
            score_after = item.get("relevance_score")
            if pid is not None:
                after[str(pid)] = (pos, float(score_after) if score_after is not None else None)

        non_kept_pos = 0
        for rank_before, passage in enumerate(candidates, start=1):
            kept = passage.id in after
            if kept:
                rank_after, score_after = after[passage.id]
            else:
                non_kept_pos += 1
                rank_after, score_after = kept_n + non_kept_pos, None
            rerank_items.append(
                schemas.RerankTelemetryItem(
                    passage_id=passage.id,
                    title=passage.title,
                    score_before=round(1.0 - cand_dists[rank_before - 1], 4) if rank_before <= len(cand_dists) else None,
                    score_after=score_after,
                    rank_before=rank_before,
                    rank_after=rank_after,
                    kept=kept,
                )
            )
        passages = [
            PASSAGE_BY_ID[pid]
            for pid, _ in sorted(after.items(), key=lambda kv: kv[1][0])
            if pid in PASSAGE_BY_ID
        ]
    else:
        # Offline/degraded: skip rerank, use chroma order directly.
        for rank_before, passage in enumerate(candidates, start=1):
            kept = rank_before <= kept_n
            rerank_items.append(
                schemas.RerankTelemetryItem(
                    passage_id=passage.id,
                    title=passage.title,
                    score_before=round(1.0 - cand_dists[rank_before - 1], 4) if rank_before <= len(cand_dists) else None,
                    score_after=None,
                    rank_before=rank_before,
                    rank_after=rank_before,
                    kept=kept,
                )
            )
        passages = candidates[:kept_n]
        cohere_telemetry.append(_fallback_telemetry(time.perf_counter(), service))

    return passages, rerank_items, cohere_telemetry
