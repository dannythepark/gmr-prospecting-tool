"""
Async parallel pipeline with SSE streaming — Multi-Stage v2.

Pipeline flow (parallel where possible):
  1. Exclusion check (cached in-memory)
  2. Enrichment agents (Google Places + Google Search + Website — all parallel)
  3. Category pre-filter (deterministic, using Google Places types)
  4. LLM Classification Gate — strict yes/no: "Does this business play music publicly?"
  5. LLM Scoring + Evidence — full license scoring with required evidence citations
  6. LLM Adversarial Verification — skeptic challenges the scores
  7. Deterministic valuation (in-memory)
  8. Save to Delta (async)
"""

import json
import time
import uuid
import asyncio
import hashlib
import logging
from typing import AsyncGenerator

from sql import execute_sql, sql_param, CATALOG, SCHEMA
from llm import chat_async, parse_json_response, compute_cost, DEFAULT_MODEL
from enrichment import run_all_enrichment_agents
from models import PipelineResult

logger = logging.getLogger("gmr-prospecting")

# ---------------------------------------------------------------------------
# In-memory caches — loaded once at startup, refreshed on demand
# ---------------------------------------------------------------------------
_cached_license_criteria: list[dict] | None = None
_cached_exclusion_set: set[str] | None = None
_result_cache: dict[str, dict] = {}  # hash(name+address) -> LLM result blob
_RESULT_CACHE_MAX = 500


def invalidate_cache(name: str, address: str) -> bool:
    """Remove a cached LLM result so re-execution gets fresh data."""
    key = _cache_key(name, address)
    if key in _result_cache:
        del _result_cache[key]
        return True
    return False


def _cache_key(name: str, address: str) -> str:
    return hashlib.md5(f"{name.lower().strip()}|{address.lower().strip()}".encode()).hexdigest()


def load_license_criteria() -> list[dict]:
    global _cached_license_criteria
    if _cached_license_criteria is not None:
        return _cached_license_criteria
    rows = execute_sql(f"SELECT * FROM {CATALOG}.{SCHEMA}.license_criteria")
    _cached_license_criteria = rows or []
    logger.info(f"Cached {len(_cached_license_criteria)} license criteria rows")
    return _cached_license_criteria


def load_exclusion_set() -> set[str]:
    global _cached_exclusion_set
    if _cached_exclusion_set is not None:
        return _cached_exclusion_set
    rows = execute_sql(f"SELECT lower(business_name) as name FROM {CATALOG}.{SCHEMA}.exclusion_list")
    _cached_exclusion_set = {r["name"] for r in (rows or [])}
    logger.info(f"Cached {len(_cached_exclusion_set)} exclusion entries")
    return _cached_exclusion_set


def refresh_caches():
    global _cached_license_criteria, _cached_exclusion_set
    _cached_license_criteria = None
    _cached_exclusion_set = None
    load_license_criteria()
    load_exclusion_set()


def _fuzzy_excluded(biz_name: str, exclusion_set: set[str]) -> bool:
    name_lower = biz_name.lower().strip()
    if name_lower in exclusion_set:
        return True
    name_tokens = set(name_lower.split())
    for excl in exclusion_set:
        excl_tokens = set(excl.split())
        if excl in name_lower or name_lower in excl:
            return True
        if excl_tokens and excl_tokens.issubset(name_tokens):
            return True
    return False


# ---------------------------------------------------------------------------
# Category pre-filter — reject businesses that can't possibly need music license
# ---------------------------------------------------------------------------
# Google Places types that NEVER need a GMR license
_REJECT_TYPES = {
    "dentist", "doctor", "hospital", "pharmacy", "veterinary_care",
    "accounting", "insurance_agency", "lawyer", "real_estate_agency",
    "bank", "atm", "post_office", "local_government_office",
    "car_dealer", "car_repair", "car_wash", "gas_station", "parking",
    "cemetery", "funeral_home", "church", "mosque", "synagogue",
    "school", "university", "library", "fire_station", "police",
    "storage", "moving_company", "locksmith", "plumber", "electrician",
    "roofing_contractor", "painter", "general_contractor",
    "laundry", "dry_cleaning",
}

# Google Places types that are HIGH signal for music licensing
_HIGH_SIGNAL_TYPES = {
    "night_club", "bar", "casino", "music_venue", "stadium",
    "event_venue", "amusement_park", "bowling_alley", "movie_theater",
    "karaoke",
}

# Google Places types that are MEDIUM signal (might play background/live music)
_MEDIUM_SIGNAL_TYPES = {
    "restaurant", "cafe", "lodging", "gym", "spa",
    "shopping_mall", "store", "clothing_store", "hair_care",
    "beauty_salon", "tourist_attraction",
}


def _category_prefilter(types: list[str]) -> tuple[str, str]:
    """Pre-filter using Google Places types.
    Returns (decision, reason) where decision is 'reject', 'high', 'medium', or 'low'.
    """
    if not types:
        return "low", "No Google Places types available"

    types_set = set(types)

    # Hard reject if ALL types are reject-only
    if types_set and types_set.issubset(_REJECT_TYPES | {"point_of_interest", "establishment"}):
        return "reject", f"Business types ({', '.join(types[:3])}) are not music-licensable"

    # Check for any reject type with no qualifying types
    has_high = bool(types_set & _HIGH_SIGNAL_TYPES)
    has_medium = bool(types_set & _MEDIUM_SIGNAL_TYPES)

    if has_high:
        return "high", f"High-signal type detected: {', '.join(types_set & _HIGH_SIGNAL_TYPES)}"
    elif has_medium:
        return "medium", f"Medium-signal type: {', '.join(types_set & _MEDIUM_SIGNAL_TYPES)}"
    else:
        return "low", f"No strong music indicators in types: {', '.join(types[:3])}"


# ---------------------------------------------------------------------------
# Default signal / score fallbacks
# ---------------------------------------------------------------------------
_DEFAULT_SIGNALS = {
    "has_live_music_mentions": False,
    "has_dj_or_karaoke": False,
    "has_stage_or_performance_area": False,
    "has_dance_floor": False,
    "charges_entrance_fee": None,
    "serves_alcohol": False,
    "entertainment_type": "other",
    "estimated_capacity": None,
    "estimated_sqft": None,
    "owner_name": None,
    "key_evidence": [],
}

_DEFAULT_LICENSE_SCORES = {
    "Nightlife Entertainment Venue": {"score": 0, "qualifies": False},
    "Bars and Restaurants": {"score": 0, "qualifies": False},
    "Casino": {"score": 0, "qualifies": False},
    "Concert Venue": {"score": 0, "qualifies": False},
    "Adult Entertainment": {"score": 0, "qualifies": False},
    "Fitness / Dance Studio": {"score": 0, "qualifies": False},
    "Retail": {"score": 0, "qualifies": False},
    "Hotel / Lodging": {"score": 0, "qualifies": False},
}

# Qualification threshold — must score >= this to qualify
_QUAL_THRESHOLD = 70


# ---------------------------------------------------------------------------
# Stage 2a: Classification Gate prompt
# ---------------------------------------------------------------------------
def _build_gate_prompt(
    biz_name: str,
    biz_address: str,
    places: dict,
    search_results: list[dict],
    website_data: dict | None = None,
) -> str:
    reviews_text = "; ".join(places.get("reviews", [])[:3])
    types_text = ", ".join(places.get("types", [])[:6])

    website_section = ""
    if website_data and website_data.get("scraped"):
        wa = website_data.get("llm_analysis")
        if wa:
            details = wa.get("entertainment_details", "")
            events = wa.get("events_found", [])
            parts = []
            if details:
                parts.append(f"Entertainment info: {details}")
            if events:
                parts.append(f"Events found: {', '.join(events[:5])}")
            for flag in ["has_live_music", "has_dj", "has_karaoke", "has_background_music", "has_dance_floor", "has_stage_or_performance_area"]:
                if wa.get(flag):
                    parts.append(f"{flag.replace('has_', '').replace('_', ' ')}: YES")
            quotes = wa.get("key_quotes", [])
            if quotes:
                parts.append(f"Website quotes: {'; '.join(quotes[:3])}")
            if parts:
                website_section = "\nWebsite Analysis:\n" + "\n".join(f"- {p}" for p in parts)
        else:
            kw = website_data.get("keywords_found", [])
            if kw:
                website_section = f"\nWebsite keywords found: {', '.join(kw)}"

    return f"""You are a strict music licensing analyst for GMR (Global Music Rights). Your job is to determine whether a business PUBLICLY PLAYS MUSIC in a way that requires a performance license.

A GMR license is ONLY needed when music is played publicly — this includes:
- Live bands, DJs, karaoke nights
- Background music in restaurants, bars, retail stores, gyms, hotels
- Music at events, concerts, dance clubs
- Any business that plays recorded or live music that customers can hear

A GMR license is NOT needed for:
- Businesses that don't play any music (e.g., law offices, medical practices)
- Private music lessons (teaching, not performing)
- Businesses where music is incidental to a non-public service

Business: {biz_name}
Address: {biz_address}
Google Category: {places.get('category', 'Unknown')}
Google Types: {types_text}
Rating: {places.get('rating', 0)} ({places.get('user_ratings_total', 0)} reviews)
Reviews: {reviews_text}{website_section}

Based ONLY on the evidence above, is this business likely to publicly play music (live or recorded)?

You MUST be skeptical. Do NOT assume a business plays music just because it's a restaurant or store. Look for SPECIFIC evidence:
- Reviews mentioning music, DJ, bands, karaoke, dancing
- Business type that inherently involves music (nightclub, concert venue, karaoke bar)
- Website analysis showing entertainment/music offerings

Return ONLY valid JSON:
{{
  "plays_music": true or false,
  "confidence": "high" or "medium" or "low",
  "evidence": ["specific quote or fact supporting your decision"],
  "reasoning": "One sentence explanation"
}}"""


# ---------------------------------------------------------------------------
# Stage 2b: Full scoring prompt (only for businesses that pass the gate)
# ---------------------------------------------------------------------------
def _build_scoring_prompt(
    biz_name: str,
    biz_address: str,
    places: dict,
    search_results: list[dict],
    criteria: list[dict],
    website_data: dict | None = None,
) -> str:
    reviews_text = "; ".join(places.get("reviews", [])[:5])
    search_text = json.dumps(search_results[:5], default=str)
    criteria_text = "\n".join(
        f"- {r['license_type']} ({r['license_code']}): keywords={r['keywords']}"
        for r in criteria
    )

    website_section = ""
    if website_data and website_data.get("scraped"):
        wa = website_data.get("llm_analysis")
        if wa:
            parts = []
            details = wa.get("entertainment_details", "")
            if details:
                parts.append(f"Entertainment: {details}")
            events = wa.get("events_found", [])
            if events:
                parts.append(f"Events: {', '.join(events[:5])}")
            for flag in ["has_live_music", "has_dj", "has_karaoke", "has_background_music",
                         "has_dance_floor", "has_stage_or_performance_area", "cover_charge_mentioned", "serves_alcohol"]:
                if wa.get(flag):
                    parts.append(f"{flag.replace('has_', '').replace('_', ' ')}: YES")
            cap = wa.get("capacity_hints", "")
            if cap:
                parts.append(f"Capacity hints: {cap}")
            quotes = wa.get("key_quotes", [])
            if quotes:
                parts.append(f"Quotes: {'; '.join(quotes[:3])}")
            if parts:
                website_section = "\nWebsite Analysis:\n" + "\n".join(f"- {p}" for p in parts)
        else:
            kw = website_data.get("keywords_found", [])
            if kw:
                website_section = f"\nWebsite Keywords Found: {', '.join(kw)}"

    return f"""You are a GMR (Global Music Rights) licensing analyst performing a detailed assessment.

This business has been pre-screened and IS likely to play music publicly. Now you must:
1. Score it against each license type
2. Provide SPECIFIC EVIDENCE from the data for every score above 0
3. Be calibrated: a score of 70+ means strong evidence, 50-69 means moderate, below 50 means weak

CRITICAL SCORING RULES:
- A score of 70+ (qualifying) requires at LEAST 2 pieces of concrete evidence
- Evidence must come from reviews, Google types, website keywords, or search results
- Do NOT give high scores based on assumptions or business category alone
- A restaurant without any music mentions should score 0-30 on all license types
- Only nightclubs, concert venues, and karaoke bars should score 80+ on entertainment licenses

Business: {biz_name} at {biz_address}
Google Rating: {places.get('rating', 0)} ({places.get('user_ratings_total', 'N/A')} total)
Price Level: {places.get('price_level', '')}
Category: {places.get('category', '')}
Types: {', '.join(places.get('types', [])[:6])}
Reviews: {reviews_text}
Search Results: {search_text}{website_section}

License Types to Score:
{criteria_text}

Return ONLY valid JSON:
{{
  "classification": "entertainment_venue" | "restaurant_bar" | "retail_other" | "not_applicable",
  "signals": {{
    "has_live_music_mentions": false,
    "has_dj_or_karaoke": false,
    "has_stage_or_performance_area": false,
    "has_dance_floor": false,
    "charges_entrance_fee": false,
    "serves_alcohol": false,
    "entertainment_type": "background_music" | "live_music" | "dj" | "karaoke" | "jukebox" | "none",
    "estimated_capacity": 100,
    "estimated_sqft": 2000,
    "owner_name": "Name or null",
    "key_evidence": ["exact quote from review or specific fact with source"]
  }},
  "license_scores": {{
    "Nightlife Entertainment Venue": {{"score": 0, "qualifies": false, "evidence": []}},
    "Bars and Restaurants": {{"score": 0, "qualifies": false, "evidence": []}},
    "Casino": {{"score": 0, "qualifies": false, "evidence": []}},
    "Concert Venue": {{"score": 0, "qualifies": false, "evidence": []}},
    "Adult Entertainment": {{"score": 0, "qualifies": false, "evidence": []}},
    "Fitness / Dance Studio": {{"score": 0, "qualifies": false, "evidence": []}},
    "Retail": {{"score": 0, "qualifies": false, "evidence": []}},
    "Hotel / Lodging": {{"score": 0, "qualifies": false, "evidence": []}}
  }},
  "is_chain": false,
  "chain_name": null,
  "capacity_estimate": 100,
  "sqft_estimate": 2000,
  "reasoning": "Detailed explanation with evidence citations"
}}"""


# ---------------------------------------------------------------------------
# Stage 2c: Adversarial verification prompt
# ---------------------------------------------------------------------------
def _build_verification_prompt(
    biz_name: str,
    biz_address: str,
    places: dict,
    scores_blob: dict,
) -> str:
    best_score = 0
    best_license = None
    for lt, sd in scores_blob.get("license_scores", {}).items():
        s = sd.get("score", 0)
        if s > best_score:
            best_score = s
            best_license = lt

    evidence = scores_blob.get("signals", {}).get("key_evidence", [])
    reasoning = scores_blob.get("reasoning", "")

    return f"""You are a SKEPTICAL quality assurance reviewer for GMR (Global Music Rights) licensing. Your job is to find reasons a business should NOT qualify for a music license.

A previous analyst scored this business. Review their work critically.

Business: {biz_name} at {biz_address}
Category: {places.get('category', 'Unknown')}
Google Types: {', '.join(places.get('types', [])[:4])}

Analyst's Assessment:
- Best license: {best_license} (score: {best_score}/100)
- Evidence cited: {json.dumps(evidence)}
- Reasoning: {reasoning}

Your job:
1. Check if the evidence actually supports the score
2. Look for red flags (e.g., is this a chain restaurant with no music mentions?)
3. Determine if the score should be REDUCED

Common over-scoring mistakes:
- Giving 70+ to restaurants just because they serve alcohol (most restaurants don't need a music license)
- Assuming a bar plays live music with no evidence
- Scoring based on business type alone without evidence of actual music
- Treating background music capability as the same as actual music usage

Return ONLY valid JSON:
{{
  "verified": true or false,
  "adjustment": 0 (number from -40 to +10, negative means reduce score),
  "confidence_tier": "high_confidence" | "needs_review" | "not_qualified",
  "issues_found": ["list of specific problems with the scoring"],
  "reasoning": "Why you agree or disagree with the analyst"
}}"""


# ---------------------------------------------------------------------------
# Apply verification adjustments to scores
# ---------------------------------------------------------------------------
def _apply_verification(scores_blob: dict, verification: dict) -> dict:
    """Apply adversarial verification adjustments to license scores."""
    adj = verification.get("adjustment", 0)
    tier = verification.get("confidence_tier", "needs_review")

    if adj == 0 and tier != "not_qualified":
        return scores_blob

    adjusted_scores = {}
    for lt, sd in scores_blob.get("license_scores", {}).items():
        new_score = max(0, min(100, sd.get("score", 0) + adj))
        qualifies = new_score >= _QUAL_THRESHOLD and tier != "not_qualified"
        adjusted_scores[lt] = {
            "score": new_score,
            "qualifies": qualifies,
            "evidence": sd.get("evidence", []),
        }

    scores_blob["license_scores"] = adjusted_scores
    scores_blob["verification"] = {
        "confidence_tier": tier,
        "adjustment": adj,
        "issues": verification.get("issues_found", []),
    }

    return scores_blob


# ---------------------------------------------------------------------------
# Enforce threshold on license scores
# ---------------------------------------------------------------------------
def _enforce_threshold(license_scores: dict) -> dict:
    """Re-apply qualification threshold to all scores."""
    for lt, sd in license_scores.items():
        sd["qualifies"] = sd.get("score", 0) >= _QUAL_THRESHOLD
    return license_scores


# ---------------------------------------------------------------------------
# Deterministic valuation
# ---------------------------------------------------------------------------
def _compute_valuation(
    license_scores: dict,
    signals: dict,
    criteria: list[dict],
) -> tuple[str | None, str | None, int, float]:
    best_license = None
    best_score = 0
    best_code = None

    for lt, sd in license_scores.items():
        s = sd.get("score", 0)
        if sd.get("qualifies") and s > best_score:
            best_license = lt
            best_score = s

    gmr_value = 0.0
    if best_license:
        criteria_map = {r["license_type"]: r for r in criteria}
        row = criteria_map.get(best_license)
        if row:
            rate = float(row["base_rate_per_capacity"])
            multiplier = float(row["entrance_fee_multiplier"])
            best_code = row["license_code"]
            capacity = signals.get("estimated_capacity") or 100
            gmr_value = rate * capacity
            if signals.get("charges_entrance_fee") is True:
                gmr_value *= multiplier

    return best_license, best_code, best_score, round(gmr_value, 2)


# ---------------------------------------------------------------------------
# Async Delta save (with error logging)
# ---------------------------------------------------------------------------
async def _save_to_delta_async(
    biz_id: str,
    biz_name: str,
    biz_address: str,
    places: dict,
    signals: dict,
    license_scores: dict,
    scores_blob: dict,
    best_license: str | None,
    best_code: str | None,
    best_score: int,
    gmr_value: float,
    ai_cost: float,
    input_tokens: int,
    output_tokens: int,
    reasoning: str,
    duration_seconds: float = 0.0,
    contact_data: dict | None = None,
):
    cd = contact_data or {}
    owner_name = cd.get("owner_name") or signals.get("owner_name") or ""
    phone = cd.get("phone") or places.get("phone", "")
    website = places.get("website", "")
    rating = float(places.get("rating", 0))
    price_level = places.get("price_level", "")
    category = places.get("category", "")
    capacity = scores_blob.get("capacity_estimate", 100)
    sqft = scores_blob.get("sqft_estimate", 2000)
    is_chain = scores_blob.get("is_chain", False)
    chain_name = scores_blob.get("chain_name")

    scores_json = json.dumps(license_scores)
    enrichment_json = json.dumps(signals)

    params = [
        sql_param("id", biz_id),
        sql_param("name", biz_name),
        sql_param("addr", biz_address),
        sql_param("price_level", price_level),
        sql_param("category", category),
        sql_param("owner_name", owner_name),
        sql_param("phone", phone),
        sql_param("website", website),
        sql_param("scores_json", scores_json),
        sql_param("enrichment_json", enrichment_json),
        sql_param("reasoning", reasoning),
    ]

    sql = f"""
        INSERT INTO {CATALOG}.{SCHEMA}.scored_businesses VALUES (
            :id, :name, :addr,
            {rating}, :price_level, :category,
            :owner_name, :phone, '', :website,
            {capacity}, {sqft}, {str(is_chain).lower()},
            {f"'{chain_name}'" if chain_name else 'NULL'},
            :scores_json, {f"'{best_license}'" if best_license else 'NULL'},
            {f"'{best_code}'" if best_code else 'NULL'}, {best_score},
            {gmr_value}, {ai_cost}, {input_tokens}, {output_tokens},
            :enrichment_json, :reasoning, {duration_seconds}, current_timestamp()
        )
    """

    try:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, lambda: execute_sql(sql, params))
        logger.info(f"Delta save OK for {biz_id} ({biz_name})")
    except Exception as e:
        logger.error(f"Delta save FAILED for {biz_id} ({biz_name}): {e}")


# ---------------------------------------------------------------------------
# SSE streaming pipeline — Multi-Stage v2
# ---------------------------------------------------------------------------
async def run_pipeline_streaming(
    biz_name: str, biz_address: str, model: str | None = None, pipeline_mode: str | None = None
) -> AsyncGenerator[str, None]:
    """Run the full multi-stage pipeline, yielding SSE events.

    Pipeline modes:
      - "fast": Gate + Scoring only (3 LLM calls skipped: website, contact, verification)
      - "standard" (default): + Website AI + Contact Research (5 LLM calls)
      - "thorough": + Adversarial Verification (6 LLM calls)
    """
    model = model or DEFAULT_MODEL
    pipeline_mode = pipeline_mode or "standard"
    t0 = time.time()
    biz_id = str(uuid.uuid4())[:8]
    stage_details: dict = {}
    total_input_tokens = 0
    total_output_tokens = 0

    def sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    yield sse("stage", {"stage": 0, "name": "Exclusion Check", "status": "running"})

    # --- Stage 0: Exclusion check ---
    try:
        exclusion_set = load_exclusion_set()
    except Exception as e:
        logger.error(f"Exclusion check failed: {e}")
        exclusion_set = set()

    if _fuzzy_excluded(biz_name, exclusion_set):
        yield sse("stage", {"stage": 0, "name": "Exclusion Check", "status": "excluded"})
        yield sse("error", {"message": "Business is on the exclusion list", "stage": 0})
        return

    stage_details["stage0"] = {"status": "passed"}
    yield sse("stage", {"stage": 0, "name": "Exclusion Check", "status": "completed", "duration": round(time.time() - t0, 2)})

    # --- Stage 1: Parallel enrichment agents ---
    yield sse("stage", {"stage": 1, "name": "Enrichment Agents (parallel)", "status": "running"})
    t_enrich = time.time()

    try:
        enrichment = await run_all_enrichment_agents(biz_name, biz_address, pipeline_mode=pipeline_mode)
    except Exception as e:
        logger.error(f"Enrichment failed: {e}")
        enrichment = {}

    places = enrichment.get("google_places", {})
    search_results = enrichment.get("google_search", [])
    website_data = enrichment.get("website_scrape")
    contact_data = enrichment.get("contact_research", {})
    formatted_address = places.get("formatted_address", biz_address)

    # Track enrichment LLM costs (website analysis + contact research)
    enrichment_ai_cost = 0.0
    for src in ["website_scrape", "contact_research"]:
        d = enrichment.get(src, {})
        if isinstance(d, dict):
            enrichment_ai_cost += d.get("ai_cost", 0.0)
            total_input_tokens += d.get("input_tokens", 0)
            total_output_tokens += d.get("output_tokens", 0)

    stage_details["stage1"] = {
        "status": "completed",
        "agents": list(enrichment.keys()),
        "google_rating": float(places.get("rating", 0)),
        "category": places.get("category", ""),
        "enrichment_ai_cost": enrichment_ai_cost,
    }
    yield sse("stage", {
        "stage": 1,
        "name": "Enrichment Agents (parallel)",
        "status": "completed",
        "agents": list(enrichment.keys()),
        "duration": round(time.time() - t_enrich, 2),
        "ai_cost": enrichment_ai_cost,
    })

    # --- Stage 2: Category Pre-filter ---
    types = places.get("types", [])
    prefilter_decision, prefilter_reason = _category_prefilter(types)
    logger.info(f"Pre-filter: {biz_name} -> {prefilter_decision} ({prefilter_reason})")

    if prefilter_decision == "reject":
        # Hard reject — no LLM needed
        yield sse("stage", {"stage": 2, "name": "Category Pre-filter", "status": "completed"})
        yield sse("stage", {"stage": 3, "name": "Not Applicable", "status": "completed"})

        scores_blob = {
            "classification": "not_applicable",
            "signals": dict(_DEFAULT_SIGNALS),
            "license_scores": dict(_DEFAULT_LICENSE_SCORES),
            "is_chain": False, "chain_name": None,
            "capacity_estimate": 0, "sqft_estimate": 0,
            "reasoning": f"Pre-filtered: {prefilter_reason}",
        }
        signals = scores_blob["signals"]
        license_scores = scores_blob["license_scores"]
        reasoning = scores_blob["reasoning"]
        best_license, best_code, best_score, gmr_value = None, None, 0, 0.0
        ai_cost = 0.0

    else:
        # --- Stage 2a: Classification Gate (LLM call 1) ---
        yield sse("stage", {"stage": 2, "name": f"Classification Gate ({model.replace('databricks-', '')})", "status": "running"})
        t_gate = time.time()

        # Check cache first
        ckey = _cache_key(biz_name, biz_address)
        cached_blob = _result_cache.get(ckey)

        if cached_blob:
            scores_blob = cached_blob
            gate_passed = True
            yield sse("stage", {"stage": 2, "name": "Classification Gate (cached)", "status": "completed", "cached": True, "duration": 0.0})
        else:
            gate_prompt = _build_gate_prompt(biz_name, biz_address, places, search_results, website_data)
            try:
                gate_text, gate_in, gate_out = await chat_async(gate_prompt, model=model, max_tokens=500)
                total_input_tokens += gate_in
                total_output_tokens += gate_out
            except Exception as e:
                logger.error(f"Gate LLM call failed: {e}")
                yield sse("stage", {"stage": 2, "name": "Classification Gate", "status": "error"})
                yield sse("error", {"message": f"LLM call failed: {e}", "stage": 2})
                return

            try:
                gate_result = parse_json_response(gate_text)
            except Exception:
                gate_result = {"plays_music": True, "confidence": "low", "evidence": [], "reasoning": "Parse failed, proceeding with scoring"}

            gate_passed = gate_result.get("plays_music", False)
            gate_confidence = gate_result.get("confidence", "low")
            gate_evidence = gate_result.get("evidence", [])

            gate_cost = compute_cost(model, gate_in, gate_out)
            yield sse("stage", {
                "stage": 2,
                "name": f"Classification Gate ({model.replace('databricks-', '')})",
                "status": "completed",
                "tokens": {"input": gate_in, "output": gate_out},
                "ai_cost": gate_cost,
                "duration": round(time.time() - t_gate, 2),
                "detail": f"{'PASS' if gate_passed else 'FAIL'} ({gate_confidence} confidence)",
            })

            logger.info(f"Gate: {biz_name} -> plays_music={gate_passed}, confidence={gate_confidence}, evidence={gate_evidence}")

        if not gate_passed and not cached_blob:
            # Gate rejected — business doesn't play music
            scores_blob = {
                "classification": "not_applicable",
                "signals": dict(_DEFAULT_SIGNALS),
                "license_scores": dict(_DEFAULT_LICENSE_SCORES),
                "is_chain": False, "chain_name": None,
                "capacity_estimate": int(places.get("user_ratings_total", 0)) or 50,
                "sqft_estimate": 1000,
                "reasoning": f"Classification gate: {gate_result.get('reasoning', 'No evidence of public music')}",
                "gate_result": gate_result,
            }
            signals = scores_blob["signals"]
            license_scores = scores_blob["license_scores"]
            reasoning = scores_blob["reasoning"]
            best_license, best_code, best_score, gmr_value = None, None, 0, 0.0
            ai_cost = compute_cost(model, total_input_tokens, total_output_tokens)

            yield sse("stage", {"stage": 3, "name": "Not Qualified (gate rejected)", "status": "completed"})

        else:
            # --- Stage 2b: Full Scoring (LLM call 2) ---
            if not cached_blob:
                yield sse("stage", {"stage": 3, "name": f"LLM Scoring ({model.replace('databricks-', '')})", "status": "running"})
                t_score = time.time()
                criteria = load_license_criteria()
                score_prompt = _build_scoring_prompt(biz_name, biz_address, places, search_results, criteria, website_data)

                try:
                    score_text, score_in, score_out = await chat_async(score_prompt, model=model, max_tokens=2000)
                    total_input_tokens += score_in
                    total_output_tokens += score_out
                except Exception as e:
                    logger.error(f"Scoring LLM call failed: {e}")
                    yield sse("stage", {"stage": 3, "name": "LLM Scoring", "status": "error"})
                    yield sse("error", {"message": f"LLM scoring failed: {e}", "stage": 3})
                    return

                try:
                    scores_blob = parse_json_response(score_text)
                except Exception as exc:
                    logger.warning(f"Score JSON parse failed: {exc}")
                    scores_blob = {
                        "classification": "restaurant_bar",
                        "signals": dict(_DEFAULT_SIGNALS),
                        "license_scores": dict(_DEFAULT_LICENSE_SCORES),
                        "is_chain": False, "chain_name": None,
                        "capacity_estimate": 100, "sqft_estimate": 2000,
                        "reasoning": "Could not parse LLM response",
                    }

                # Enforce threshold
                scores_blob["license_scores"] = _enforce_threshold(scores_blob.get("license_scores", {}))

                score_cost = compute_cost(model, score_in, score_out)
                yield sse("stage", {
                    "stage": 3,
                    "name": f"LLM Scoring ({model.replace('databricks-', '')})",
                    "status": "completed",
                    "tokens": {"input": score_in, "output": score_out},
                    "ai_cost": score_cost,
                    "duration": round(time.time() - t_score, 2),
                })

                # --- Stage 2c: Adversarial Verification (LLM call 3) ---
                # Only runs in "thorough" mode AND if any score is above threshold
                has_qualifying = any(
                    sd.get("score", 0) >= _QUAL_THRESHOLD
                    for sd in scores_blob.get("license_scores", {}).values()
                )

                if has_qualifying and pipeline_mode == "thorough":
                    yield sse("stage", {"stage": 4, "name": f"Verification ({model.replace('databricks-', '')})", "status": "running"})
                    t_verify = time.time()
                    verify_prompt = _build_verification_prompt(biz_name, biz_address, places, scores_blob)

                    try:
                        verify_text, verify_in, verify_out = await chat_async(verify_prompt, model=model, max_tokens=500)
                        total_input_tokens += verify_in
                        total_output_tokens += verify_out
                        verification = parse_json_response(verify_text)
                    except Exception as e:
                        logger.warning(f"Verification failed (continuing): {e}")
                        verification = {"verified": True, "adjustment": 0, "confidence_tier": "needs_review", "issues_found": [], "reasoning": "Verification failed"}

                    scores_blob = _apply_verification(scores_blob, verification)
                    scores_blob["license_scores"] = _enforce_threshold(scores_blob.get("license_scores", {}))

                    verify_cost = compute_cost(model, verify_in, verify_out)
                    tier = verification.get("confidence_tier", "needs_review")
                    yield sse("stage", {
                        "stage": 4,
                        "name": f"Verification ({model.replace('databricks-', '')})",
                        "status": "completed",
                        "tokens": {"input": verify_in, "output": verify_out},
                        "ai_cost": verify_cost,
                        "duration": round(time.time() - t_verify, 2),
                        "detail": f"{tier} (adj: {verification.get('adjustment', 0):+d})",
                    })
                elif not has_qualifying:
                    yield sse("stage", {"stage": 4, "name": "Verification (skipped)", "status": "completed", "detail": "No qualifying scores"})
                else:
                    yield sse("stage", {"stage": 4, "name": "Verification (skipped)", "status": "completed", "detail": f"Disabled in {pipeline_mode} mode"})

                # Cache the final result
                if len(_result_cache) >= _RESULT_CACHE_MAX:
                    oldest_key = next(iter(_result_cache))
                    del _result_cache[oldest_key]
                _result_cache[ckey] = scores_blob
            else:
                yield sse("stage", {"stage": 3, "name": "LLM Scoring (cached)", "status": "completed", "cached": True})
                yield sse("stage", {"stage": 4, "name": "Verification (cached)", "status": "completed", "cached": True})

            signals = scores_blob.get("signals", dict(_DEFAULT_SIGNALS))
            license_scores = scores_blob.get("license_scores", dict(_DEFAULT_LICENSE_SCORES))
            reasoning = scores_blob.get("reasoning", "")

            # --- Stage 4: Deterministic valuation ---
            criteria = load_license_criteria()
            best_license, best_code, best_score, gmr_value = _compute_valuation(
                license_scores, signals, criteria
            )
            ai_cost = compute_cost(model, total_input_tokens, total_output_tokens)

    duration_seconds = round(time.time() - t0, 2)

    # --- Save to Delta (background, non-blocking) ---
    asyncio.create_task(_save_to_delta_async(
        biz_id, biz_name, formatted_address, places, signals,
        license_scores, scores_blob, best_license, best_code,
        best_score, gmr_value, ai_cost, total_input_tokens, total_output_tokens,
        reasoning, duration_seconds, contact_data,
    ))

    # --- Emit final result ---
    # Prefer contact research for owner/email, fall back to scoring LLM / Places
    contact_owner = contact_data.get("owner_name") or ""
    contact_email = contact_data.get("email") or ""
    contact_phone = contact_data.get("phone") or places.get("phone", "")
    final_owner = contact_owner or signals.get("owner_name") or ""

    result = PipelineResult(
        id=biz_id,
        business_name=biz_name,
        business_address=formatted_address,
        google_rating=float(places.get("rating", 0)),
        price_level=places.get("price_level", ""),
        google_category=places.get("category", ""),
        owner_name=final_owner,
        phone=contact_phone,
        email=contact_email,
        website=places.get("website", ""),
        capacity_estimate=scores_blob.get("capacity_estimate", 100),
        sqft_estimate=scores_blob.get("sqft_estimate", 2000),
        is_chain=scores_blob.get("is_chain", False),
        chain_name=scores_blob.get("chain_name"),
        license_scores=license_scores,
        best_license_type=best_license,
        best_license_code=best_code,
        best_license_score=best_score,
        gmr_value=gmr_value,
        ai_cost=ai_cost,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        enrichment_summary=json.dumps(signals),
        reasoning=reasoning,
        duration_seconds=duration_seconds,
        stage_details=stage_details,
        model_used=model,
    )

    yield sse("result", result.model_dump())
    yield sse("done", {"duration_seconds": duration_seconds})


# ---------------------------------------------------------------------------
# Non-streaming async pipeline (for programmatic use)
# ---------------------------------------------------------------------------
async def run_pipeline_async(biz_name: str, biz_address: str, model: str | None = None, pipeline_mode: str | None = None) -> PipelineResult:
    """Run the full pipeline without streaming. Returns the final result."""
    result = None
    async for event_str in run_pipeline_streaming(biz_name, biz_address, model, pipeline_mode):
        for line in event_str.strip().split("\n"):
            if line.startswith("event: error"):
                continue
            if line.startswith("data: ") and '"id"' in line:
                data = json.loads(line[6:])
                if "id" in data and "business_name" in data:
                    result = PipelineResult(**data)
        if event_str.startswith("event: error"):
            from fastapi import HTTPException
            for line in event_str.strip().split("\n"):
                if line.startswith("data: "):
                    err = json.loads(line[6:])
                    raise HTTPException(status_code=422, detail=json.dumps(err))
    if result is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail="Pipeline produced no result")
    return result


# ---------------------------------------------------------------------------
# Sync wrapper for backward compat (batch notebook)
# ---------------------------------------------------------------------------
def run_pipeline(biz_name: str, biz_address: str, model: str | None = None, pipeline_mode: str | None = None) -> PipelineResult:
    """Sync wrapper — used by batch notebook."""
    return asyncio.run(run_pipeline_async(biz_name, biz_address, model, pipeline_mode))
