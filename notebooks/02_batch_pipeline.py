# Databricks notebook source
# MAGIC %md
# MAGIC # GMR AI Prospecting — Batch Pipeline (Production)
# MAGIC **Production batch processing** with real Google APIs, Foundation Model API, and parameterized SQL.
# MAGIC
# MAGIC ## How it works:
# MAGIC 1. Read `batch_id` parameter → load businesses from `batch_staging`
# MAGIC 2. Fuzzy-exclude already-licensed businesses
# MAGIC 3. Process businesses in parallel via `ThreadPoolExecutor`
# MAGIC 4. Each worker: Google Places API → Google Search API → Website scrape → combined FMAPI call → valuation
# MAGIC 5. Write results to `scored_businesses` AND `batch_results` (parameterized SQL)
# MAGIC 6. Update `batch_runs` with final metrics

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

dbutils.widgets.text("batch_id", "", "Batch ID (links to batch_staging rows)")
dbutils.widgets.text("batch_name", "", "Batch job name")
dbutils.widgets.text("parallelism", "16", "Number of parallel workers")
dbutils.widgets.text("model", "databricks-claude-haiku-4-5", "LLM model endpoint")
dbutils.widgets.text("catalog", "gmr_demo_catalog", "Unity Catalog Name")
dbutils.widgets.text("schema", "prospecting", "Schema Name")
dbutils.widgets.text("warehouse_id", "", "SQL Warehouse ID")

batch_id = dbutils.widgets.get("batch_id")
batch_name = dbutils.widgets.get("batch_name") or f"batch_{batch_id}"
parallelism = int(dbutils.widgets.get("parallelism"))
model_name = dbutils.widgets.get("model")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

import json
import uuid
import time
import logging
import httpx
from concurrent.futures import ThreadPoolExecutor, as_completed
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole
from databricks.sdk.service.sql import StatementState, StatementParameterListItem

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("batch-pipeline")

print(f"Batch ID:    {batch_id}")
print(f"Batch Name:  {batch_name}")
print(f"Parallelism: {parallelism}")
print(f"Model:       {model_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## SQL Execution Helper (Parameterized)

# COMMAND ----------

WAREHOUSE_ID = dbutils.widgets.get("warehouse_id")
assert WAREHOUSE_ID, "warehouse_id parameter is required"

# Single workspace client instance (thread-safe for reads)
_ws_client = WorkspaceClient()


def sql_param(name: str, value: str) -> StatementParameterListItem:
    return StatementParameterListItem(name=name, value=value)


def run_sql(statement, params=None, timeout_seconds=300):
    """Execute SQL via Databricks SDK Statement Execution API with parameterized queries."""
    w = _ws_client
    resp = w.statement_execution.execute_statement(
        warehouse_id=WAREHOUSE_ID,
        statement=statement,
        parameters=params,
        wait_timeout="0s",
    )
    stmt_id = resp.statement_id
    deadline = time.time() + timeout_seconds

    while time.time() < deadline:
        status = w.statement_execution.get_statement(stmt_id)
        if status.status.state == StatementState.SUCCEEDED:
            rows = []
            if status.result and status.result.data_array:
                cols = [c.name for c in status.manifest.schema.columns]
                for row in status.result.data_array:
                    rows.append(dict(zip(cols, row)))
            return rows
        elif status.status.state in (StatementState.FAILED, StatementState.CANCELED, StatementState.CLOSED):
            err = status.status.error.message if status.status.error else "Unknown"
            print(f"  SQL FAILED: {err[:200]}")
            return []
        time.sleep(2)

    print("  SQL TIMEOUT")
    return []

# COMMAND ----------

# MAGIC %md
# MAGIC ## Google API Key

# COMMAND ----------

_google_api_key = None

try:
    _google_api_key = _ws_client.dbutils.secrets.get(scope="gmr-secrets", key="google-api-key")
    print("Loaded Google API key from Databricks secrets")
except Exception as e:
    print(f"WARNING: Could not load Google API key: {e}")
    print("Enrichment will return empty data — configure 'gmr-secrets' scope with 'google-api-key'")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Enrichment: Real Google Places & Search APIs

# COMMAND ----------

import os

_PRICE_LEVEL_MAP = {
    "PRICE_LEVEL_FREE": "Free",
    "PRICE_LEVEL_INEXPENSIVE": "$",
    "PRICE_LEVEL_MODERATE": "$$",
    "PRICE_LEVEL_EXPENSIVE": "$$$",
    "PRICE_LEVEL_VERY_EXPENSIVE": "$$$$",
}

_CATEGORY_MAP = {
    "night_club": "Night Club", "bar": "Bar", "restaurant": "Restaurant",
    "cafe": "Cafe", "casino": "Casino", "movie_theater": "Movie Theater",
    "bowling_alley": "Bowling Alley", "gym": "Gym / Fitness", "spa": "Spa",
    "lodging": "Hotel / Lodging", "shopping_mall": "Shopping Mall",
    "store": "Retail Store", "clothing_store": "Retail Store",
    "music_venue": "Music Venue", "stadium": "Stadium",
    "event_venue": "Event Venue", "tourist_attraction": "Tourist Attraction",
    "museum": "Museum",
}


def _best_category(types):
    for t in types:
        if t in _CATEGORY_MAP:
            return _CATEGORY_MAP[t]
    generic = {"point_of_interest", "establishment", "food", "health", "finance"}
    for t in types:
        if t not in generic:
            return t.replace("_", " ").title()
    return types[0].replace("_", " ").title() if types else "Business"


def _empty_places(address):
    return {"rating": 0, "price_level": "", "category": "", "reviews": [],
            "hours": "", "phone": "", "website": "", "photo_urls": [],
            "formatted_address": address, "types": [], "user_ratings_total": 0}


def google_places_lookup(name, address):
    """Google Places API (New) — Text Search for business details."""
    if not _google_api_key:
        return _empty_places(address)

    try:
        with httpx.Client(timeout=12.0) as client:
            resp = client.post(
                "https://places.googleapis.com/v1/places:searchText",
                headers={
                    "X-Goog-Api-Key": _google_api_key,
                    "X-Goog-FieldMask": (
                        "places.id,places.displayName,places.formattedAddress,"
                        "places.rating,places.userRatingCount,places.types,"
                        "places.websiteUri,places.nationalPhoneNumber,"
                        "places.priceLevel,places.reviews"
                    ),
                },
                json={"textQuery": f"{name} {address}"},
            )
            data = resp.json()

            if not data.get("places"):
                return _empty_places(address)

            place = data["places"][0]
            price_str = _PRICE_LEVEL_MAP.get(place.get("priceLevel", ""), "N/A")
            types = place.get("types", [])

            reviews = []
            for r in place.get("reviews", [])[:5]:
                text_obj = r.get("text") or r.get("originalText")
                if text_obj and text_obj.get("text"):
                    reviews.append(text_obj["text"])

            return {
                "rating": place.get("rating", 0),
                "price_level": price_str,
                "category": _best_category(types),
                "reviews": reviews,
                "hours": "",
                "phone": place.get("nationalPhoneNumber", ""),
                "website": place.get("websiteUri", ""),
                "photo_urls": [],
                "formatted_address": place.get("formattedAddress", address),
                "types": types,
                "user_ratings_total": place.get("userRatingCount", 0),
            }
    except Exception as e:
        logger.warning(f"Places API error for {name}: {e}")
        return _empty_places(address)


def google_custom_search(name, address):
    """Google search using Places API (New) Text Search or Custom Search."""
    if not _google_api_key:
        return []

    try:
        with httpx.Client(timeout=10.0) as client:
            cx = os.environ.get("GOOGLE_CSE_ID", "")
            if cx:
                resp = client.get(
                    "https://www.googleapis.com/customsearch/v1",
                    params={"key": _google_api_key, "cx": cx,
                            "q": f"{name} {address} live music entertainment events", "num": 5},
                )
                data = resp.json()
                if "items" in data:
                    return [{"title": i.get("title", ""), "snippet": i.get("snippet", ""), "link": i.get("link", "")}
                            for i in data["items"][:5]]

            # Fallback: Places API (New) Text Search
            resp = client.post(
                "https://places.googleapis.com/v1/places:searchText",
                headers={
                    "X-Goog-Api-Key": _google_api_key,
                    "X-Goog-FieldMask": "places.displayName,places.rating,places.types,places.formattedAddress",
                },
                json={"textQuery": f"{name} {address} entertainment music"},
            )
            data = resp.json()
            results = []
            for p in data.get("places", [])[:5]:
                dn = p.get("displayName", {})
                results.append({
                    "title": dn.get("text", "") if isinstance(dn, dict) else "",
                    "snippet": f"Rating: {p.get('rating', 'N/A')}, Types: {', '.join(p.get('types', [])[:3])}",
                    "link": "",
                })
            return results
    except Exception as e:
        logger.warning(f"Search API error for {name}: {e}")
        return []


def website_scrape(name, website):
    """Scrape website for entertainment keywords."""
    if not website:
        return {"scraped": False, "keywords_found": []}
    try:
        with httpx.Client(timeout=8.0, follow_redirects=True) as client:
            resp = client.get(website, headers={"User-Agent": "GMR-Prospecting-Bot/1.0"})
            html = resp.text[:10000].lower()
            keywords = ["live music", "dj", "karaoke", "dance floor", "cover charge",
                        "entertainment", "stage", "performance", "band", "concert"]
            found = [k for k in keywords if k in html]
            return {"scraped": True, "keywords_found": found}
    except Exception:
        return {"scraped": False, "keywords_found": []}

# COMMAND ----------

# MAGIC %md
# MAGIC ## LLM: Foundation Model API

# COMMAND ----------

MODEL_PRICING = {
    "databricks-claude-haiku-4-5": {"input": 1.00 / 1_000_000, "output": 5.00 / 1_000_000},
    "databricks-claude-sonnet-4-5": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
    "databricks-claude-sonnet-4-6": {"input": 3.00 / 1_000_000, "output": 15.00 / 1_000_000},
    "databricks-meta-llama-3-3-70b-instruct": {"input": 0.65 / 1_000_000, "output": 2.00 / 1_000_000},
    "databricks-gemini-2-5-flash": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
    "databricks-gemini-2-5-pro": {"input": 2.50 / 1_000_000, "output": 15.00 / 1_000_000},
}

def compute_model_cost(model, input_tokens, output_tokens):
    pricing = MODEL_PRICING.get(model, MODEL_PRICING["databricks-claude-haiku-4-5"])
    return round(input_tokens * pricing["input"] + output_tokens * pricing["output"], 6)


def chat(prompt, model=model_name, max_tokens=2000):
    """Call Foundation Model API directly. Returns (text, input_tokens, output_tokens)."""
    w = _ws_client
    resp = w.serving_endpoints.query(
        name=model,
        messages=[ChatMessage(role=ChatMessageRole.USER, content=prompt)],
        max_tokens=max_tokens,
    )
    text = resp.choices[0].message.content
    usage = resp.usage
    return text, usage.prompt_tokens, usage.completion_tokens


def parse_json_response(text):
    """Parse JSON from LLM response, stripping code fences if present."""
    clean = text.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1] if "\n" in clean else clean[3:]
        clean = clean.rsplit("```", 1)[0]
    return json.loads(clean)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Category Pre-filter & Multi-Stage Prompts

# COMMAND ----------

# Qualification threshold — score must be >= this to qualify
_QUAL_THRESHOLD = 70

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

_HIGH_SIGNAL_TYPES = {
    "night_club", "bar", "casino", "music_venue", "stadium",
    "event_venue", "amusement_park", "bowling_alley", "movie_theater", "karaoke",
}


def category_prefilter(types):
    """Pre-filter using Google Places types. Returns (decision, reason)."""
    if not types:
        return "low", "No types"
    types_set = set(types)
    if types_set and types_set.issubset(_REJECT_TYPES | {"point_of_interest", "establishment"}):
        return "reject", f"Non-music types: {', '.join(types[:3])}"
    if types_set & _HIGH_SIGNAL_TYPES:
        return "high", f"High-signal: {', '.join(types_set & _HIGH_SIGNAL_TYPES)}"
    return "medium", f"Types: {', '.join(types[:3])}"


def build_gate_prompt(biz_name, biz_address, places, search_results, website_data=None):
    """Stage 1: Classification gate — does this business publicly play music?"""
    reviews_text = "; ".join(places.get("reviews", [])[:3])
    types_text = ", ".join(places.get("types", [])[:6])
    website_section = ""
    if website_data and website_data.get("scraped"):
        kw = website_data.get("keywords_found", [])
        if kw:
            website_section = f"\nWebsite keywords found: {', '.join(kw)}"

    return f"""You are a strict music licensing analyst for GMR (Global Music Rights). Determine whether this business PUBLICLY PLAYS MUSIC requiring a performance license.

A GMR license is ONLY needed when music is played publicly — live bands, DJs, karaoke, background music in restaurants/bars/retail/gyms/hotels, concerts, dance clubs.

NOT needed for: businesses with no music, private music lessons, incidental non-public music.

Business: {biz_name}
Address: {biz_address}
Category: {places.get('category', 'Unknown')}
Types: {types_text}
Rating: {places.get('rating', 0)} ({places.get('user_ratings_total', 0)} reviews)
Reviews: {reviews_text}{website_section}

Be SKEPTICAL. Do NOT assume music just because it's a restaurant or store. Look for SPECIFIC evidence in reviews, types, or website keywords.

Return ONLY valid JSON:
{{
  "plays_music": true or false,
  "confidence": "high" or "medium" or "low",
  "evidence": ["specific quote or fact"],
  "reasoning": "One sentence"
}}"""


def build_scoring_prompt(biz_name, biz_address, places, search_results, criteria, website_data=None):
    """Stage 2: Full scoring with evidence requirements."""
    reviews_text = "; ".join(places.get("reviews", [])[:5])
    search_text = json.dumps(search_results[:5], default=str)
    criteria_text = "\n".join(
        f"- {r['license_type']} ({r['license_code']}): keywords={r['keywords']}"
        for r in criteria
    )
    website_section = ""
    if website_data and website_data.get("scraped"):
        kw = website_data.get("keywords_found", [])
        if kw:
            website_section = f"\nWebsite Keywords Found: {', '.join(kw)}"

    return f"""You are a GMR licensing analyst performing a detailed assessment. This business IS likely to play music publicly.

CRITICAL SCORING RULES:
- Score of 70+ (qualifying) requires at LEAST 2 pieces of concrete evidence
- Evidence must come from reviews, Google types, website keywords, or search results
- Do NOT give high scores based on assumptions or category alone
- A restaurant without music mentions should score 0-30
- Only nightclubs, concert venues, karaoke bars should score 80+

Business: {biz_name} at {biz_address}
Rating: {places.get('rating', 0)} ({places.get('user_ratings_total', 'N/A')} total)
Price Level: {places.get('price_level', '')}
Category: {places.get('category', '')}
Types: {', '.join(places.get('types', [])[:6])}
Reviews: {reviews_text}
Search Results: {search_text}{website_section}

License Types:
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
    "entertainment_type": "background_music" | "live_music" | "dj" | "karaoke" | "none",
    "estimated_capacity": 100,
    "estimated_sqft": 2000,
    "owner_name": "Name or null",
    "key_evidence": ["exact quote or specific fact with source"]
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


def build_verification_prompt(biz_name, biz_address, places, scores_blob):
    """Stage 3: Adversarial verification — skeptic challenges the scoring."""
    best_score = 0
    best_license = None
    for lt, sd in scores_blob.get("license_scores", {}).items():
        if sd.get("score", 0) > best_score:
            best_score = sd["score"]
            best_license = lt

    evidence = scores_blob.get("signals", {}).get("key_evidence", [])
    reasoning = scores_blob.get("reasoning", "")

    return f"""You are a SKEPTICAL QA reviewer for GMR licensing. Find reasons this business should NOT qualify.

Business: {biz_name} at {biz_address}
Category: {places.get('category', 'Unknown')}
Types: {', '.join(places.get('types', [])[:4])}

Analyst's Assessment:
- Best license: {best_license} (score: {best_score}/100)
- Evidence: {json.dumps(evidence)}
- Reasoning: {reasoning}

Common over-scoring mistakes:
- Giving 70+ to restaurants just because they serve alcohol
- Assuming a bar plays live music with no evidence
- Scoring based on business type alone without evidence

Return ONLY valid JSON:
{{
  "verified": true or false,
  "adjustment": 0,
  "confidence_tier": "high_confidence" | "needs_review" | "not_qualified",
  "issues_found": ["specific problems"],
  "reasoning": "Why you agree or disagree"
}}"""


def enforce_threshold(license_scores):
    """Re-apply qualification threshold to all scores."""
    for lt, sd in license_scores.items():
        sd["qualifies"] = sd.get("score", 0) >= _QUAL_THRESHOLD
    return license_scores


def apply_verification(scores_blob, verification):
    """Apply adversarial verification adjustments."""
    adj = verification.get("adjustment", 0)
    tier = verification.get("confidence_tier", "needs_review")
    if adj == 0 and tier != "not_qualified":
        return scores_blob
    adjusted = {}
    for lt, sd in scores_blob.get("license_scores", {}).items():
        new_score = max(0, min(100, sd.get("score", 0) + adj))
        qualifies = new_score >= _QUAL_THRESHOLD and tier != "not_qualified"
        adjusted[lt] = {"score": new_score, "qualifies": qualifies, "evidence": sd.get("evidence", [])}
    scores_blob["license_scores"] = adjusted
    scores_blob["verification"] = {"confidence_tier": tier, "adjustment": adj, "issues": verification.get("issues_found", [])}
    return scores_blob

# COMMAND ----------

# MAGIC %md
# MAGIC ## Deterministic Valuation

# COMMAND ----------

def compute_valuation(license_scores, signals, criteria):
    """Pick best license and compute GMR value."""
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

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fuzzy Exclusion Matching

# COMMAND ----------

def fuzzy_excluded(biz_name, exclusion_set):
    """Fuzzy exclusion: substring matching + token overlap."""
    name_lower = biz_name.lower().strip()
    if name_lower in exclusion_set:
        return True
    name_tokens = set(name_lower.split())
    for excl in exclusion_set:
        if excl in name_lower or name_lower in excl:
            return True
        excl_tokens = set(excl.split())
        if excl_tokens and excl_tokens.issubset(name_tokens):
            return True
    return False

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Load businesses from batch_staging

# COMMAND ----------

assert batch_id, "batch_id parameter is required"

# Update batch_runs status to running
run_sql(
    f"UPDATE {CATALOG}.{SCHEMA}.batch_runs SET status = 'running', started_at = current_timestamp() WHERE batch_id = :batch_id",
    [sql_param("batch_id", batch_id)],
)

# Load businesses from staging table
businesses_raw = run_sql(
    f"SELECT business_name, business_address FROM {CATALOG}.{SCHEMA}.batch_staging WHERE batch_id = :batch_id",
    [sql_param("batch_id", batch_id)],
)

businesses = [
    {"business_name": r["business_name"], "business_address": r["business_address"]}
    for r in businesses_raw
    if r.get("business_name") and r.get("business_address")
]

total_businesses = len(businesses)
print(f"Loaded {total_businesses} businesses for batch {batch_id}")
for b in businesses[:5]:
    print(f"  {b['business_name']} | {b['business_address']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Fuzzy-exclude already-licensed businesses

# COMMAND ----------

exclusion_rows = run_sql(f"SELECT LOWER(business_name) as name FROM {CATALOG}.{SCHEMA}.exclusion_list")
exclusion_set = {r["name"] for r in exclusion_rows}

filtered = [b for b in businesses if not fuzzy_excluded(b["business_name"], exclusion_set)]
excluded_count = total_businesses - len(filtered)
print(f"Excluded: {excluded_count} | Remaining: {len(filtered)}")

# Update excluded count
run_sql(
    f"UPDATE {CATALOG}.{SCHEMA}.batch_runs SET excluded = :excluded WHERE batch_id = :batch_id",
    [sql_param("batch_id", batch_id), sql_param("excluded", str(excluded_count))],
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Load license criteria (cached for all workers)

# COMMAND ----------

criteria = run_sql(f"SELECT * FROM {CATALOG}.{SCHEMA}.license_criteria")
print(f"Loaded {len(criteria)} license criteria rows")
for c in criteria:
    print(f"  {c['license_type']} ({c['license_code']}): ${c['base_rate_per_capacity']}/cap")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Process businesses in parallel

# COMMAND ----------

_DEFAULT_SIGNALS = {
    "has_live_music_mentions": False, "has_dj_or_karaoke": False,
    "has_stage_or_performance_area": False, "has_dance_floor": False,
    "charges_entrance_fee": None, "serves_alcohol": False,
    "entertainment_type": "other", "estimated_capacity": None,
    "estimated_sqft": None, "owner_name": None, "key_evidence": [],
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


def process_business(biz_name, biz_address):
    """Process a single business through the multi-stage pipeline.

    Stages:
      1. Google Places + Search enrichment
      2. Category pre-filter (deterministic)
      3. Classification gate (LLM call 1) — does this business play music?
      4. Full scoring + evidence (LLM call 2) — only if gate passes
      5. Adversarial verification (LLM call 3) — skeptic challenges scores
      6. Deterministic valuation
    """
    _t0 = time.time()
    biz_id = str(uuid.uuid4())[:8]
    total_in_tokens = 0
    total_out_tokens = 0

    try:
        # --- Enrichment: Google Places + Search + Website ---
        places = google_places_lookup(biz_name, biz_address)
        formatted_address = places.get("formatted_address", biz_address)
        search_results = google_custom_search(biz_name, biz_address)
        ws_data = website_scrape(biz_name, places.get("website", ""))

        types = places.get("types", [])

        # --- Category Pre-filter (deterministic, no LLM cost) ---
        prefilter_decision, prefilter_reason = category_prefilter(types)

        if prefilter_decision == "reject":
            # Hard reject — no LLM calls needed
            scores_blob = {
                "classification": "not_applicable",
                "signals": dict(_DEFAULT_SIGNALS),
                "license_scores": dict(_DEFAULT_LICENSE_SCORES),
                "is_chain": False, "chain_name": None,
                "capacity_estimate": 0, "sqft_estimate": 0,
                "reasoning": f"Pre-filtered: {prefilter_reason}",
            }
            print(f"  SKIP: {biz_name} -> pre-filtered ({prefilter_reason})")
        else:
            # --- Stage 1: Classification Gate (LLM call 1) ---
            gate_prompt = build_gate_prompt(biz_name, biz_address, places, search_results, ws_data)
            gate_text, gate_in, gate_out = chat(gate_prompt, max_tokens=500)
            total_in_tokens += gate_in
            total_out_tokens += gate_out

            try:
                gate_result = parse_json_response(gate_text)
            except Exception:
                gate_result = {"plays_music": True, "confidence": "low", "evidence": [], "reasoning": "Parse failed"}

            gate_passed = gate_result.get("plays_music", False)

            if not gate_passed:
                # Gate rejected — no further LLM calls
                scores_blob = {
                    "classification": "not_applicable",
                    "signals": dict(_DEFAULT_SIGNALS),
                    "license_scores": dict(_DEFAULT_LICENSE_SCORES),
                    "is_chain": False, "chain_name": None,
                    "capacity_estimate": int(places.get("user_ratings_total", 0)) or 50,
                    "sqft_estimate": 1000,
                    "reasoning": f"Gate rejected: {gate_result.get('reasoning', 'No evidence of public music')}",
                }
                print(f"  GATE: {biz_name} -> rejected ({gate_result.get('confidence', '?')} confidence)")
            else:
                # --- Stage 2: Full Scoring (LLM call 2) ---
                score_prompt = build_scoring_prompt(biz_name, biz_address, places, search_results, criteria, ws_data)
                score_text, score_in, score_out = chat(score_prompt, max_tokens=2000)
                total_in_tokens += score_in
                total_out_tokens += score_out

                try:
                    scores_blob = parse_json_response(score_text)
                except Exception:
                    scores_blob = {
                        "classification": "restaurant_bar",
                        "signals": dict(_DEFAULT_SIGNALS),
                        "license_scores": dict(_DEFAULT_LICENSE_SCORES),
                        "is_chain": False, "chain_name": None,
                        "capacity_estimate": 100, "sqft_estimate": 2000,
                        "reasoning": "Could not parse LLM response",
                    }

                # Enforce threshold
                scores_blob["license_scores"] = enforce_threshold(scores_blob.get("license_scores", {}))

                # --- Stage 3: Adversarial Verification (LLM call 3) ---
                has_qualifying = any(
                    sd.get("score", 0) >= _QUAL_THRESHOLD
                    for sd in scores_blob.get("license_scores", {}).values()
                )

                if has_qualifying:
                    verify_prompt = build_verification_prompt(biz_name, biz_address, places, scores_blob)
                    try:
                        verify_text, verify_in, verify_out = chat(verify_prompt, max_tokens=500)
                        total_in_tokens += verify_in
                        total_out_tokens += verify_out
                        verification = parse_json_response(verify_text)
                        scores_blob = apply_verification(scores_blob, verification)
                        scores_blob["license_scores"] = enforce_threshold(scores_blob.get("license_scores", {}))
                    except Exception as ve:
                        logger.warning(f"Verification failed for {biz_name}: {ve}")

        signals = scores_blob.get("signals", dict(_DEFAULT_SIGNALS))
        license_scores = scores_blob.get("license_scores", dict(_DEFAULT_LICENSE_SCORES))
        reasoning = scores_blob.get("reasoning", "")

        # --- Deterministic valuation ---
        best_license, best_code, best_score, gmr_value = compute_valuation(
            license_scores, signals, criteria
        )

        ai_cost = compute_model_cost(model_name, total_in_tokens, total_out_tokens)
        duration = round(time.time() - _t0, 2)

        capacity = scores_blob.get("capacity_estimate", 100)
        sqft = scores_blob.get("sqft_estimate", 2000)
        is_chain = scores_blob.get("is_chain", False)
        chain_name = scores_blob.get("chain_name")
        owner_name = signals.get("owner_name") or ""
        rating = float(places.get("rating", 0))
        price_level = places.get("price_level", "")
        category = places.get("category", "")
        phone = places.get("phone", "")
        website = places.get("website", "")
        scores_json = json.dumps(license_scores)
        enrichment_json = json.dumps(signals)

        # --- Write to scored_businesses ---
        run_sql(
            f"""INSERT INTO {CATALOG}.{SCHEMA}.scored_businesses VALUES (
                :id, :name, :addr,
                {rating}, :price_level, :category,
                :owner_name, :phone, '', :website,
                {capacity}, {sqft}, {str(is_chain).lower()},
                {f"'{chain_name}'" if chain_name else 'NULL'},
                :scores_json, {f"'{best_license}'" if best_license else 'NULL'},
                {f"'{best_code}'" if best_code else 'NULL'}, {best_score},
                {gmr_value}, {ai_cost}, {total_in_tokens}, {total_out_tokens},
                :enrichment_json, :reasoning, {duration}, current_timestamp()
            )""",
            [
                sql_param("id", biz_id),
                sql_param("name", biz_name),
                sql_param("addr", formatted_address),
                sql_param("price_level", price_level),
                sql_param("category", category),
                sql_param("owner_name", owner_name),
                sql_param("phone", phone),
                sql_param("website", website),
                sql_param("scores_json", scores_json),
                sql_param("enrichment_json", enrichment_json),
                sql_param("reasoning", reasoning),
            ],
        )

        # --- Write to batch_results ---
        run_sql(
            f"""INSERT INTO {CATALOG}.{SCHEMA}.batch_results VALUES (
                :batch_id, :id, :name, :addr,
                'completed', {rating}, :price_level, :category,
                :owner_name, :phone, :website,
                {capacity}, {sqft}, {str(is_chain).lower()},
                {f"'{chain_name}'" if chain_name else 'NULL'},
                :scores_json, {f"'{best_license}'" if best_license else 'NULL'},
                {f"'{best_code}'" if best_code else 'NULL'}, {best_score},
                {gmr_value}, {ai_cost}, {total_in_tokens}, {total_out_tokens},
                :enrichment_json, :reasoning, NULL,
                current_timestamp()
            )""",
            [
                sql_param("batch_id", batch_id),
                sql_param("id", biz_id),
                sql_param("name", biz_name),
                sql_param("addr", formatted_address),
                sql_param("price_level", price_level),
                sql_param("category", category),
                sql_param("owner_name", owner_name),
                sql_param("phone", phone),
                sql_param("website", website),
                sql_param("scores_json", scores_json),
                sql_param("enrichment_json", enrichment_json),
                sql_param("reasoning", reasoning),
            ],
        )

        print(f"  OK: {biz_name} -> {best_license or 'N/A'} (${gmr_value:,.0f}) [{duration}s]")
        return {
            "status": "completed", "gmr_value": gmr_value, "ai_cost": ai_cost,
            "input_tokens": total_in_tokens, "output_tokens": total_out_tokens,
        }

    except Exception as e:
        error_msg = str(e)[:500]
        print(f"  ERR: {biz_name} -> {error_msg[:100]}")

        run_sql(
            f"""INSERT INTO {CATALOG}.{SCHEMA}.batch_results VALUES (
                :batch_id, :id, :name, :addr,
                'error', 0.0, NULL, NULL, NULL, NULL, NULL,
                0, 0, false, NULL, NULL, NULL, NULL, 0,
                0.0, 0.0, 0, 0, NULL, NULL, :error_msg,
                current_timestamp()
            )""",
            [
                sql_param("batch_id", batch_id),
                sql_param("id", biz_id),
                sql_param("name", biz_name),
                sql_param("addr", biz_address),
                sql_param("error_msg", error_msg),
            ],
        )

        return {
            "status": "error", "gmr_value": 0.0, "ai_cost": 0.0,
            "input_tokens": 0, "output_tokens": 0,
        }


# --- Process all businesses in parallel ---
print(f"\nProcessing {len(filtered)} businesses with {parallelism} threads...")
all_results = []
with ThreadPoolExecutor(max_workers=parallelism) as executor:
    futures = {
        executor.submit(process_business, b["business_name"], b["business_address"]): i
        for i, b in enumerate(filtered)
    }
    done_count = 0
    for future in as_completed(futures):
        result = future.result()
        all_results.append(result)
        done_count += 1

        # Periodically update batch_runs with progress
        if done_count % 5 == 0 or done_count == len(filtered):
            completed_so_far = sum(1 for r in all_results if r["status"] == "completed")
            failed_so_far = sum(1 for r in all_results if r["status"] != "completed")
            run_sql(
                f"UPDATE {CATALOG}.{SCHEMA}.batch_runs SET completed = {completed_so_far}, failed = {failed_so_far} WHERE batch_id = :batch_id",
                [sql_param("batch_id", batch_id)],
            )

print(f"\nProcessed {len(all_results)} businesses")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Update batch_runs with final metrics

# COMMAND ----------

# Reconcile counts from actual DB, not just in-memory (SQL INSERTs can silently fail)
db_counts = run_sql(
    f"""SELECT
        COUNT(*) as total_written,
        SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) as db_completed,
        SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) as db_errors,
        COALESCE(ROUND(SUM(gmr_value), 2), 0) as db_gmr,
        COALESCE(ROUND(SUM(ai_cost), 4), 0) as db_cost,
        COALESCE(SUM(input_tokens), 0) as db_in_tokens,
        COALESCE(SUM(output_tokens), 0) as db_out_tokens
    FROM {CATALOG}.{SCHEMA}.batch_results WHERE batch_id = :batch_id""",
    [sql_param("batch_id", batch_id)],
)

if db_counts:
    row = db_counts[0]
    db_written = int(row.get("total_written", 0))
    completed_count = int(row.get("db_completed", 0))
    db_error_count = int(row.get("db_errors", 0))
    total_gmr = float(row.get("db_gmr", 0))
    total_cost = float(row.get("db_cost", 0))
    total_tokens_in = int(row.get("db_in_tokens", 0))
    total_tokens_out = int(row.get("db_out_tokens", 0))
    # Count businesses that never made it to batch_results as failed
    processed_count = len(filtered)
    failed_count = processed_count - db_written + db_error_count
else:
    # Fallback to in-memory counts
    completed_count = sum(1 for r in all_results if r["status"] == "completed")
    failed_count = sum(1 for r in all_results if r["status"] != "completed")
    total_gmr = sum(r["gmr_value"] for r in all_results)
    total_cost = sum(r["ai_cost"] for r in all_results)
    total_tokens_in = sum(r["input_tokens"] for r in all_results)
    total_tokens_out = sum(r["output_tokens"] for r in all_results)

run_sql(
    f"""UPDATE {CATALOG}.{SCHEMA}.batch_runs
        SET status = 'completed',
            completed = {completed_count},
            failed = {failed_count},
            total_gmr_value = {total_gmr},
            total_ai_cost = {total_cost},
            total_input_tokens = {total_tokens_in},
            total_output_tokens = {total_tokens_out},
            finished_at = current_timestamp()
        WHERE batch_id = :batch_id""",
    [sql_param("batch_id", batch_id)],
)

print(f"""
{'='*60}
BATCH PROCESSING COMPLETE: {batch_name}
{'='*60}
Batch ID:        {batch_id}
Total Input:     {total_businesses}
Excluded:        {excluded_count}
Completed:       {completed_count}
Failed:          {failed_count}
Total GMR Value: ${total_gmr:,.2f}
Total AI Cost:   ${total_cost:.4f}
Tokens:          {total_tokens_in:,} in / {total_tokens_out:,} out
Parallelism:     {parallelism} threads
{'='*60}
""")
