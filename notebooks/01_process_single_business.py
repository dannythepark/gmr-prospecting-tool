# Databricks notebook source
# MAGIC %md
# MAGIC # GMR AI Prospecting Tool - Single Business Pipeline
# MAGIC Runs the full 5-stage enrichment and scoring pipeline for one business.
# MAGIC
# MAGIC **Pipeline**: Input → Pre-Filter → Google Places + Triage → Enrichment → LLM Scoring → Valuation → Result Card

# COMMAND ----------

# MAGIC %md
# MAGIC ## Input Parameters

# COMMAND ----------

dbutils.widgets.text("business_name", "", "Business Name")
dbutils.widgets.text("business_address", "", "Business Address")
dbutils.widgets.text("catalog", "gmr_demo_catalog", "Unity Catalog Name")
dbutils.widgets.text("schema", "prospecting", "Schema Name")

business_name = dbutils.widgets.get("business_name")
business_address = dbutils.widgets.get("business_address")
CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")

assert business_name, "business_name parameter is required"
assert business_address, "business_address parameter is required"

print(f"Processing: {business_name}")
print(f"Address: {business_address}")
print(f"Catalog: {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Stage 0: Pre-Filter & Exclusion Check
# MAGIC **Cost: $0** — Pure SQL lookup, no API or LLM calls.

# COMMAND ----------

excluded = spark.sql(f"""
  SELECT business_name, reason
  FROM {CATALOG}.{SCHEMA}.exclusion_list
  WHERE lower(business_name) = lower('{business_name.replace("'", "''")}')
""")

if excluded.count() > 0:
    reason = excluded.collect()[0]["reason"]
    print(f"EXCLUDED: {business_name} — Reason: {reason}")
    dbutils.notebook.exit(f"excluded:{reason}")
else:
    print(f"Stage 0 PASSED: Not on exclusion list")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Stage 1: Google Places Lookup + Triage Classification
# MAGIC **Cost: ~$0.02** — UC Function for Places data, ai_query for quick triage.

# COMMAND ----------

# Call the Google Places UC Function
safe_name = business_name.replace("'", "''")
safe_addr = business_address.replace("'", "''")

places_df = spark.sql(f"""
  SELECT {CATALOG}.{SCHEMA}.google_places_lookup('{safe_name}', '{safe_addr}') as places
""")

places_row = places_df.collect()[0]["places"]
import json
# Convert PySpark Row/struct to a plain Python dict
places = places_row.asDict(recursive=True) if hasattr(places_row, 'asDict') else json.loads(places_row)

print(f"Rating: {places['rating']}")
print(f"Price Level: {places['price_level']}")
print(f"Category: {places['category']}")
print(f"Phone: {places['phone']}")
print(f"Website: {places['website']}")
print(f"Address: {places['formatted_address']}")
print(f"\nTop Reviews:")
for i, review in enumerate(places.get('reviews', [])[:3], 1):
    print(f"  {i}. {review[:120]}...")

# COMMAND ----------

# Quick triage classification using ai_query
reviews_text = "; ".join(places.get("reviews", [])[:3]).replace("'", "''")
category = places.get("category", "")

classify_result = spark.sql(f"""
  SELECT ai_query(
    'databricks-claude-sonnet-4-5',
    'Classify this business into exactly one category. Business: {safe_name}. Category: {category}. Reviews: {reviews_text}. Reply with ONLY one of: entertainment_venue, restaurant_bar, retail_other, not_applicable'
  ) as classification
""").collect()[0]["classification"]

classification = classify_result.strip().lower()
print(f"\nTriage Classification: {classification}")

if classification == "not_applicable":
    print("LOW PRIORITY: Not an entertainment venue — would skip in production")
else:
    print(f"Stage 1 PASSED: Classified as '{classification}' — proceeding to enrichment")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Stage 2: Gap-Fill Enrichment + Signal Compaction
# MAGIC **Cost: ~$0.01** — Google Search UC Function + ai_query to compact raw data into structured signals.
# MAGIC
# MAGIC This is the **key cost optimization**: raw enrichment data (~50-70K tokens) gets compressed to ~2-3K tokens.

# COMMAND ----------

# Google Custom Search for additional context
search_df = spark.sql(f"""
  SELECT {CATALOG}.{SCHEMA}.google_custom_search('{safe_name} {safe_addr} live music entertainment') as results
""")

search_row = search_df.collect()[0]["results"]
# Convert PySpark Row array to plain Python list of dicts
if isinstance(search_row, str):
    search_results = json.loads(search_row)
elif isinstance(search_row, list) and len(search_row) > 0 and hasattr(search_row[0], 'asDict'):
    search_results = [r.asDict(recursive=True) for r in search_row]
else:
    search_results = list(search_row) if search_row else []

print(f"Search Results ({len(search_results)} found):")
for r in search_results[:5]:
    print(f"  - {r['title']}")
    print(f"    {r['snippet'][:100]}...")
    print()

# COMMAND ----------

# ai_query to compact enrichment data into structured signals
reviews_all = "; ".join(places.get("reviews", [])[:5]).replace("'", "''")
search_text = json.dumps(search_results[:5]).replace("'", "''")
rating = places.get("rating", 0)

compact_prompt = f"""Extract structured signals from this business enrichment data.

Business: {safe_name} at {safe_addr}
Google Places Rating: {rating}
Google Places Category: {category}
Google Reviews: {reviews_all}
Google Search Results: {search_text}

Return ONLY valid JSON (no markdown, no code fences):
{{
  "has_live_music_mentions": true or false,
  "has_dj_or_karaoke": true or false,
  "has_stage_or_performance_area": true or false,
  "has_dance_floor": true or false,
  "charges_entrance_fee": true or false or null,
  "serves_alcohol": true or false,
  "entertainment_type": "nightclub or bar or restaurant or karaoke or concert or retail or other",
  "estimated_capacity": number or null,
  "estimated_sqft": number or null,
  "owner_name": "string or null",
  "key_evidence": ["evidence1", "evidence2"]
}}""".replace("'", "''")

compact_result = spark.sql(f"""
  SELECT ai_query('databricks-claude-sonnet-4-5', '{compact_prompt}') as result
""").collect()[0]["result"]

# Parse the compacted signals
try:
    clean = compact_result.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1] if "\n" in clean else clean[3:]
        clean = clean.rsplit("```", 1)[0]
    signals = json.loads(clean)
except Exception as e:
    print(f"Parse error: {e}")
    signals = {}

print("Compacted Signals:")
for k, v in signals.items():
    print(f"  {k}: {v}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Stage 3: LLM Scoring — Multi-License Assessment
# MAGIC **Cost: ~$0.03** — Claude Sonnet scores against all 8 GMR license types simultaneously.
# MAGIC
# MAGIC This uses **~10K tokens** vs the current prototype's **73K tokens** (7x reduction).

# COMMAND ----------

# Load license criteria
criteria_df = spark.sql(f"SELECT * FROM {CATALOG}.{SCHEMA}.license_criteria")
criteria_rows = criteria_df.collect()
criteria_text = "\n".join([
    f"- {r['license_type']} ({r['license_code']}): keywords={r['keywords']}"
    for r in criteria_rows
])

price_level = places.get("price_level", "")

scoring_prompt = f"""You are a GMR (Global Music Rights) licensing analyst. Score this business against each license type.

Business: {safe_name} at {safe_addr}
Enrichment Summary: {json.dumps(signals).replace("'", "''")}
Google Rating: {rating}, Price Level: {price_level}
Classification: {classification}

License Types to Score:
{criteria_text.replace("'", "''")}

For EACH license type, provide:
- score: 0-100 (likelihood this license type applies)
- qualifies: true if score >= 50

Also estimate:
- capacity: estimated number of people
- sqft: estimated square footage
- is_chain: true/false
- chain_name: if applicable

Return ONLY valid JSON (no markdown, no code fences):
{{
  "license_scores": {{
    "Nightlife Entertainment Venue": {{"score": 75, "qualifies": true}},
    "Bars and Restaurants": {{"score": 20, "qualifies": false}},
    "Casino": {{"score": 0, "qualifies": false}},
    "Concert Venue": {{"score": 0, "qualifies": false}},
    "Adult Entertainment": {{"score": 0, "qualifies": false}},
    "Fitness / Dance Studio": {{"score": 0, "qualifies": false}},
    "Retail": {{"score": 0, "qualifies": false}},
    "Hotel / Lodging": {{"score": 0, "qualifies": false}}
  }},
  "capacity_estimate": 233,
  "sqft_estimate": 3500,
  "is_chain": false,
  "chain_name": null,
  "reasoning": "Brief explanation of the scoring"
}}""".replace("'", "''")

scoring_result = spark.sql(f"""
  SELECT ai_query('databricks-claude-sonnet-4-5', '{scoring_prompt}') as result
""").collect()[0]["result"]

# Parse scores
try:
    clean = scoring_result.strip()
    if clean.startswith("```"):
        clean = clean.split("\n", 1)[1] if "\n" in clean else clean[3:]
        clean = clean.rsplit("```", 1)[0]
    scores = json.loads(clean)
except Exception as e:
    print(f"Parse error: {e}")
    print(f"Raw: {scoring_result[:500]}")
    scores = {"license_scores": {}, "capacity_estimate": 100, "sqft_estimate": 2000, "is_chain": False, "chain_name": None, "reasoning": "Parse error"}

print("License Scores:")
for lt, sd in scores.get("license_scores", {}).items():
    status = "QUALIFIES" if sd.get("qualifies") else "Does Not Qualify"
    print(f"  {lt}: {sd.get('score', 0)}% — {status}")

print(f"\nCapacity: ~{scores.get('capacity_estimate', 'N/A')}")
print(f"Sqft: ~{scores.get('sqft_estimate', 'N/A')}")
print(f"Chain: {scores.get('is_chain', False)} {scores.get('chain_name') or ''}")
print(f"\nReasoning: {scores.get('reasoning', '')}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Stage 4: Deterministic GMR Valuation
# MAGIC **Cost: $0** — Pure code. No LLM needed for the dollar calculation.
# MAGIC
# MAGIC Formula: `rate_table[license_type] x capacity = GMR Value`

# COMMAND ----------

# Find best qualifying license
license_scores = scores.get("license_scores", {})
best_license = None
best_score = 0
best_code = None

for lt, sd in license_scores.items():
    if sd.get("qualifies") and sd.get("score", 0) > best_score:
        best_license = lt
        best_score = sd["score"]

capacity = scores.get("capacity_estimate", 100)
sqft = scores.get("sqft_estimate", 2000)

# Calculate GMR Value
gmr_value = 0.0
if best_license:
    rate_row = spark.sql(f"""
        SELECT * FROM {CATALOG}.{SCHEMA}.license_criteria
        WHERE license_type = '{best_license}'
    """).collect()

    if rate_row:
        rate = rate_row[0]["base_rate_per_capacity"]
        multiplier = rate_row[0]["entrance_fee_multiplier"]
        best_code = rate_row[0]["license_code"]
        gmr_value = rate * capacity

        if signals.get("charges_entrance_fee") is True:
            gmr_value *= multiplier
            print(f"Entrance fee multiplier applied: {multiplier}x")

# Estimate AI cost (3 ai_query calls)
input_tokens = 9500  # ~500 triage + ~3000 compaction + ~6000 scoring
output_tokens = 850  # ~50 triage + ~300 compaction + ~500 scoring
ai_cost = round((input_tokens * 0.003 + output_tokens * 0.015) / 1000, 4)

print("=" * 60)
print(f"RESULT CARD: {business_name}")
print("=" * 60)
print(f"Address:     {places.get('formatted_address', business_address)}")
print(f"Rating:      {rating} {price_level}")
print(f"Owner:       {signals.get('owner_name', 'N/A')}")
print(f"Phone:       {places.get('phone', 'N/A')}")
print(f"Website:     {places.get('website', 'N/A')}")
print(f"Capacity:    ~{capacity}")
print(f"Sqft:        ~{sqft}")
print(f"")
print(f"Best License: {best_license or 'None'} ({best_code or 'N/A'}) @ {best_score}%")
print(f"GMR Value:    ${gmr_value:,.2f}")
print(f"AI Cost:      ${ai_cost:.4f}  ({input_tokens/1000:.0f}K in / {output_tokens/1000:.1f}K out)")
print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save Result to Unity Catalog

# COMMAND ----------

import uuid
from datetime import datetime

biz_id = str(uuid.uuid4())[:8]
owner_name = signals.get("owner_name") or ""
reasoning = scores.get("reasoning", "")

spark.sql(f"""
    INSERT INTO {CATALOG}.{SCHEMA}.scored_businesses VALUES (
        '{biz_id}',
        '{safe_name}',
        '{safe_addr}',
        {rating},
        '{price_level}',
        '{category}',
        '{owner_name.replace("'", "''")}',
        '{places.get("phone", "")}',
        '',
        '{places.get("website", "")}',
        {capacity},
        {sqft},
        {str(scores.get("is_chain", False)).lower()},
        {f"'{scores.get('chain_name')}'" if scores.get("chain_name") else "NULL"},
        '{json.dumps(license_scores).replace("'", "''")}',
        {f"'{best_license}'" if best_license else "NULL"},
        {f"'{best_code}'" if best_code else "NULL"},
        {best_score},
        {round(gmr_value, 2)},
        {ai_cost},
        {input_tokens},
        {output_tokens},
        '{json.dumps(signals).replace("'", "''")}',
        '{reasoning.replace("'", "''")}',
        current_timestamp()
    )
""")

print(f"Result saved to {CATALOG}.{SCHEMA}.scored_businesses (id: {biz_id})")

# COMMAND ----------

spark.sql(f"""
SELECT business_name, best_license_type, best_license_score, gmr_value, ai_cost, created_at
FROM {CATALOG}.{SCHEMA}.scored_businesses
ORDER BY created_at DESC
LIMIT 10
""").display()
