"""
Enrichment agents — each source runs as an independent async agent.
All agents run in parallel via asyncio.gather().

Uses Google Places API (New) and Google Custom Search API.
API key stored in Databricks secrets scope 'gmr-secrets'.
"""

import asyncio
import logging
import os

import httpx

logger = logging.getLogger("gmr-prospecting")

# ---------------------------------------------------------------------------
# API key — loaded from Databricks secrets at startup
# ---------------------------------------------------------------------------
_google_api_key: str | None = None


def _get_api_key() -> str:
    """Get Google API key from secrets or environment."""
    global _google_api_key
    if _google_api_key:
        return _google_api_key

    # Try environment variable first (for local dev)
    key = os.environ.get("GOOGLE_API_KEY")
    if key:
        _google_api_key = key
        return key

    # Load from Databricks secrets
    try:
        from databricks.sdk import WorkspaceClient
        w = WorkspaceClient()
        resp = w.dbutils.secrets.get(scope="gmr-secrets", key="google-api-key")
        _google_api_key = resp
        logger.info("Loaded Google API key from Databricks secrets")
        return _google_api_key
    except Exception as e:
        logger.warning(f"Could not load Google API key from secrets: {e}")
        return ""


# ---------------------------------------------------------------------------
# Google Places API (New) — Text Search + Place Details
# ---------------------------------------------------------------------------
_PRICE_LEVEL_MAP = {
    "PRICE_LEVEL_FREE": "Free",
    "PRICE_LEVEL_INEXPENSIVE": "$",
    "PRICE_LEVEL_MODERATE": "$$",
    "PRICE_LEVEL_EXPENSIVE": "$$$",
    "PRICE_LEVEL_VERY_EXPENSIVE": "$$$$",
}


async def agent_google_places(name: str, address: str) -> dict:
    """Agent: Google Places (New API) — Text Search for business details."""
    logger.info(f"Agent [google_places]: {name}, {address}")
    api_key = _get_api_key()
    if not api_key:
        logger.warning("No Google API key — returning empty Places data")
        return {"source": "google_places", "data": _fallback_places(name, address)}

    async with httpx.AsyncClient(timeout=12.0) as client:
        try:
            # Places API (New) — Text Search
            resp = await client.post(
                "https://places.googleapis.com/v1/places:searchText",
                headers={
                    "X-Goog-Api-Key": api_key,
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
                logger.warning(f"Places (New) returned no results for {name}")
                return {"source": "google_places", "data": _fallback_places(name, address)}

            place = data["places"][0]

            # Map price level
            price_str = _PRICE_LEVEL_MAP.get(place.get("priceLevel", ""), "N/A")

            # Extract types and category
            types = place.get("types", [])
            category = _best_category(types)

            # Extract review texts
            reviews = []
            for r in place.get("reviews", [])[:5]:
                text_obj = r.get("text") or r.get("originalText")
                if text_obj and text_obj.get("text"):
                    reviews.append(text_obj["text"])

            # Get display name
            display_name = place.get("displayName", {})
            biz_name = display_name.get("text", name) if isinstance(display_name, dict) else name

            places_data = {
                "rating": place.get("rating", 0),
                "price_level": price_str,
                "category": category,
                "reviews": reviews,
                "hours": "",
                "phone": place.get("nationalPhoneNumber", ""),
                "website": place.get("websiteUri", ""),
                "photo_urls": [],
                "formatted_address": place.get("formattedAddress", address),
                "types": types,
                "user_ratings_total": place.get("userRatingCount", 0),
                "place_id": place.get("id", ""),
            }

            logger.info(
                f"Places OK: {name} -> {category}, {place.get('rating', 0)} stars, "
                f"{len(reviews)} reviews, phone={places_data['phone']}"
            )
            return {"source": "google_places", "data": places_data}

        except httpx.TimeoutException:
            logger.warning(f"Places API timeout for {name}")
            return {"source": "google_places", "data": _fallback_places(name, address)}
        except Exception as e:
            logger.error(f"Places API error for {name}: {e}")
            return {"source": "google_places", "data": _fallback_places(name, address)}


# ---------------------------------------------------------------------------
# Google Search — Text Search (New API) for supplementary results
# ---------------------------------------------------------------------------
async def agent_google_search(name: str, address: str) -> dict:
    """Agent: Google search for entertainment/music info using Places Text Search (New)."""
    logger.info(f"Agent [google_search]: {name}")
    api_key = _get_api_key()
    if not api_key:
        logger.warning("No Google API key — returning empty Search data")
        return {"source": "google_search", "data": []}

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            # Try Custom Search Engine if configured
            cx = os.environ.get("GOOGLE_CSE_ID", "")
            if cx:
                resp = await client.get(
                    "https://www.googleapis.com/customsearch/v1",
                    params={
                        "key": api_key,
                        "cx": cx,
                        "q": f"{name} {address} live music entertainment events",
                        "num": 5,
                    },
                )
                data = resp.json()

                if "items" in data:
                    results = [
                        {
                            "title": item.get("title", ""),
                            "snippet": item.get("snippet", ""),
                            "link": item.get("link", ""),
                        }
                        for item in data["items"][:5]
                    ]
                    logger.info(f"Search OK: {name} -> {len(results)} results")
                    return {"source": "google_search", "data": results}

            # Fallback: Places API (New) Text Search for nearby entertainment
            resp = await client.post(
                "https://places.googleapis.com/v1/places:searchText",
                headers={
                    "X-Goog-Api-Key": api_key,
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
            logger.info(f"Search (text-search fallback) OK: {name} -> {len(results)} results")
            return {"source": "google_search", "data": results}

        except httpx.TimeoutException:
            logger.warning(f"Search API timeout for {name}")
            return {"source": "google_search", "data": []}
        except Exception as e:
            logger.error(f"Search API error for {name}: {e}")
            return {"source": "google_search", "data": []}


# ---------------------------------------------------------------------------
# Website scrape agent — LLM-powered analysis
# ---------------------------------------------------------------------------
import re

def _strip_html(html: str, max_chars: int = 6000) -> str:
    """Strip HTML tags and collapse whitespace for LLM consumption."""
    text = re.sub(r'<script[^>]*>.*?</script>', ' ', html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<style[^>]*>.*?</style>', ' ', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:max_chars]


async def agent_website_scrape(name: str, website: str) -> dict:
    """Agent: Scrape website and use LLM to extract structured business intelligence."""
    logger.info(f"Agent [website_scrape]: {name}, {website}")
    if not website:
        return {"source": "website_scrape", "data": {"scraped": False, "reason": "no website"}}

    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        try:
            resp = await client.get(website, headers={"User-Agent": "GMR-Prospecting-Bot/1.0"})
            raw_html = resp.text[:30000]
            page_text = _strip_html(raw_html)
        except Exception as e:
            return {"source": "website_scrape", "data": {"scraped": False, "reason": str(e)}}

    if len(page_text.strip()) < 50:
        return {"source": "website_scrape", "data": {"scraped": True, "llm_analysis": None, "reason": "page too short"}}

    # LLM analysis of website content
    from llm import chat_async, parse_json_response, compute_cost, DEFAULT_MODEL
    prompt = f"""You are analyzing a business website to determine if this business plays music publicly and to extract key business details.

Business: {name}
Website content (text extracted from HTML):
---
{page_text}
---

Extract the following information from the website. Be factual — only report what you can find evidence for.

Return ONLY valid JSON:
{{
  "has_live_music": false,
  "has_dj": false,
  "has_karaoke": false,
  "has_background_music": false,
  "has_events_calendar": false,
  "has_stage_or_performance_area": false,
  "has_dance_floor": false,
  "entertainment_details": "Brief description of any entertainment/music offerings found, or empty string",
  "events_found": ["List of specific events/music nights mentioned, e.g. 'Friday Live Jazz 8pm'"],
  "menu_or_food_service": false,
  "serves_alcohol": false,
  "cover_charge_mentioned": false,
  "capacity_hints": "Any text suggesting venue size/capacity, or empty string",
  "owner_or_manager_name": "Name if found on About/Contact page, or null",
  "contact_email": "Email if found, or null",
  "contact_phone": "Phone if found, or null",
  "key_quotes": ["Up to 3 direct quotes from the website that are relevant to music/entertainment licensing"]
}}"""

    try:
        text, in_tok, out_tok = await chat_async(prompt, model=DEFAULT_MODEL, max_tokens=800)
        analysis = parse_json_response(text)
        cost = compute_cost(DEFAULT_MODEL, in_tok, out_tok)
        logger.info(f"Website LLM analysis OK: {name} -> {in_tok}in/{out_tok}out, ${cost:.4f}")

        return {"source": "website_scrape", "data": {
            "scraped": True,
            "llm_analysis": analysis,
            "ai_cost": cost,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }}
    except Exception as e:
        logger.warning(f"Website LLM analysis failed for {name}: {e}")
        # Fallback to keyword matching
        html_lower = raw_html[:10000].lower()
        keywords = ["live music", "dj", "karaoke", "dance floor", "cover charge",
                    "entertainment", "stage", "performance", "band", "concert"]
        found = [k for k in keywords if k in html_lower]
        return {"source": "website_scrape", "data": {"scraped": True, "keywords_found": found, "llm_analysis": None}}


# ---------------------------------------------------------------------------
# Contact research agent — LLM-powered contact extraction
# ---------------------------------------------------------------------------
async def agent_contact_research(name: str, address: str, places: dict, website_analysis: dict | None) -> dict:
    """Agent: Use LLM to find owner/decision-maker contact info from all available data."""
    logger.info(f"Agent [contact_research]: {name}")

    reviews_text = "; ".join(places.get("reviews", [])[:5])
    phone = places.get("phone", "")
    website = places.get("website", "")

    # Build context from website analysis if available
    website_context = ""
    if website_analysis and website_analysis.get("llm_analysis"):
        wa = website_analysis["llm_analysis"]
        owner = wa.get("owner_or_manager_name") or ""
        email = wa.get("contact_email") or ""
        ws_phone = wa.get("contact_phone") or ""
        if owner or email or ws_phone:
            website_context = f"\nWebsite findings: owner/manager={owner}, email={email}, phone={ws_phone}"
        quotes = wa.get("key_quotes", [])
        if quotes:
            website_context += f"\nWebsite quotes: {'; '.join(quotes[:3])}"

    from llm import chat_async, parse_json_response, compute_cost, DEFAULT_MODEL
    prompt = f"""You are a business contact researcher. Your job is to identify the owner, general manager, or key decision-maker for a business based on the available data.

Business: {name}
Address: {address}
Google Phone: {phone}
Website: {website}
Google Reviews: {reviews_text}{website_context}

Based on the available information, identify the most likely decision-maker and their contact info.

Rules:
- Only report information you have evidence for — do NOT fabricate names, emails, or phone numbers
- If reviews mention an owner by name (e.g., "the owner John was great"), extract that
- If the website had contact info, use it
- Infer the role (owner, GM, manager) based on context
- For email, only report if found in the data — do NOT guess email formats

Return ONLY valid JSON:
{{
  "owner_name": "Name or null",
  "owner_role": "Owner | General Manager | Manager | Unknown",
  "email": "email or null",
  "phone": "phone or null",
  "linkedin_hint": "Search query that might find their LinkedIn, or null",
  "confidence": "high | medium | low",
  "source": "Where you found the info (e.g., 'Google review', 'website about page')",
  "notes": "Any relevant context about the contact"
}}"""

    try:
        text, in_tok, out_tok = await chat_async(prompt, model=DEFAULT_MODEL, max_tokens=500)
        contact = parse_json_response(text)
        cost = compute_cost(DEFAULT_MODEL, in_tok, out_tok)
        logger.info(f"Contact research OK: {name} -> owner={contact.get('owner_name')}, ${cost:.4f}")

        return {"source": "contact_research", "data": {
            **contact,
            "ai_cost": cost,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        }}
    except Exception as e:
        logger.warning(f"Contact research failed for {name}: {e}")
        return {"source": "contact_research", "data": {
            "owner_name": None, "owner_role": "Unknown", "email": None,
            "phone": phone, "confidence": "low", "source": "google_places_only",
        }}


# ---------------------------------------------------------------------------
# Run all agents in parallel
# ---------------------------------------------------------------------------
async def run_all_enrichment_agents(name: str, address: str, pipeline_mode: str = "standard") -> dict:
    """Run all enrichment agents. Mode controls which LLM agents run.

    Modes:
      - "fast": Google APIs only, no LLM enrichment
      - "standard": + Website AI Analysis + Contact Research
      - "thorough": same as standard (verification handled in pipeline.py)
    """
    # Phase 1: Google Places + Google Search in parallel
    results = await asyncio.gather(
        agent_google_places(name, address),
        agent_google_search(name, address),
        return_exceptions=True,
    )

    merged = {}
    website = ""
    places_data = {}
    for r in results:
        if isinstance(r, Exception):
            logger.warning(f"Enrichment agent failed: {r}")
            continue
        merged[r["source"]] = r["data"]
        if r["source"] == "google_places":
            website = r["data"].get("website", "")
            places_data = r["data"]

    # Phase 2: Website scrape (skip in fast mode)
    website_analysis = None
    if website and pipeline_mode != "fast":
        try:
            ws_result = await agent_website_scrape(name, website)
            merged[ws_result["source"]] = ws_result["data"]
            website_analysis = ws_result["data"]
        except Exception as e:
            logger.warning(f"Website scrape failed: {e}")

    # Phase 3: Contact research (skip in fast mode)
    if pipeline_mode != "fast":
        try:
            contact_result = await agent_contact_research(name, address, places_data, website_analysis)
            merged[contact_result["source"]] = contact_result["data"]
        except Exception as e:
            logger.warning(f"Contact research failed: {e}")

    return merged


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_CATEGORY_MAP = {
    "night_club": "Night Club",
    "bar": "Bar",
    "restaurant": "Restaurant",
    "cafe": "Cafe",
    "casino": "Casino",
    "movie_theater": "Movie Theater",
    "bowling_alley": "Bowling Alley",
    "gym": "Gym / Fitness",
    "spa": "Spa",
    "lodging": "Hotel / Lodging",
    "shopping_mall": "Shopping Mall",
    "store": "Retail Store",
    "clothing_store": "Retail Store",
    "music_venue": "Music Venue",
    "stadium": "Stadium",
    "amusement_park": "Amusement Park",
    "event_venue": "Event Venue",
    "tourist_attraction": "Tourist Attraction",
    "museum": "Museum",
}


def _best_category(types: list[str]) -> str:
    """Pick the most specific category from Google Places types."""
    for t in types:
        if t in _CATEGORY_MAP:
            return _CATEGORY_MAP[t]
    generic = {"point_of_interest", "establishment", "food", "health", "finance"}
    for t in types:
        if t not in generic:
            return t.replace("_", " ").title()
    return types[0].replace("_", " ").title() if types else "Business"


# ---------------------------------------------------------------------------
# Empty fallback data (returned when API key is missing or API fails)
# ---------------------------------------------------------------------------
def _fallback_places(name: str, address: str) -> dict:
    return {
        "rating": 0, "price_level": "", "category": "", "reviews": [],
        "hours": "", "phone": "", "website": "", "photo_urls": [],
        "formatted_address": address, "types": [], "user_ratings_total": 0,
    }


# ---------------------------------------------------------------------------
# Sync wrappers for backward compat (batch notebook)
# ---------------------------------------------------------------------------
def google_places_lookup(name: str, address: str) -> dict:
    """Sync wrapper for batch notebook."""
    try:
        return asyncio.run(agent_google_places(name, address))["data"]
    except Exception:
        return _fallback_places(name, address)


def google_custom_search(query: str, address: str = "") -> list[dict]:
    """Sync wrapper for batch notebook."""
    try:
        return asyncio.run(agent_google_search(query, address))["data"]
    except Exception:
        return []
