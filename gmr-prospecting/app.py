"""
GMR AI Prospecting Tool - FastAPI Backend
Entrypoint: mount routers, serve frontend, warm caches.
"""

import time
import logging
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from routers import prospect, batch, genie

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gmr-prospecting")


# ---------------------------------------------------------------------------
# Simple in-memory rate limiter (10 requests/min per IP)
# ---------------------------------------------------------------------------
_RATE_LIMIT = 10
_RATE_WINDOW = 60  # seconds
_rate_buckets: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(client_ip: str) -> bool:
    """Return True if the request is allowed."""
    now = time.time()
    bucket = _rate_buckets[client_ip]
    # Prune old entries
    _rate_buckets[client_ip] = [t for t in bucket if now - t < _RATE_WINDOW]
    if len(_rate_buckets[client_ip]) >= _RATE_LIMIT:
        return False
    _rate_buckets[client_ip].append(now)
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm caches at startup."""
    import asyncio

    from pipeline import load_license_criteria, load_exclusion_set
    try:
        load_license_criteria()
        load_exclusion_set()
        logger.info("Caches warmed at startup")
    except Exception as e:
        logger.warning(f"Cache warm failed (will retry on first request): {e}")

    # Pre-compute dashboard so first request is instant
    try:
        _refresh_dashboard_cache()
        logger.info("Dashboard cache pre-computed at startup")
    except Exception as e:
        logger.warning(f"Dashboard pre-compute failed: {e}")

    # Background task: refresh dashboard cache every 60s
    async def _bg_refresh():
        while True:
            await asyncio.sleep(_DASHBOARD_TTL)
            try:
                await asyncio.get_event_loop().run_in_executor(
                    None, _refresh_dashboard_cache
                )
                logger.info("Dashboard cache refreshed (background)")
            except Exception as e:
                logger.warning(f"Dashboard background refresh failed: {e}")

    task = asyncio.create_task(_bg_refresh())
    yield
    task.cancel()


app = FastAPI(title="GMR AI Prospecting Tool", lifespan=lifespan)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Rate limit prospect and batch endpoints to 10 req/min."""
    path = request.url.path
    if path.startswith("/api/prospect") or path.startswith("/api/batch"):
        client_ip = request.client.host if request.client else "unknown"
        if not _check_rate_limit(client_ip):
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded (10 requests/minute). Please wait."},
            )
    return await call_next(request)


# Mount routers
app.include_router(prospect.router)
app.include_router(batch.router)
app.include_router(genie.router)


@app.get("/api/health")
async def health():
    from pipeline import _cached_license_criteria, _cached_exclusion_set, _result_cache
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "caches": {
            "license_criteria": len(_cached_license_criteria) if _cached_license_criteria else 0,
            "exclusion_list": len(_cached_exclusion_set) if _cached_exclusion_set else 0,
            "result_cache": len(_result_cache),
        },
    }


@app.post("/api/cache/refresh")
async def refresh_caches():
    """Force refresh all in-memory caches."""
    from pipeline import refresh_caches as _refresh
    _refresh()
    return {"status": "refreshed"}


_dashboard_cache: dict | None = None
_DASHBOARD_TTL = 10  # seconds — background task refreshes at this interval


def _refresh_dashboard_cache():
    """Compute dashboard data and store in cache. Called at startup + background."""
    global _dashboard_cache
    _dashboard_cache = _dashboard_from_delta()


@app.get("/api/dashboard")
async def dashboard_stats():
    """Executive dashboard — always returns pre-computed cache (instant)."""
    if _dashboard_cache:
        return _dashboard_cache
    # Fallback: cache not ready yet (shouldn't happen after startup)
    import asyncio
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, _dashboard_from_delta)


def _dashboard_from_delta() -> dict:
    from sql import execute_sql, CATALOG, SCHEMA
    summary = execute_sql(f"""
        SELECT
            COUNT(*) as total_businesses,
            SUM(CASE WHEN best_license_type IS NOT NULL THEN 1 ELSE 0 END) as qualified,
            SUM(CASE WHEN best_license_type IS NULL THEN 1 ELSE 0 END) as not_qualified,
            ROUND(SUM(gmr_value), 2) as total_gmr_value,
            ROUND(SUM(ai_cost), 4) as total_ai_cost,
            ROUND(AVG(gmr_value), 2) as avg_gmr_value,
            ROUND(AVG(best_license_score), 1) as avg_score,
            ROUND(AVG(duration_seconds), 2) as avg_duration,
            SUM(input_tokens) as total_input_tokens,
            SUM(output_tokens) as total_output_tokens
        FROM {CATALOG}.{SCHEMA}.scored_businesses
    """)
    by_license = execute_sql(f"""
        SELECT
            best_license_type as license_type,
            COUNT(*) as count,
            ROUND(SUM(gmr_value), 2) as total_value,
            ROUND(AVG(best_license_score), 1) as avg_score
        FROM {CATALOG}.{SCHEMA}.scored_businesses
        WHERE best_license_type IS NOT NULL
        GROUP BY best_license_type
        ORDER BY total_value DESC
    """)
    top_businesses = execute_sql(f"""
        SELECT business_name, business_address, best_license_type,
               best_license_score, gmr_value, google_rating, capacity_estimate
        FROM {CATALOG}.{SCHEMA}.scored_businesses
        WHERE gmr_value > 0
        ORDER BY gmr_value DESC
        LIMIT 10
    """)
    recent = execute_sql(f"""
        SELECT DATE(created_at) as date, COUNT(*) as count,
               ROUND(SUM(gmr_value), 2) as total_value
        FROM {CATALOG}.{SCHEMA}.scored_businesses
        GROUP BY DATE(created_at)
        ORDER BY date DESC
        LIMIT 14
    """)
    return {
        "summary": summary[0] if summary else {},
        "by_license": by_license or [],
        "top_businesses": top_businesses or [],
        "recent_activity": recent or [],
    }


# Serve React frontend
frontend_dir = Path(__file__).parent / "frontend" / "dist"
if frontend_dir.exists():
    app.mount("/assets", StaticFiles(directory=frontend_dir / "assets"), name="assets")

    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        file_path = frontend_dir / full_path
        if file_path.exists() and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(frontend_dir / "index.html")
