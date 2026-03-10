"""
POST /api/prospect — Run pipeline (returns JSON result).
POST /api/prospect/stream — SSE streaming pipeline with real-time stage updates.
POST /api/prospect/queue — Queue a single business as a background batch job.
GET  /api/models — List available LLM models with pricing.
DELETE /api/prospect/{biz_id} — Delete a scored business.
"""

import json
import logging
import uuid

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from models import BusinessRequest, PipelineResult
from pipeline import run_pipeline_async, run_pipeline_streaming, _result_cache, invalidate_cache
from llm import get_available_models, DEFAULT_MODEL
from sql import execute_sql, sql_param, get_ws_client, get_batch_job_id, CATALOG, SCHEMA

router = APIRouter(prefix="/api", tags=["prospect"])
logger = logging.getLogger("gmr-prospecting")


@router.get("/models")
async def list_models():
    """Return available models with pricing info."""
    return get_available_models()


@router.post("/prospect", response_model=PipelineResult)
async def prospect_business(req: BusinessRequest):
    """Run the full pipeline (non-streaming)."""
    return await run_pipeline_async(req.business_name.strip(), req.business_address.strip(), model=req.model, pipeline_mode=req.pipeline_mode)


@router.post("/prospect/stream")
async def prospect_business_stream(req: BusinessRequest):
    """Run the full pipeline with SSE streaming — real-time stage updates."""
    return StreamingResponse(
        run_pipeline_streaming(req.business_name.strip(), req.business_address.strip(), model=req.model, pipeline_mode=req.pipeline_mode),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/prospect/queue")
async def queue_prospect_as_job(req: BusinessRequest):
    """Queue a single business lookup as a background Databricks Job."""
    name = req.business_name.strip()
    address = req.business_address.strip()
    model = req.model or DEFAULT_MODEL

    if not name or not address:
        raise HTTPException(status_code=400, detail="Business name and address are required")

    batch_id = str(uuid.uuid4())[:8]
    batch_name = name[:50]

    # 1. Insert into batch_staging
    execute_sql(
        f"INSERT INTO {CATALOG}.{SCHEMA}.batch_staging VALUES (:batch_id, :name, :addr)",
        [sql_param("batch_id", batch_id), sql_param("name", name), sql_param("addr", address)],
    )

    # 2. Insert batch_runs row
    config = json.dumps({"parallelism": 1, "model": model})
    execute_sql(
        f"""INSERT INTO {CATALOG}.{SCHEMA}.batch_runs VALUES (
            :batch_id, :batch_name, 'queued', 1,
            0, 0, 0, 0.0, 0.0, 0, 0,
            current_timestamp(), NULL, :config
        )""",
        [
            sql_param("batch_id", batch_id),
            sql_param("batch_name", batch_name),
            sql_param("config", config),
        ],
    )

    # 3. Trigger Databricks Job
    try:
        job_id = get_batch_job_id()
        w = get_ws_client()
        run = w.jobs.run_now(
            job_id=job_id,
            job_parameters={
                "batch_id": batch_id,
                "batch_name": batch_name,
                "parallelism": "1",
                "model": model,
            },
        )
        logger.info(f"Queued single lookup as job run {run.run_id} for batch {batch_id} ({name})")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to trigger job for queued lookup: {e}")
        execute_sql(
            f"""UPDATE {CATALOG}.{SCHEMA}.batch_runs
                SET status = 'failed', finished_at = current_timestamp()
                WHERE batch_id = :batch_id""",
            [sql_param("batch_id", batch_id)],
        )
        raise HTTPException(status_code=500, detail=f"Failed to trigger batch job: {e}")

    return {"batch_id": batch_id, "status": "queued", "business_name": name}


@router.post("/prospect/{biz_id}/outreach")
async def generate_outreach_email(biz_id: str):
    """Generate a personalized outreach email for a scored business using LLM."""
    from llm import chat_async, compute_cost

    rows = execute_sql(
        f"SELECT * FROM {CATALOG}.{SCHEMA}.scored_businesses WHERE id = :id",
        [sql_param("id", biz_id)],
    )
    if not rows:
        raise HTTPException(status_code=404, detail="Business not found")
    biz = rows[0]

    biz_name = biz.get("business_name", "")
    biz_address = biz.get("business_address", "")
    owner_name = biz.get("owner_name", "")
    best_license = biz.get("best_license_type", "")
    best_score = biz.get("best_license_score", 0)
    gmr_value = biz.get("gmr_value", 0)
    category = biz.get("google_category", "")
    reasoning = biz.get("reasoning", "")

    prompt = f"""You are a sales development representative for GMR (Global Music Rights), a music licensing company. Write a personalized, professional outreach email to the business below.

Business: {biz_name}
Address: {biz_address}
Contact: {owner_name or 'Business Owner/Manager'}
Category: {category}
License Match: {best_license} (confidence: {best_score}%)
Estimated Annual License Value: ${gmr_value}

Background from our research:
{reasoning}

Guidelines:
- Be warm and professional, not aggressive or salesy
- Reference specific details about their business that show you've done research
- Explain WHY they need a GMR license (they publicly play or perform music)
- Mention the specific license type that fits them
- Keep it concise (under 200 words)
- Include a clear call to action (schedule a quick call)
- Use the owner's name if known, otherwise "Hello" is fine
- Sign off as "GMR Music Licensing Team"

Write the email body only (no subject line formatting). Start with the greeting."""

    try:
        text, in_tok, out_tok = await chat_async(prompt, model=DEFAULT_MODEL, max_tokens=600)
        cost = compute_cost(DEFAULT_MODEL, in_tok, out_tok)
        logger.info(f"Outreach email generated for {biz_id} ({biz_name}): ${cost:.4f}")

        # Generate a subject line
        subject_prompt = f"Write a short, compelling email subject line (under 10 words) for a music licensing outreach email to {biz_name}, a {category}. Return ONLY the subject line text, nothing else."
        subj_text, subj_in, subj_out = await chat_async(subject_prompt, model=DEFAULT_MODEL, max_tokens=50)
        cost += compute_cost(DEFAULT_MODEL, subj_in, subj_out)

        return {
            "subject": subj_text.strip().strip('"'),
            "body": text.strip(),
            "ai_cost": cost,
            "recipient": owner_name or "Business Owner",
            "business_name": biz_name,
        }
    except Exception as e:
        logger.error(f"Outreach generation failed for {biz_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate outreach email: {e}")


@router.delete("/prospect/{biz_id}")
async def delete_scored_business(biz_id: str):
    """Delete a scored business from the Delta table."""
    rows = execute_sql(
        f"SELECT id, business_name, business_address FROM {CATALOG}.{SCHEMA}.scored_businesses WHERE id = :id",
        [sql_param("id", biz_id)],
    )
    if not rows:
        raise HTTPException(status_code=404, detail="Business not found")

    biz_name = rows[0].get("business_name", "")
    biz_address = rows[0].get("business_address", "")

    execute_sql(
        f"DELETE FROM {CATALOG}.{SCHEMA}.scored_businesses WHERE id = :id",
        [sql_param("id", biz_id)],
    )

    # Invalidate LLM cache so re-execution gets fresh data
    if biz_name and biz_address:
        invalidate_cache(biz_name, biz_address)

    return {"status": "deleted", "id": biz_id, "business_name": biz_name}
