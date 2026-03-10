"""
Batch processing endpoints — POST /api/batch, GET /api/batch/*
Backed by Databricks Jobs and Delta tables. No in-memory state.
"""

import csv
import io
import uuid
import json
import logging

from fastapi import APIRouter, HTTPException, UploadFile, File, Form

from sql import execute_sql, sql_param, get_ws_client, get_batch_job_id, CATALOG, SCHEMA
from llm import DEFAULT_MODEL

router = APIRouter(prefix="/api", tags=["batch"])
logger = logging.getLogger("gmr-prospecting")


# Max CSV file size: 5MB
_MAX_CSV_SIZE = 5 * 1024 * 1024
# Max businesses per batch
_MAX_BATCH_SIZE = 5000


@router.post("/batch")
async def upload_batch(
    file: UploadFile = File(...),
    parallelism: int = Form(default=16),
    model: str = Form(default=None),
):
    """Upload a CSV file of businesses. Stages to Delta and triggers a Databricks Job."""
    model = model or DEFAULT_MODEL
    content = await file.read()

    if len(content) > _MAX_CSV_SIZE:
        raise HTTPException(status_code=400, detail=f"CSV file too large (max {_MAX_CSV_SIZE // 1024 // 1024}MB)")

    text = content.decode("utf-8")

    reader = csv.DictReader(io.StringIO(text))
    businesses = []
    for row in reader:
        name = (row.get("Business Name") or row.get("business_name") or "").strip()
        address = (row.get("Business Address") or row.get("business_address") or "").strip()
        if name and address:
            businesses.append({"business_name": name, "business_address": address})

    if not businesses:
        raise HTTPException(
            status_code=400,
            detail="CSV must have 'Business Name' and 'Business Address' columns with data",
        )

    if len(businesses) > _MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Batch too large ({len(businesses)} businesses, max {_MAX_BATCH_SIZE})",
        )

    batch_id = str(uuid.uuid4())[:8]
    batch_name = (file.filename or "").replace(".csv", "").strip() or batch_id

    # 1. Insert rows into batch_staging (parameterized)
    chunk_size = 100
    for i in range(0, len(businesses), chunk_size):
        chunk = businesses[i : i + chunk_size]
        # Build parameterized VALUES with named params
        value_parts = []
        params = [sql_param("batch_id", batch_id)]
        for j, b in enumerate(chunk):
            value_parts.append(f"(:batch_id, :name_{j}, :addr_{j})")
            params.append(sql_param(f"name_{j}", b["business_name"]))
            params.append(sql_param(f"addr_{j}", b["business_address"]))

        execute_sql(
            f"INSERT INTO {CATALOG}.{SCHEMA}.batch_staging VALUES {', '.join(value_parts)}",
            params,
        )

    # Auto-scale parallelism: 8 for small, 16 for medium, 32 for large
    if parallelism == 16:  # default — auto-scale
        if len(businesses) <= 50:
            parallelism = 8
        elif len(businesses) <= 500:
            parallelism = 16
        else:
            parallelism = 32

    # 2. Insert batch_runs row (status='queued')
    config = json.dumps({"parallelism": parallelism, "model": model})
    execute_sql(
        f"""INSERT INTO {CATALOG}.{SCHEMA}.batch_runs VALUES (
            :batch_id, :batch_name, 'queued', {len(businesses)},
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
                "parallelism": str(parallelism),
                "model": model,
            },
        )
        logger.info(f"Triggered job run {run.run_id} for batch {batch_id}")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to trigger job: {e}")
        execute_sql(
            f"""UPDATE {CATALOG}.{SCHEMA}.batch_runs
                SET status = 'failed', finished_at = current_timestamp()
                WHERE batch_id = :batch_id""",
            [sql_param("batch_id", batch_id)],
        )
        raise HTTPException(status_code=500, detail=f"Failed to trigger batch job: {e}")

    return {
        "batch_id": batch_id,
        "total": len(businesses),
        "status": "queued",
        "parallelism": parallelism,
        "model": model,
    }


@router.get("/batch/jobs")
async def list_batch_jobs():
    """List all batch job summaries from Delta."""
    rows = execute_sql(f"""
        SELECT batch_id, batch_name, status, total_businesses, completed,
               excluded, failed, total_gmr_value, total_ai_cost,
               started_at, finished_at
        FROM {CATALOG}.{SCHEMA}.batch_runs
        ORDER BY started_at DESC
        LIMIT 50
    """)
    return [
        {
            "batch_id": r["batch_id"],
            "name": r.get("batch_name", r["batch_id"]),
            "status": r["status"],
            "total": int(r.get("total_businesses") or 0),
            "completed": int(r.get("completed") or 0),
            "excluded": int(r.get("excluded") or 0),
            "failed": int(r.get("failed") or 0),
            "current_business": "",
            "created_at": r.get("started_at", ""),
            "finished_at": r.get("finished_at"),
            "total_cost": float(r.get("total_ai_cost") or 0),
        }
        for r in (rows or [])
    ]


@router.get("/batch/{batch_id}")
async def get_batch_status(batch_id: str):
    """Get the status and results of a batch job from Delta."""
    runs = execute_sql(
        f"SELECT * FROM {CATALOG}.{SCHEMA}.batch_runs WHERE batch_id = :batch_id",
        [sql_param("batch_id", batch_id)],
    )
    if not runs:
        raise HTTPException(status_code=404, detail="Batch job not found")

    run = runs[0]

    results = execute_sql(
        f"SELECT * FROM {CATALOG}.{SCHEMA}.batch_results WHERE batch_id = :batch_id ORDER BY created_at",
        [sql_param("batch_id", batch_id)],
    )

    result_list = []
    for r in (results or []):
        license_scores_raw = r.get("license_scores")
        license_scores = {}
        if license_scores_raw:
            try:
                license_scores = json.loads(license_scores_raw)
            except (json.JSONDecodeError, TypeError):
                pass

        result_list.append({
            "id": r.get("id", ""),
            "business_name": r.get("business_name", ""),
            "business_address": r.get("business_address", ""),
            "status": r.get("status", ""),
            "google_rating": float(r.get("google_rating") or 0),
            "price_level": r.get("price_level", ""),
            "owner_name": r.get("owner_name", ""),
            "phone": r.get("phone", ""),
            "website": r.get("website", ""),
            "capacity_estimate": int(r.get("capacity_estimate") or 0),
            "sqft_estimate": int(r.get("sqft_estimate") or 0),
            "best_license_type": r.get("best_license_type"),
            "best_license_code": r.get("best_license_code"),
            "best_license_score": int(r.get("best_license_score") or 0),
            "gmr_value": float(r.get("gmr_value") or 0),
            "ai_cost": float(r.get("ai_cost") or 0),
            "license_scores": license_scores,
            "reasoning": r.get("reasoning", ""),
            "error": r.get("error"),
        })

    return {
        "batch_id": run["batch_id"],
        "name": run.get("batch_name", run["batch_id"]),
        "status": run["status"],
        "total": int(run.get("total_businesses") or 0),
        "completed": int(run.get("completed") or 0),
        "excluded": int(run.get("excluded") or 0),
        "failed": int(run.get("failed") or 0),
        "current_index": -1,
        "current_business": "",
        "results": result_list,
        "created_at": run.get("started_at", ""),
        "started_at": run.get("started_at"),
        "finished_at": run.get("finished_at"),
    }


@router.get("/history")
async def get_history():
    """Get recent scored businesses from Delta."""
    rows = execute_sql(
        f"SELECT * FROM {CATALOG}.{SCHEMA}.scored_businesses ORDER BY created_at DESC LIMIT 50"
    )
    return rows or []
