"""
Databricks SQL warehouse execution helper.
Parameterized queries to prevent SQL injection.
"""

import os
import time
import logging

from fastapi import HTTPException
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState, StatementParameterListItem

logger = logging.getLogger("gmr-prospecting")

WAREHOUSE_ID = os.environ.get("DATABRICKS_WAREHOUSE_ID", "")
CATALOG = os.environ.get("CATALOG", "gmr_demo_catalog")
SCHEMA = os.environ.get("SCHEMA", "prospecting")


def get_ws_client():
    return WorkspaceClient()


def execute_sql(
    statement: str,
    params: list[StatementParameterListItem] | None = None,
    timeout_seconds: int = 300,
):
    """Execute SQL via Databricks SDK Statement Execution API.

    Args:
        statement: SQL statement. Use :name placeholders for parameters.
        params: List of StatementParameterListItem for parameterized queries.
        timeout_seconds: Max wait time.
    """
    preview = statement.strip().replace('\n', ' ')[:200]
    logger.info(f"SQL [{WAREHOUSE_ID[:8]}]: {preview}{'...' if len(statement.strip()) > 200 else ''}")
    start = time.time()

    w = get_ws_client()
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
            elapsed = round(time.time() - start, 1)
            logger.info(f"SQL OK [{elapsed}s] {len(rows)} rows — {preview[:80]}")
            return rows
        elif status.status.state in (StatementState.FAILED, StatementState.CANCELED, StatementState.CLOSED):
            err = status.status.error.message if status.status.error else "Unknown error"
            elapsed = round(time.time() - start, 1)
            logger.error(f"SQL FAILED [{elapsed}s]: {err}")
            raise HTTPException(status_code=500, detail=f"SQL failed: {err}")
        time.sleep(2)

    raise HTTPException(status_code=504, detail="SQL execution timed out")


def sql_param(name: str, value: str) -> StatementParameterListItem:
    """Create a SQL parameter for use with execute_sql."""
    return StatementParameterListItem(name=name, value=value)


# --- Shared batch job helper ---

_BATCH_JOB_NAME = "GMR Prospecting - Batch Pipeline"
_cached_job_id: int | None = None


def get_batch_job_id() -> int:
    """Get the batch pipeline job ID from env var or name lookup."""
    global _cached_job_id
    if _cached_job_id is not None:
        return _cached_job_id

    env_id = os.environ.get("BATCH_JOB_ID")
    if env_id:
        _cached_job_id = int(env_id)
        logger.info(f"Using BATCH_JOB_ID from env: {_cached_job_id}")
        return _cached_job_id

    w = get_ws_client()
    for job in w.jobs.list(name=_BATCH_JOB_NAME):
        _cached_job_id = job.job_id
        logger.info(f"Resolved job '{_BATCH_JOB_NAME}' -> job_id={_cached_job_id}")
        return _cached_job_id

    raise HTTPException(status_code=500, detail=f"Job '{_BATCH_JOB_NAME}' not found in workspace")
