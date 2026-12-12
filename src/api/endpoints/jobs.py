"""Job status endpoint — GET /api/v1/jobs/{id}."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from src.database.connection import get_db
from src.database.repository import JobRepository

router = APIRouter()


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    document_id: str | None
    source_type: str
    original_name: str
    status: str
    error: str | None
    started_at: datetime
    completed_at: datetime | None


@router.get("/{job_id}", response_model=JobOut, summary="Get ingestion job status")
async def get_job(job_id: str, db: Session = Depends(get_db)) -> JobOut:
    """
    Poll the status of an ingestion job.

    Status values:
    - running   — job is in progress (synchronous ingestion completes inline, so
                  clients may never see this for fast requests)
    - completed — document was ingested successfully
    - failed    — an error occurred; see the `error` field for the reason
    """
    job = JobRepository(db).find_by_id(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
    return JobOut.model_validate(job)
